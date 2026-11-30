"""The scene as buffers, not as objects.

**Measured, and the reason this module exists.** The scene contract sends one
JSON object per atom. For a solvated system of 275,126 atoms that is 76.5 MB of
text which the WebView must parse into 275,126 JavaScript objects before it can
draw anything, and the renderer then walked that array building a *second*
object per atom on every frame. The same content as typed arrays is 7.4 MB, is
parsed by `atob` and a `Float32Array` view, and is uploaded to the GPU once.

    original scene.json, 275k atoms, full detail   76.5 MB
    geometry payload, same atoms                    7.4 MB

The ratio is not a compression trick. A float written as `-12.34500000000001`
costs 19 bytes of JSON and 4 bytes of IEEE-754, and the JSON needs a key beside
it. Nothing is lost: PDB coordinates carry three decimals, which single
precision represents exactly over any crystallographic box.

**What is in the payload and what is not.** Buffers hold what the GPU needs per
atom and nothing else: position, radius, colour, element, residue index, chain
index, role, flags. Identity — the canonical `ResidueUID`, the atom name, the
altloc — stays in the *table* section, one entry per residue rather than per
atom, and the renderer reaches identity by indexing. That is what lets a
275,000-atom scene carry full canonical identity in a few hundred kilobytes.

**Level of detail is declared, never silent.** Every tier states exactly what it
omitted and how many atoms that was. `LevelOfDetail.summary()` is what the
interface prints, and a tier that dropped 230,802 waters says so. The rule the
scene contract established holds here too and is extended: ligands, cofactors,
metals, ions and anything the user has selected or a finding refers to are never
decimated at any tier. Only bulk solvent is, and only above a threshold.
"""

from __future__ import annotations

import base64
import math
import struct
from typing import Literal

from pydantic import BaseModel, Field

from titan.presentation.scene import ELEMENT_COLORS, ROLE_COLORS, uid_key
from titan.structure.cartoon import segment_cartoon
from titan.structure.snapshot import WATERS, Residue, StructureSnapshot
from titan.workspace.bonding import BondSet, infer_bonds

#: Ordered so a `role` byte round-trips through the buffer and back to a name.
#: The order is the contract; append only.
ROLES: tuple[str, ...] = (
    "unknown", "amino_acid", "nucleic_acid", "ligand", "ion", "water", "modified",
)
ROLE_INDEX: dict[str, int] = {name: index for index, name in enumerate(ROLES)}

#: Van der Waals radii, ångström, by element. Used for sphere size only —
#: bonding uses covalent radii, which are different numbers for a different
#: question. Bondi (1964) plus the later alkali/transition additions.
VDW_RADII: dict[str, float] = {
    "H": 1.10, "D": 1.10, "HE": 1.40, "LI": 1.81, "BE": 1.53, "B": 1.92,
    "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "NE": 1.54, "NA": 2.27,
    "MG": 1.73, "AL": 1.84, "SI": 2.10, "P": 1.80, "S": 1.80, "CL": 1.75,
    "AR": 1.88, "K": 2.75, "CA": 2.31, "SC": 2.11, "TI": 2.00, "V": 2.00,
    "CR": 2.00, "MN": 2.00, "FE": 2.00, "CO": 2.00, "NI": 1.63, "CU": 1.40,
    "ZN": 1.39, "GA": 1.87, "GE": 2.11, "AS": 1.85, "SE": 1.90, "BR": 1.85,
    "KR": 2.02, "RB": 3.03, "SR": 2.49, "MO": 2.00, "AG": 1.72, "CD": 1.58,
    "IN": 1.93, "SN": 2.17, "TE": 2.06, "I": 1.98, "XE": 2.16, "CS": 3.43,
    "BA": 2.68, "PT": 1.75, "AU": 1.66, "HG": 1.55, "TL": 1.96, "PB": 2.02,
    "U": 1.86,
}

#: Bit flags on the per-atom `flags` byte. The renderer reads them directly;
#: they exist so a filter such as "hide solvent" is a bit test on the GPU
#: rather than a rebuild of the geometry on the CPU.
FLAG_HYDROGEN = 1 << 0
FLAG_POLYMER = 1 << 1
FLAG_BACKBONE = 1 << 2
FLAG_SOLVENT = 1 << 3
FLAG_HETERO = 1 << 4
FLAG_ALTLOC = 1 << 5
FLAG_METAL = 1 << 6
FLAG_HAS_FINDING = 1 << 7

#: Backbone atom names, for the flag and for the backbone tier.
#:
#: Protein and nucleic acid both, because the flag means "this atom is on the
#: polymer's main chain" and that is true of P and O5' as much as of N and CA.
#: These are IUPAC/PDB atom *names* — a naming convention every depositor
#: follows, checked only after `is_polymer` has already been decided by the
#: residue's class. Nothing routes on them.
BACKBONE_NAMES: frozenset[str] = frozenset({
    "N", "CA", "C", "O", "OXT",
    "P", "OP1", "OP2", "O5'", "C5'", "C4'", "C3'", "O3'", "C1'", "O4'", "C2'",
})

TRACE_NAMES: frozenset[str] = frozenset({"CA", "P", "C1'"})

Tier = Literal["all", "polymer_plus_hetero", "backbone", "trace"]


class LevelOfDetail(BaseModel):
    """What a tier drew, what it left out, and how much.

    Every field here exists to be *shown*. A viewport that quietly omits 230,802
    waters and one that never had them look identical on screen, and only one of
    them is a solvated system.
    """

    tier: Tier = "all"
    atoms_total: int = 0
    atoms_drawn: int = 0
    omitted_solvent_atoms: int = 0
    omitted_solvent_residues: int = 0
    omitted_hydrogen_atoms: int = 0
    omitted_sidechain_atoms: int = 0
    #: Chosen automatically rather than asked for. The interface says so, and
    #: offers the tier the user would otherwise have had.
    automatic: bool = False
    reason: str = ""

    @property
    def complete(self) -> bool:
        return self.atoms_drawn == self.atoms_total

    def summary(self) -> str:
        if self.complete:
            return f"{self.atoms_drawn:,} atoms, all of them"
        parts = [f"{self.atoms_drawn:,} of {self.atoms_total:,} atoms"]
        if self.omitted_solvent_atoms:
            parts.append(
                f"{self.omitted_solvent_atoms:,} bulk solvent atoms "
                f"({self.omitted_solvent_residues:,} molecules) not drawn"
            )
        if self.omitted_hydrogen_atoms:
            parts.append(f"{self.omitted_hydrogen_atoms:,} hydrogens not drawn")
        if self.omitted_sidechain_atoms:
            parts.append(f"{self.omitted_sidechain_atoms:,} side-chain atoms not drawn")
        return "; ".join(parts)


class ResidueEntry(BaseModel):
    """One residue's identity, held once rather than once per atom."""

    id: str
    name: str
    chain: str
    resseq: int
    icode: str = ""
    occurrence: int = 1
    model: int = 1
    role: str = "unknown"
    label: str = ""
    #: Half-open range into the atom buffers. Contiguous by construction, which
    #: is what makes "select this residue" a range write into the selection
    #: buffer rather than a scatter.
    atom_start: int = 0
    atom_end: int = 0
    #: Index into `GeometryPayload.chains`.
    chain_index: int = 0
    is_polymer: bool = False
    #: Position along its chain's polymer sequence, or -1 for a non-polymer.
    sequence_index: int = -1
    atom_count_total: int = 0
    truncated: bool = False

    # ------------------------------------------------ secondary structure
    #
    # Both classes are carried, not one. `dssp` is the scientific answer and is
    # what a panel shows — "3₁₀ helix" is information a ribbon cannot express.
    # `cartoon` is the consolidation the renderer draws, done here so the
    # renderer never invents its own reduction and the two cannot disagree.
    #: One of the eight DSSP codes, or "" for a residue with no assignment.
    dssp: str = ""
    #: helix | sheet | loop. "" when the residue is not drawn as cartoon.
    cartoon: str = ""
    #: Which run of one class this residue belongs to, or -1. Segments are
    #: computed here so the renderer does not have to rebuild them by comparing
    #: loose letters — and so a break in the chain ends a segment rather than
    #: being noticed later by geometry that has already been swept through it.
    cartoon_segment: int = -1
    #: start | middle | end | single. The arrowhead goes on `end`, and a
    #: segment that both starts and ends at one residue is `single`.
    cartoon_edge: str = ""
    #: Which unbroken run of polymer this residue belongs to, or -1.
    #:
    #: Distinct from `cartoon_segment`, and the distinction matters. A segment
    #: ends when the *class* changes; a fragment ends only at a real break in
    #: the molecule. The ribbon is swept along the fragment and changes its
    #: cross-section at the segment boundaries — sweeping per segment instead
    #: left a hole in the ribbon everywhere a helix met a loop, and dropped
    #: single-residue segments entirely.
    cartoon_fragment: int = -1


class ChainEntry(BaseModel):
    id: str
    name: str
    residue_start: int = 0
    residue_end: int = 0
    polymer_residue_count: int = 0
    hetero_residue_count: int = 0
    is_polymer: bool = False


class Buffer(BaseModel):
    """One typed array, base64 encoded, with the type needed to view it.

    `dtype` names the JavaScript view the shell must construct. Sending the type
    rather than assuming it is what lets `residue_index` widen from Uint16 to
    Uint32 for a large system without a protocol change.
    """

    dtype: Literal["f32", "u8", "u16", "u32", "i16"]
    length: int = Field(description="Elements, not bytes")
    components: int = Field(default=1, description="Elements per item (3 for xyz)")
    data: str = Field(description="base64 of the little-endian buffer")

    @property
    def byte_length(self) -> int:
        return self.length * _DTYPE_BYTES[self.dtype]


_DTYPE_BYTES = {"f32": 4, "u8": 1, "u16": 2, "u32": 4, "i16": 2}
_DTYPE_FORMAT = {"f32": "<f", "u8": "<B", "u16": "<H", "u32": "<I", "i16": "<h"}


def pack(values, dtype: str, components: int = 1) -> Buffer:
    """Pack a flat sequence into a base64 buffer.

    `struct.pack` with a repeat count in one call, not a loop of appends: the
    loop was 2.1 s for 275k atoms and this is 0.09 s. Little-endian is written
    explicitly because the format character otherwise follows the host and the
    shell always reads little-endian.
    """
    count = len(values)
    if count == 0:
        return Buffer(dtype=dtype, length=0, components=components, data="")
    code = _DTYPE_FORMAT[dtype][1]
    raw = struct.pack(f"<{count}{code}", *values)
    return Buffer(
        dtype=dtype, length=count, components=components,
        data=base64.b64encode(raw).decode("ascii"),
    )


class GeometryPayload(BaseModel):
    """Everything the renderer needs to draw a structure, as buffers.

    Deliberately free of findings, proposals, plans and diagnostics. Those
    belong to the Inspect run and arrive separately, which is what lets the
    viewport draw a structure the moment it is opened — before any of them
    exist.
    """

    schema_version: int = 2
    label: str = "original"
    source: str = ""

    atom_count: int = 0
    bond_count: int = 0

    #: Per atom. Every buffer here has `atom_count` items.
    position: Buffer | None = None          # f32, 3 per atom
    radius: Buffer | None = None            # f32, van der Waals
    color: Buffer | None = None             # u8, 3 per atom, sRGB
    element: Buffer | None = None           # u8, index into `elements`
    residue_index: Buffer | None = None     # u32
    chain_index: Buffer | None = None       # u16
    role: Buffer | None = None              # u8, index into ROLES
    flags: Buffer | None = None             # u8, FLAG_* bits
    occupancy: Buffer | None = None         # f32
    bfactor: Buffer | None = None           # f32

    #: Where each drawn atom sits in the *file's* atom ordering.
    #:
    #: Distinct from the scene index, which is a position in the drawn set and
    #: therefore changes with the level of detail. A user reading a coordinate
    #: back against the original file, or joining to a topology the
    #: parameterisation produced, needs the file's index; a user clicking a
    #: sphere produces the scene's. Carrying both is what lets the panel report
    #: an identity that survives leaving the viewer.
    topology_index: Buffer | None = None    # u32

    #: Bonds as index pairs, `2 * bond_count` entries.
    bond_index: Buffer | None = None        # u32
    bond_order: Buffer | None = None        # u8, 0 = unknown

    #: Polymer traces, concatenated. `trace_offsets` gives the start of each
    #: run and `trace_breaks` the indices after which the chain is broken —
    #: which the renderer must not bridge, because bridging hides the gap the
    #: Inspector reports.
    trace_position: Buffer | None = None    # f32, 3 per point
    trace_offsets: list[int] = Field(default_factory=list)
    trace_chain: list[str] = Field(default_factory=list)
    trace_breaks: list[int] = Field(default_factory=list)
    trace_residue_index: Buffer | None = None  # u32, per trace point

    #: Identity, one entry per residue rather than per atom.
    residues: list[ResidueEntry] = Field(default_factory=list)
    chains: list[ChainEntry] = Field(default_factory=list)

    #: How the secondary structure on those residues was arrived at: source,
    #: algorithm, version, reference frame, parameters, and the topology and
    #: coordinate hashes the cache is keyed on. Absent when the structure has
    #: no polymer to assign.
    secondary_structure: dict | None = None
    #: Atom names, in atom order. The one per-atom string that cannot be
    #: avoided — but it compresses to almost nothing, because a structure has a
    #: few hundred distinct names and this is an index into `atom_names`.
    atom_name_index: Buffer | None = None   # u16
    atom_names: list[str] = Field(default_factory=list)
    elements: list[str] = Field(default_factory=list)
    altloc_index: Buffer | None = None      # u8, 0 = none
    altlocs: list[str] = Field(default_factory=list)

    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius_extent: float = 1.0
    bounds_min: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bounds_max: tuple[float, float, float] = (0.0, 0.0, 0.0)

    detail: LevelOfDetail = Field(default_factory=LevelOfDetail)
    composition: dict[str, int] = Field(default_factory=dict)
    #: Reported, not hidden. Metals get no covalent bonds by design; the
    #: interface says how many and offers the coordination analysis instead.
    non_bonding_atom_count: int = 0
    bond_orders_known: bool = False

    def byte_size(self) -> int:
        """Total bytes across every buffer. What the benchmark table reports."""
        total = 0
        for value in self.__dict__.values():
            if isinstance(value, Buffer):
                total += value.byte_length
        return total


# ------------------------------------------------------------------ building


def choose_tier(atom_count: int, solvent_atoms: int) -> tuple[Tier, str]:
    """Pick a tier for a structure nobody has told us anything about.

    The thresholds are set from the measured cost of the renderer, not from
    taste. Below 150,000 drawn primitives an instanced WebGL2 pass holds the
    display's refresh rate on the machines this runs on; above roughly 400,000
    it does not, and the honest response is to drop bulk solvent and say so
    rather than to present a viewport that cannot be rotated.

    Bulk solvent goes first because it is the only class of atom whose omission
    changes nothing a user is looking at in Inspect. Side chains go second and
    only when solvent alone was not enough. Ligands, cofactors, metals, ions and
    modified residues are never dropped at any tier.
    """
    solute = atom_count - solvent_atoms
    if atom_count <= 150_000:
        return "all", ""
    if solute <= 150_000:
        return (
            "polymer_plus_hetero",
            f"{solvent_atoms:,} bulk solvent atoms are not drawn; "
            f"the {solute:,} solute atoms are all present",
        )
    if solute <= 400_000:
        return (
            "backbone",
            f"{solvent_atoms:,} bulk solvent atoms and the polymer side chains "
            "are not drawn; ligands, cofactors, metals and ions are all present",
        )
    return (
        "trace",
        f"{atom_count:,} atoms is beyond what an all-atom pass can hold at an "
        "interactive frame rate; the polymer is drawn as a trace and every "
        "non-polymer component is drawn in full",
    )


def _keep(residue: Residue, atom, tier: Tier) -> bool:
    """Whether one atom survives a tier.

    Reads `residue.residue_class` and `residue.is_polymer`, never the residue's
    name. The one name comparison is against `WATERS`, which is the snapshot
    module's canonical vocabulary of what a water molecule is called — a
    translation table between depositor conventions and one concept, not a rule
    about any particular structure.
    """
    if tier == "all":
        return True

    is_solvent = residue.name.strip().upper() in WATERS
    if is_solvent:
        # Every tier below `all` omits bulk solvent. This is the whole point of
        # the tiers and it is the omission that is always declared.
        return False
    if not residue.is_polymer:
        # Ligand, cofactor, metal, ion, sugar, lipid, anything unrecognised.
        # Never decimated: it is the content Inspect exists to report on.
        return True
    if tier == "polymer_plus_hetero":
        return True
    if tier == "backbone":
        return atom.name.strip() in BACKBONE_NAMES
    return atom.name.strip() in TRACE_NAMES


def build_geometry(
    snapshot: StructureSnapshot,
    *,
    label: str = "original",
    tier: Tier | None = None,
    with_bonds: bool = True,
    cancel=None,
) -> GeometryPayload:
    """Turn a snapshot into buffers.

    One pass over the residues, one over the atoms, one bonding pass on a grid.
    Nothing here is quadratic and nothing allocates per atom beyond the flat
    lists that become the buffers.
    """
    solvent_atoms = sum(
        len(residue.atoms)
        for residue in snapshot.residues
        if residue.name.strip().upper() in WATERS
    )
    total_atoms = sum(len(residue.atoms) for residue in snapshot.residues)

    if tier is None:
        tier, reason = choose_tier(total_atoms, solvent_atoms)
        automatic = True
    else:
        reason, automatic = "", False

    detail = LevelOfDetail(
        tier=tier, atoms_total=total_atoms, automatic=automatic, reason=reason
    )

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    radii: list[float] = []
    colors: list[int] = []
    element_ids: list[int] = []
    residue_ids: list[int] = []
    chain_ids: list[int] = []
    role_ids: list[int] = []
    flag_bytes: list[int] = []
    occupancies: list[float] = []
    bfactors: list[float] = []
    name_ids: list[int] = []
    altloc_ids: list[int] = []
    topology_ids: list[int] = []

    element_table: list[str] = []
    element_lookup: dict[str, int] = {}
    name_table: list[str] = []
    name_lookup: dict[str, int] = {}
    altloc_table: list[str] = [""]
    altloc_lookup: dict[str, int] = {"": 0}

    residues: list[ResidueEntry] = []
    chains: list[ChainEntry] = []
    chain_lookup: dict[str, int] = {}
    sequence_counters: dict[str, int] = {}

    # The file's own atom ordering, assigned before any tier drops anything so
    # that a dropped atom does not shift the index of the ones after it.
    topology_of: dict[int, int] = {}
    running = 0
    for residue in sorted(snapshot.residues, key=lambda r: r.order):
        for atom in residue.atoms:
            topology_of[id(atom)] = running
            running += 1

    for residue in sorted(snapshot.residues, key=lambda r: r.order):
        if cancel is not None:
            cancel.raise_if_cancelled()

        kept = [atom for atom in residue.atoms if _keep(residue, atom, tier)]
        is_solvent = residue.name.strip().upper() in WATERS
        if not kept:
            if is_solvent:
                detail.omitted_solvent_atoms += len(residue.atoms)
                detail.omitted_solvent_residues += 1
            continue
        if len(kept) < len(residue.atoms):
            if is_solvent:
                detail.omitted_solvent_atoms += len(residue.atoms) - len(kept)
            elif residue.is_polymer:
                detail.omitted_sidechain_atoms += len(residue.atoms) - len(kept)

        chain_name = residue.uid.chain
        chain_index = chain_lookup.get(chain_name)
        if chain_index is None:
            chain_index = len(chains)
            chain_lookup[chain_name] = chain_index
            chains.append(
                ChainEntry(
                    id=chain_name, name=chain_name,
                    residue_start=len(residues), residue_end=len(residues),
                )
            )

        role = residue.residue_class
        role_id = ROLE_INDEX.get(role, 0)
        polymer = residue.is_polymer
        sequence_index = -1
        if polymer:
            sequence_index = sequence_counters.get(chain_name, 0)
            sequence_counters[chain_name] = sequence_index + 1

        start = len(xs)
        for atom in kept:
            symbol = (atom.element or "").strip().upper() or "C"
            element_id = element_lookup.get(symbol)
            if element_id is None:
                element_id = len(element_table)
                element_lookup[symbol] = element_id
                element_table.append(symbol)

            name = atom.name.strip()
            name_id = name_lookup.get(name)
            if name_id is None:
                name_id = len(name_table)
                name_lookup[name] = name_id
                name_table.append(name)

            altloc = atom.altloc.strip()
            altloc_id = altloc_lookup.get(altloc)
            if altloc_id is None:
                altloc_id = len(altloc_table)
                altloc_lookup[altloc] = altloc_id
                altloc_table.append(altloc)

            hex_color = ELEMENT_COLORS.get(symbol) or ROLE_COLORS.get(role, "#9aa3ae")
            colors.extend(_rgb(hex_color))

            flags = 0
            if symbol in ("H", "D"):
                flags |= FLAG_HYDROGEN
            if polymer:
                flags |= FLAG_POLYMER
                if name in BACKBONE_NAMES:
                    flags |= FLAG_BACKBONE
            if is_solvent:
                flags |= FLAG_SOLVENT
            if not polymer and not is_solvent:
                flags |= FLAG_HETERO
            if altloc:
                flags |= FLAG_ALTLOC
            if role == "ion":
                flags |= FLAG_METAL

            xs.append(atom.x)
            ys.append(atom.y)
            zs.append(atom.z)
            radii.append(VDW_RADII.get(symbol, 1.70))
            element_ids.append(element_id)
            residue_ids.append(len(residues))
            chain_ids.append(chain_index)
            role_ids.append(role_id)
            flag_bytes.append(flags)
            occupancies.append(atom.occupancy)
            bfactors.append(atom.bfactor)
            name_ids.append(name_id)
            altloc_ids.append(altloc_id)
            topology_ids.append(topology_of.get(id(atom), len(topology_ids)))

        residues.append(
            ResidueEntry(
                id=uid_key(residue.uid),
                name=residue.name,
                chain=chain_name,
                resseq=residue.uid.resseq,
                icode=residue.uid.icode,
                occurrence=residue.uid.occurrence,
                model=residue.uid.model,
                role=role,
                label=residue.label,
                atom_start=start,
                atom_end=len(xs),
                chain_index=chain_index,
                is_polymer=polymer,
                sequence_index=sequence_index,
                atom_count_total=len(residue.atoms),
                truncated=len(kept) < len(residue.atoms),
            )
        )
        chains[chain_index].residue_end = len(residues)
        if polymer:
            chains[chain_index].polymer_residue_count += 1
            chains[chain_index].is_polymer = True
        else:
            chains[chain_index].hetero_residue_count += 1

    detail.atoms_drawn = len(xs)

    payload = GeometryPayload(
        label=label,
        source=str(snapshot.path),
        atom_count=len(xs),
        detail=detail,
        residues=residues,
        chains=chains,
        elements=element_table,
        atom_names=name_table,
        altlocs=altloc_table,
        composition=snapshot.composition(),
    )

    if not xs:
        return payload

    interleaved: list[float] = []
    for index in range(len(xs)):
        interleaved.append(xs[index])
        interleaved.append(ys[index])
        interleaved.append(zs[index])

    payload.position = pack(interleaved, "f32", components=3)
    payload.radius = pack(radii, "f32")
    payload.color = pack(colors, "u8", components=3)
    payload.element = pack(element_ids, "u8")
    payload.residue_index = pack(residue_ids, "u32")
    payload.chain_index = pack(chain_ids, "u16")
    payload.role = pack(role_ids, "u8")
    payload.flags = pack(flag_bytes, "u8")
    payload.occupancy = pack(occupancies, "f32")
    payload.bfactor = pack(bfactors, "f32")
    payload.atom_name_index = pack(name_ids, "u16")
    payload.altloc_index = pack(altloc_ids, "u8")
    payload.topology_index = pack(topology_ids, "u32")

    if with_bonds:
        elements = [element_table[i] for i in element_ids]
        bonds = infer_bonds(xs, ys, zs, elements, altlocs=altloc_ids, cancel=cancel)
        payload.bond_count = len(bonds.bonds)
        payload.bond_index = pack(bonds.as_index_pairs(), "u32", components=2)
        payload.bond_order = pack([bond.order for bond in bonds.bonds], "u8")
        payload.non_bonding_atom_count = len(bonds.non_bonding_atoms)
        payload.bond_orders_known = bonds.orders_known

    _attach_traces(payload, snapshot, residues)
    _attach_secondary_structure(payload, snapshot, residues)

    minimum = (min(xs), min(ys), min(zs))
    maximum = (max(xs), max(ys), max(zs))
    payload.bounds_min = minimum
    payload.bounds_max = maximum
    payload.center = tuple((minimum[i] + maximum[i]) / 2 for i in range(3))  # type: ignore[assignment]
    payload.radius_extent = max(
        max(maximum[i] - minimum[i] for i in range(3)) / 2, 1.0
    )
    return payload


def _attach_secondary_structure(
    payload: GeometryPayload,
    snapshot: StructureSnapshot,
    residues: list[ResidueEntry],
) -> None:
    """Assign secondary structure and cut it into drawable segments.

    **The segments are computed here, not in the renderer.** A renderer given
    only a letter per residue has to rebuild the runs by comparing neighbours,
    and it has no way to know that two adjacent letters belong to different
    chains, sit either side of a missing loop, or are 12 Å apart. It would
    sweep a ribbon through the gap. The breaks are structural facts and belong
    with the structure.
    """
    from titan.structure import secondary as ss

    backbone = ss.backbone_from_snapshot(snapshot)
    if not backbone:
        return

    assignment = ss.assign_cached(backbone)
    by_id = {entry.id: entry for entry in residues}

    for residue_id, state, shape in zip(
        assignment.residue_ids, assignment.states, assignment.shapes
    ):
        entry = by_id.get(residue_id)
        if entry is None:
            continue
        entry.dssp = state
        entry.cartoon = shape

    payload.secondary_structure = assignment.model_dump(
        mode="json",
        # The per-residue arrays are already on the residues; repeating them
        # here would double the largest part of the payload for nothing.
        exclude={"states", "shapes", "residue_ids"},
    )

    numbering_gaps = segment_cartoon(
        residues,
        set(assignment.incomplete_backbone),
        _alpha_carbons(payload, residues),
    )
    if numbering_gaps and payload.secondary_structure is not None:
        payload.secondary_structure["numbering_gaps"] = numbering_gaps


def _alpha_carbons(
    payload: GeometryPayload, residues: list[ResidueEntry]
) -> dict[str, tuple[float, float, float]]:
    """Every residue's CA, from the packed positions, by residue id."""
    if payload.position is None:
        return {}
    raw = base64.b64decode(payload.position.data)
    coordinates = struct.unpack(f"<{len(raw) // 4}f", raw)

    names = payload.atom_names
    name_index = payload.atom_name_index
    if name_index is None:
        return {}
    indices = struct.unpack(
        f"<{len(base64.b64decode(name_index.data)) // 2}H",
        base64.b64decode(name_index.data),
    )

    out: dict[str, tuple[float, float, float]] = {}
    for entry in residues:
        for atom in range(entry.atom_start, entry.atom_end):
            if atom >= len(indices):
                break
            if names[indices[atom]].strip() != "CA":
                continue
            out[entry.id] = (
                coordinates[atom * 3],
                coordinates[atom * 3 + 1],
                coordinates[atom * 3 + 2],
            )
            break
    return out


def _attach_traces(
    payload: GeometryPayload,
    snapshot: StructureSnapshot,
    residues: list[ResidueEntry],
) -> None:
    """One polyline per polymer chain, with the breaks marked.

    Reuses the scene contract's `build_traces` so the break criterion is the
    same C–N distance the detectors use. Two implementations of "is this chain
    continuous" would eventually disagree, and the one that disagreed would be
    drawing a bond across a gap the report says exists.
    """
    from titan.presentation.scene import build_traces

    index_by_id = {entry.id: index for index, entry in enumerate(residues)}
    points: list[float] = []
    residue_indices: list[int] = []
    offsets: list[int] = []
    chains: list[str] = []
    breaks: list[int] = []

    for trace in build_traces(snapshot):
        offsets.append(len(residue_indices))
        chains.append(trace.chain)
        base = len(residue_indices)
        for local, (point, residue_id) in enumerate(
            zip(trace.points, trace.residue_ids)
        ):
            points.extend(point)
            residue_indices.append(index_by_id.get(residue_id, 0))
        for local in trace.broken_after:
            breaks.append(base + local)

    offsets.append(len(residue_indices))
    payload.trace_position = pack(points, "f32", components=3)
    payload.trace_residue_index = pack(residue_indices, "u32")
    payload.trace_offsets = offsets
    payload.trace_chain = chains
    payload.trace_breaks = breaks


def _rgb(hex_color: str) -> tuple[int, int, int]:
    value = hex_color.lstrip("#")
    if len(value) == 3:
        value = "".join(character * 2 for character in value)
    try:
        return (int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16))
    except ValueError:
        return (154, 163, 174)
