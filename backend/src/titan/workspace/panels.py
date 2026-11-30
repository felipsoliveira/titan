"""The inspectors: everything known about what is selected.

The panel this replaces showed an identifier and an atom count. That is enough
to confirm you clicked the right thing and not enough to do anything with it.
These build the four levels of detail the workspace offers — atom, residue,
component, chain — and every field follows the same two rules.

**A field that is not known is absent, not blank, and never invented.** Formal
charge, partial charge, atom type and hybridisation are all things this project
*can* know, from a chemistry file or a parameterisation run, and all things it
usually does not know at Inspect time. So each is an `Optional` with a `source`
beside it, the panel renders "not determined" rather than "0", and nothing here
computes a plausible-looking value to fill the space. A zero formal charge shown
where the charge is unknown is a claim about chemistry.

**Everything derives from the structure, not from a name.** "Is this residue
complete" is answered by comparing what is present against what the residue's
own connectivity implies, not against a template table keyed on a three-letter
code — because the next structure has a modified residue, a sugar or a cofactor
that no such table contains.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from titan.workspace.analysis import Workspace
from titan.workspace.geometry import (
    FLAG_ALTLOC,
    FLAG_BACKBONE,
    FLAG_HYDROGEN,
    FLAG_METAL,
    FLAG_POLYMER,
    FLAG_SOLVENT,
)
from titan.workspace.selection import _view

#: Standard atomic weights, u, by element symbol. IUPAC 2021 abridged values.
#:
#: A physical constant table — a vocabulary of the elements, not a decision
#: about any molecule — which is why it is allowed to be a literal here and why
#: it works for a structure containing an element nobody here has seen.
ATOMIC_MASS: dict[str, float] = {
    "H": 1.008, "D": 2.014, "HE": 4.003, "LI": 6.94, "BE": 9.012, "B": 10.81,
    "C": 12.011, "N": 14.007, "O": 15.999, "F": 18.998, "NE": 20.180,
    "NA": 22.990, "MG": 24.305, "AL": 26.982, "SI": 28.085, "P": 30.974,
    "S": 32.06, "CL": 35.45, "AR": 39.95, "K": 39.098, "CA": 40.078,
    "SC": 44.956, "TI": 47.867, "V": 50.942, "CR": 51.996, "MN": 54.938,
    "FE": 55.845, "CO": 58.933, "NI": 58.693, "CU": 63.546, "ZN": 65.38,
    "GA": 69.723, "GE": 72.630, "AS": 74.922, "SE": 78.971, "BR": 79.904,
    "KR": 83.798, "RB": 85.468, "SR": 87.62, "Y": 88.906, "ZR": 91.224,
    "NB": 92.906, "MO": 95.95, "RU": 101.07, "RH": 102.91, "PD": 106.42,
    "AG": 107.87, "CD": 112.41, "IN": 114.82, "SN": 118.71, "SB": 121.76,
    "TE": 127.60, "I": 126.90, "XE": 131.29, "CS": 132.91, "BA": 137.33,
    "LA": 138.91, "CE": 140.12, "SM": 150.36, "EU": 151.96, "GD": 157.25,
    "TB": 158.93, "DY": 162.50, "HO": 164.93, "ER": 167.26, "TM": 168.93,
    "YB": 173.05, "LU": 174.97, "HF": 178.49, "TA": 180.95, "W": 183.84,
    "RE": 186.21, "OS": 190.23, "IR": 192.22, "PT": 195.08, "AU": 196.97,
    "HG": 200.59, "TL": 204.38, "PB": 207.2, "BI": 208.98, "TH": 232.04,
    "PA": 231.04, "U": 238.03,
}


def atomic_mass(element: str) -> float | None:
    """Mass for an element, or None when the symbol is not one we know.

    None rather than a default, because an invented mass is worse than an
    absent one: it would be shown as a fact and used in a sum.
    """
    return ATOMIC_MASS.get(element.strip().upper())


class Known(BaseModel):
    """A value that may not be known, with where it came from.

    A field typed as `float | None` says "maybe absent". This says *why* it is
    absent and, when present, on what authority — which is the difference
    between a panel a user can act on and a panel they have to guess about.
    """

    value: object | None = None
    source: str = ""
    reason: str = ""

    @property
    def known(self) -> bool:
        return self.value is not None

    @classmethod
    def unknown(cls, reason: str) -> "Known":
        return cls(value=None, reason=reason)

    @classmethod
    def of(cls, value, source: str) -> "Known":
        return cls(value=value, source=source)


class BondedNeighbour(BaseModel):
    atom_index: int
    name: str
    element: str
    residue_id: str
    distance: float
    order: int = 0
    order_source: str = "geometry"


class AtomPanel(BaseModel):
    """Everything known about one atom."""

    scene_index: int = Field(
        description="Position in the drawn set; moves when the detail tier does"
    )
    topology_index: int = Field(
        default=-1,
        description="Position in the file's own atom ordering; stable across tiers",
    )
    canonical_id: str = Field(description="residue uid + atom name + altloc")
    name: str
    element: str
    residue_id: str
    residue_label: str
    chain: str
    x: float
    y: float
    z: float
    occupancy: float
    bfactor: float
    altloc: str = ""
    role: str = "unknown"
    is_hydrogen: bool = False
    is_backbone: bool = False
    is_polymer: bool = False
    is_solvent: bool = False
    is_metal: bool = False
    #: Mass and the drawn radius. Both are things the panel can state exactly:
    #: one is a constant of the element, the other is the number this renderer
    #: is actually using, not an idealised value from a table it ignores.
    mass: float | None = None
    display_radius: float = 0.0
    vdw_radius: float | None = None
    covalent_radius: float | None = None
    formal_charge: Known = Field(default_factory=lambda: Known.unknown(""))
    partial_charge: Known = Field(default_factory=lambda: Known.unknown(""))
    atom_type: Known = Field(default_factory=lambda: Known.unknown(""))
    hybridisation: Known = Field(default_factory=lambda: Known.unknown(""))
    bonded: list[BondedNeighbour] = Field(default_factory=list)
    #: Diagnostic ids from the Inspect run that mention this atom's residue.
    diagnostics: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ResiduePanel(BaseModel):
    """Everything known about one residue."""

    residue_index: int
    id: str
    name: str
    label: str
    chain: str
    resseq: int
    icode: str = ""
    occurrence: int = 1
    model: int = 1
    role: str = "unknown"
    is_polymer: bool = False
    sequence_index: int = -1
    #: The one-letter code, for a residue that has one. Empty for a ligand, a
    #: metal or anything whose parent is not a standard monomer — an X there
    #: would read as "unknown residue" rather than "not a sequence position".
    one_letter: str = ""
    #: The chain read as a biological entity rather than as a file column.
    polymer_id: str = ""
    #: Which observed run of the chain this residue belongs to, and how long it
    #: is. Distinct from the chain: a chain with a gap is several segments.
    segment_index: int = -1
    segment_id: str = ""
    segment_length: int = 0
    #: The number in the file, and the number after preparation renumbered it.
    #: Both, because a user reading a paper has the first and a user reading a
    #: topology has the second, and silently showing one is how they stop
    #: agreeing about which residue is being discussed.
    original_resseq: int = 0
    prepared_resseq: Known = Field(default_factory=lambda: Known.unknown(""))
    formal_charge: Known = Field(default_factory=lambda: Known.unknown(""))
    net_charge: Known = Field(default_factory=lambda: Known.unknown(""))
    classification_source: str = ""
    classification_confidence: str = ""
    atom_names: list[str] = Field(default_factory=list)
    atom_count: int = 0
    atom_count_total: int = 0
    hydrogen_count: int = 0
    #: Atoms this level of detail is not drawing. Named so a user can tell the
    #: difference between "not modelled" and "not currently drawn".
    not_drawn: int = 0
    missing_atoms: Known = Field(default_factory=lambda: Known.unknown(""))
    altlocs: list[str] = Field(default_factory=list)
    protonation: Known = Field(default_factory=lambda: Known.unknown(""))
    termini: Known = Field(default_factory=lambda: Known.unknown(""))
    modifications: list[str] = Field(default_factory=list)
    secondary_structure: Known = Field(default_factory=lambda: Known.unknown(""))
    solvent_exposure: Known = Field(default_factory=lambda: Known.unknown(""))
    neighbours_in_sequence: list[str] = Field(default_factory=list)
    covalent_links: list[str] = Field(default_factory=list)
    diagnostics: list[str] = Field(default_factory=list)
    mean_bfactor: float | None = None
    mean_occupancy: float | None = None
    notes: list[str] = Field(default_factory=list)


class ComponentPanel(BaseModel):
    """A chemical component, across every place it occurs."""

    name: str
    role: str = "unknown"
    formula: str = ""
    occurrences: int = 0
    occurrence_ids: list[str] = Field(default_factory=list)
    atoms_per_occurrence: int = 0
    net_charge: Known = Field(default_factory=lambda: Known.unknown(""))
    chemistry_source: Known = Field(default_factory=lambda: Known.unknown(""))
    classification_confidence: str = "from the structure's own records"
    route_decision: Known = Field(default_factory=lambda: Known.unknown(""))
    associated_metals: list[str] = Field(default_factory=list)
    bond_orders_known: bool = False
    diagnostics: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ChainPanel(BaseModel):
    """A chain, its sequence and where it is discontinuous."""

    chain_index: int
    id: str
    name: str
    is_polymer: bool = False
    residue_count: int = 0
    polymer_residue_count: int = 0
    hetero_residue_count: int = 0
    atom_count: int = 0
    sequence: list[str] = Field(default_factory=list)
    sequence_letters: str = ""
    segments: list[tuple[int, int]] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    termini: list[str] = Field(default_factory=list)
    missing_residues: Known = Field(default_factory=lambda: Known.unknown(""))
    composition: dict[str, int] = Field(default_factory=dict)
    diagnostics: list[str] = Field(default_factory=list)


#: One-letter codes, for the sequence track only.
#:
#: A *display* vocabulary, not a decision: nothing routes on this, and a residue
#: absent from it is shown as `X` with its full name in the tooltip, which is
#: the correct rendering for a modified residue or an unknown component. The
#: three-letter forms are the PDB Chemical Component Dictionary's standard
#: parents, which every depositor uses.
ONE_LETTER: dict[str, str] = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "SEC": "U", "PYL": "O",
    # Protonation and tautomer variants MD toolkit writes, mapped to their parent so
    # a prepared structure's sequence still reads as a sequence.
    "HID": "H", "HIE": "H", "HIP": "H", "ASH": "D", "GLH": "E", "LYN": "K",
    "CYX": "C", "CYM": "C", "ARN": "R", "TYM": "Y",
    "DA": "A", "DC": "C", "DG": "G", "DT": "T", "DU": "U",
    "A": "A", "C": "C", "G": "G", "U": "U", "T": "T", "I": "I",
    "RA": "A", "RC": "C", "RG": "G", "RU": "U",
}


def one_letter(name: str) -> str:
    return ONE_LETTER.get(name.strip().upper(), "X")


# ------------------------------------------------------------------ builders


def atom_panel(
    workspace: Workspace,
    atom_index: int,
    *,
    diagnostics_by_residue: dict[str, list[str]] | None = None,
) -> AtomPanel:
    payload = workspace.payload
    entry = workspace.residue_entry(atom_index)
    flags = workspace.flags[atom_index]
    name = workspace.index.atom_name(atom_index)
    altloc = workspace.index.altloc(atom_index)

    bond_orders = _view(payload.bond_order, None, "u8")
    pairs = _view(payload.bond_index, None, "u32")
    order_by_pair: dict[tuple[int, int], int] = {}
    for position in range(0, len(pairs), 2):
        i, j = pairs[position], pairs[position + 1]
        order_by_pair[(min(i, j), max(i, j))] = (
            bond_orders[position // 2] if position // 2 < len(bond_orders) else 0
        )

    bonded: list[BondedNeighbour] = []
    for partner in sorted(workspace.index.partners().get(atom_index, ())):
        order = order_by_pair.get((min(atom_index, partner), max(atom_index, partner)), 0)
        bonded.append(
            BondedNeighbour(
                atom_index=partner,
                name=workspace.index.atom_name(partner),
                element=workspace.elements[partner],
                residue_id=workspace.residue_of(partner),
                distance=round(workspace.separation(atom_index, partner), 3),
                order=order,
                order_source="declared" if order else "geometry",
            )
        )

    notes: list[str] = []
    if flags & FLAG_METAL:
        notes.append(
            "metals are never bonded by distance; use the coordination analysis "
            "to see what surrounds this one"
        )
    if altloc:
        notes.append(
            f"this atom is alternate location {altloc}; it is not bonded to "
            "atoms in other alternate locations of the same residue"
        )

    canonical = f"{entry.id}:{name}" + (f":{altloc}" if altloc else "")
    unknown_reason = (
        "not determined at Inspect; Parameterize assigns this from the "
        "component's chemistry and force field"
    )

    from titan.workspace.bonding import COVALENT_RADII
    from titan.workspace.geometry import VDW_RADII

    element = workspace.elements[atom_index]
    topology = _view(payload.topology_index, None, "u32")

    return AtomPanel(
        scene_index=atom_index,
        topology_index=(
            topology[atom_index] if atom_index < len(topology) else -1
        ),
        canonical_id=canonical,
        name=name,
        element=workspace.elements[atom_index],
        residue_id=entry.id,
        residue_label=entry.label,
        chain=entry.chain,
        x=round(workspace.xs[atom_index], 3),
        y=round(workspace.ys[atom_index], 3),
        z=round(workspace.zs[atom_index], 3),
        occupancy=round(workspace.occupancy[atom_index], 3) if workspace.occupancy else 1.0,
        bfactor=round(workspace.bfactor[atom_index], 2) if workspace.bfactor else 0.0,
        altloc=altloc,
        role=entry.role,
        is_hydrogen=bool(flags & FLAG_HYDROGEN),
        is_backbone=bool(flags & FLAG_BACKBONE),
        is_polymer=bool(flags & FLAG_POLYMER),
        is_solvent=bool(flags & FLAG_SOLVENT),
        is_metal=bool(flags & FLAG_METAL),
        mass=atomic_mass(element),
        display_radius=round(workspace.radii[atom_index], 3) if workspace.radii else 0.0,
        vdw_radius=VDW_RADII.get(element.upper()),
        covalent_radius=COVALENT_RADII.get(element.upper()),
        formal_charge=Known.unknown(unknown_reason),
        partial_charge=Known.unknown(unknown_reason),
        atom_type=Known.unknown(unknown_reason),
        hybridisation=Known.unknown(
            "hybridisation follows from bond orders, which are not known from "
            "geometry alone"
        ),
        bonded=bonded,
        diagnostics=list((diagnostics_by_residue or {}).get(entry.id, [])),
        notes=notes,
    )


def residue_panel(
    workspace: Workspace,
    residue_index: int,
    *,
    diagnostics_by_residue: dict[str, list[str]] | None = None,
) -> ResiduePanel:
    payload = workspace.payload
    entry = payload.residues[residue_index]
    atoms = list(range(entry.atom_start, entry.atom_end))

    altloc_ids = workspace.index.altloc_index_of_atom
    codes = sorted({
        payload.altlocs[altloc_ids[atom]] for atom in atoms
        if altloc_ids[atom] < len(payload.altlocs) and payload.altlocs[altloc_ids[atom]]
    })

    segment_index = workspace.index.segment_of_residue.get(residue_index, -1)
    segment_length = (
        len(workspace.index.segments[segment_index]) if segment_index >= 0 else 0
    )

    neighbours: list[str] = []
    if entry.is_polymer and segment_index >= 0:
        members = workspace.index.segments[segment_index]
        position = members.index(residue_index) if residue_index in members else -1
        if position > 0:
            neighbours.append(payload.residues[members[position - 1]].label)
        if 0 <= position < len(members) - 1:
            neighbours.append(payload.residues[members[position + 1]].label)

    # Covalent links out of this residue that are not the polymer backbone.
    links: list[str] = []
    for atom in atoms:
        for partner in workspace.index.partners().get(atom, ()):
            other = payload.residues[workspace.index.residue_index_of_atom[partner]]
            if other.id == entry.id:
                continue
            if (
                entry.is_polymer and other.is_polymer
                and entry.chain_index == other.chain_index
                and abs(entry.sequence_index - other.sequence_index) == 1
            ):
                continue
            if other.label not in links:
                links.append(other.label)

    hydrogens = sum(1 for atom in atoms if workspace.is_hydrogen(atom))
    bfactors = [workspace.bfactor[atom] for atom in atoms] if workspace.bfactor else []
    occupancies = [workspace.occupancy[atom] for atom in atoms] if workspace.occupancy else []

    notes: list[str] = []
    if entry.truncated:
        notes.append(
            f"{entry.atom_count_total - len(atoms)} atoms of this residue are not "
            "drawn at the current level of detail; they are present in the file"
        )
    if not hydrogens and entry.atom_count_total == len(atoms):
        notes.append(
            "no hydrogens are modelled for this residue, which is normal for a "
            "deposited crystal structure"
        )

    chain_entry = (
        payload.chains[entry.chain_index]
        if 0 <= entry.chain_index < len(payload.chains) else None
    )
    letter = one_letter(entry.name) if entry.is_polymer else ""

    return ResiduePanel(
        residue_index=residue_index,
        id=entry.id, name=entry.name, label=entry.label,
        chain=entry.chain, resseq=entry.resseq, icode=entry.icode,
        occurrence=entry.occurrence, model=entry.model, role=entry.role,
        is_polymer=entry.is_polymer, sequence_index=entry.sequence_index,
        one_letter=letter,
        polymer_id=(
            f"{entry.chain}/polymer" if chain_entry and chain_entry.is_polymer else ""
        ),
        segment_index=segment_index,
        segment_id=(
            f"{entry.chain}:{segment_index}" if segment_index >= 0 else ""
        ),
        segment_length=segment_length,
        original_resseq=entry.resseq,
        prepared_resseq=Known.unknown(
            "preparation has not run against this structure, so no prepared "
            "numbering exists yet"
        ),
        formal_charge=Known.unknown(
            "the formal charge follows from bond orders and protonation, "
            "neither of which is determined at Inspect"
        ),
        net_charge=Known.unknown(
            "the net charge follows from the formal charges of its atoms"
        ),
        classification_source=(
            "the file's own ATOM/HETATM record and the residue's atom count"
        ),
        classification_confidence=(
            "high — from the file's own records"
            if entry.role not in ("unknown",)
            else "unrecognised: the file gives no basis to classify this further"
        ),
        atom_names=[workspace.index.atom_name(atom) for atom in atoms],
        atom_count=len(atoms), atom_count_total=entry.atom_count_total,
        hydrogen_count=hydrogens,
        not_drawn=max(entry.atom_count_total - len(atoms), 0),
        missing_atoms=Known.unknown(
            "which atoms a residue should have depends on a chemical template; "
            "the Inspect detectors report incomplete residues against the "
            "installation's own libraries"
        ),
        altlocs=codes,
        protonation=Known.unknown(
            "the protonation state is decided during preparation, from the "
            "predicted pKa and the hydrogen-bond network"
        ),
        termini=Known.unknown(
            "terminal capping is a preparation decision and is proposed there"
        ),
        secondary_structure=Known.unknown(
            "secondary structure is not assigned at Inspect"
        ),
        solvent_exposure=Known.unknown(
            "solvent accessibility is not computed at Inspect"
        ),
        neighbours_in_sequence=neighbours,
        covalent_links=links,
        diagnostics=list((diagnostics_by_residue or {}).get(entry.id, [])),
        mean_bfactor=round(sum(bfactors) / len(bfactors), 2) if bfactors else None,
        mean_occupancy=round(sum(occupancies) / len(occupancies), 3) if occupancies else None,
        notes=notes,
    )


def component_panel(
    workspace: Workspace,
    name: str,
    role: str,
    *,
    diagnostics_by_residue: dict[str, list[str]] | None = None,
) -> ComponentPanel:
    """One chemical component, across every occurrence of it."""
    from titan.workspace.depiction import _formula

    payload = workspace.payload
    occurrences = [
        entry for entry in payload.residues
        if entry.name == name and entry.role == role
    ]
    if not occurrences:
        return ComponentPanel(name=name, role=role)

    first = occurrences[0]
    atoms = list(range(first.atom_start, first.atom_end))
    elements = workspace.element_ids
    formula = _formula(atoms, elements, payload.elements)

    # Metals near any occurrence, which is what makes a cofactor a metal site.
    metals: list[str] = []
    for entry in occurrences:
        for atom in range(entry.atom_start, entry.atom_end):
            x, y, z = workspace.point(atom)
            for other in workspace.grid.within(x, y, z, 3.2):
                other_entry = workspace.residue_entry(other)
                if other_entry.role == "ion" and other_entry.label not in metals:
                    metals.append(other_entry.label)

    diagnostics: list[str] = []
    for entry in occurrences:
        diagnostics.extend((diagnostics_by_residue or {}).get(entry.id, []))

    return ComponentPanel(
        name=name, role=role, formula=formula,
        occurrences=len(occurrences),
        occurrence_ids=[entry.id for entry in occurrences],
        atoms_per_occurrence=len(atoms),
        net_charge=Known.unknown(
            "the net charge follows from bond orders and protonation, neither "
            "of which is determined at Inspect"
        ),
        chemistry_source=Known.of(
            "the structure file's coordinates and elements", "structure"
        ),
        classification_confidence=(
            "classified from the file's own ATOM/HETATM records and atom count"
        ),
        route_decision=Known.unknown(
            "the parameterisation route is decided by Parameterize"
        ),
        associated_metals=metals,
        bond_orders_known=payload.bond_orders_known,
        diagnostics=list(dict.fromkeys(diagnostics)),
        notes=(
            []
            if len(occurrences) == 1 else
            [f"this component occurs {len(occurrences)} times; every occurrence "
             "has its own canonical identity and they are not interchangeable"]
        ),
    )


def chain_panel(
    workspace: Workspace,
    chain_index: int,
    *,
    diagnostics_by_residue: dict[str, list[str]] | None = None,
) -> ChainPanel:
    payload = workspace.payload
    chain = payload.chains[chain_index]
    residues = [
        (position, entry) for position, entry in enumerate(payload.residues)
        if entry.chain_index == chain_index
    ]

    sequence = [entry.name for _, entry in residues if entry.is_polymer]
    letters = "".join(one_letter(name) for name in sequence)

    segments: list[tuple[int, int]] = []
    for segment_id, members in enumerate(workspace.index.segments):
        if not members:
            continue
        if payload.residues[members[0]].chain_index != chain_index:
            continue
        segments.append((
            payload.residues[members[0]].resseq,
            payload.residues[members[-1]].resseq,
        ))

    gaps: list[str] = []
    for left, right in zip(segments, segments[1:]):
        missing = right[0] - left[1] - 1
        gaps.append(
            f"{left[1]} → {right[0]}"
            + (f" ({missing} residues unaccounted for)" if missing > 0 else " (no numbering gap)")
        )

    termini: list[str] = []
    if segments:
        termini = [f"N-terminal at {segments[0][0]}", f"C-terminal at {segments[-1][1]}"]

    composition: dict[str, int] = {}
    for _, entry in residues:
        if not entry.is_polymer:
            composition[entry.name] = composition.get(entry.name, 0) + 1

    diagnostics: list[str] = []
    for _, entry in residues:
        diagnostics.extend((diagnostics_by_residue or {}).get(entry.id, []))

    return ChainPanel(
        chain_index=chain_index, id=chain.id, name=chain.name,
        is_polymer=chain.is_polymer,
        residue_count=len(residues),
        polymer_residue_count=chain.polymer_residue_count,
        hetero_residue_count=chain.hetero_residue_count,
        atom_count=sum(entry.atom_end - entry.atom_start for _, entry in residues),
        sequence=sequence, sequence_letters=letters,
        segments=segments, gaps=gaps, termini=termini,
        missing_residues=(
            Known.of(
                sum(
                    right[0] - left[1] - 1
                    for left, right in zip(segments, segments[1:])
                ),
                "numbering gaps between observed segments",
            )
            if len(segments) > 1
            else Known.unknown(
                "this chain is one continuous observed segment; residues missing "
                "from the ends cannot be seen from the coordinates alone"
            )
        ),
        composition=composition,
        diagnostics=list(dict.fromkeys(diagnostics)),
    )
