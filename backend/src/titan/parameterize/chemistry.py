"""Where a component's chemistry comes from, and how much that source is worth.

A PDB file does not contain a molecule. It contains atom names, elements and
coordinates — enough to draw, not enough to parameterise. The bond orders, the
formal charges and the protonation state have to come from somewhere, and which
somewhere decides whether the answer is a fact or a guess.

The hierarchy, in decreasing authority:

    1. a chemistry file the user supplied for this component   SDF, MOL2, SMILES
    2. a chemistry file found beside the project
    3. a library unit whose *identity* matches                 verified atom-by-atom
    4. mmCIF chemical component information
    5. connectivity declared in the structure                  CONECT records
    6. geometry                                                a proposal, no orders

Only the first four carry bond orders. Levels 5 and 6 produce a graph whose
edges have `order=None`, and the router refuses to send such a component down
any route that needs orders. That refusal is the point of the whole module:
antechamber will accept a PDB and produce a complete-looking parameter set for a
molecule with sp-hybridised carbons and no hydrogens, and nothing in the output
says so.

**Bond orders are never transferred without checking the atoms match.** A
chemistry file for a component is only applied after `atom_correspondence`
establishes which atom is which. Copying orders positionally is how a file
whose atom order differs by one silently puts a double bond in the wrong place.
"""

from __future__ import annotations

import hashlib
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from titan.diagnostics import Diagnostic
from titan.parameterize.graph import (
    TYPICAL_VALENCE,
    BondEvidence,
    GraphAtom,
    GraphBond,
    MoleculeGraph,
    atom_correspondence,
    propose_bonds_from_geometry,
)


class ChemistrySourceKind(str, Enum):
    """Where chemistry came from, in decreasing authority."""

    USER_CHEMISTRY_FILE = "user_chemistry_file"
    PROJECT_CHEMISTRY_FILE = "project_chemistry_file"
    COMPONENT_LIBRARY = "component_library"
    MMCIF_CHEM_COMP = "mmcif_chem_comp"
    STRUCTURE_CONNECTIVITY = "structure_connectivity"
    GEOMETRY_INFERENCE = "geometry_inference"


SOURCE_CONFIDENCE: dict[ChemistrySourceKind, float] = {
    ChemistrySourceKind.USER_CHEMISTRY_FILE: 1.00,
    ChemistrySourceKind.PROJECT_CHEMISTRY_FILE: 0.90,
    ChemistrySourceKind.COMPONENT_LIBRARY: 0.85,
    ChemistrySourceKind.MMCIF_CHEM_COMP: 0.80,
    ChemistrySourceKind.STRUCTURE_CONNECTIVITY: 0.55,
    ChemistrySourceKind.GEOMETRY_INFERENCE: 0.20,
}

#: Sources that carry bond orders. Everything else produces a skeleton.
SOURCES_WITH_ORDERS: frozenset[ChemistrySourceKind] = frozenset({
    ChemistrySourceKind.USER_CHEMISTRY_FILE,
    ChemistrySourceKind.PROJECT_CHEMISTRY_FILE,
    ChemistrySourceKind.COMPONENT_LIBRARY,
    ChemistrySourceKind.MMCIF_CHEM_COMP,
})

#: File extensions this build can read chemistry from.
READABLE_SUFFIXES: dict[str, str] = {
    ".sdf": "sdf", ".sd": "sdf", ".mol": "sdf", ".mdl": "sdf",
    ".mol2": "mol2",
    ".smi": "smiles", ".smiles": "smiles",
    ".cif": "mmcif", ".mmcif": "mmcif",
    ".json": "titan_chemistry",
}


class ChemistryEvidence(BaseModel):
    """One component's chemistry, and the provenance of every part of it."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    graph: MoleculeGraph
    source: ChemistrySourceKind
    source_path: str = ""
    source_sha256: str = ""
    #: Atom index in the structure -> atom index in the source file. Empty when
    #: the graph came from the structure itself.
    mapping: dict[int, int] = Field(default_factory=dict)
    ambiguities: list[str] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def confidence(self) -> float:
        return SOURCE_CONFIDENCE.get(self.source, 0.0)

    @property
    def carries_bond_orders(self) -> bool:
        return self.source in SOURCES_WITH_ORDERS and self.graph.has_bond_orders

    def describe(self) -> str:
        return (
            f"{self.source.value.replace('_', ' ')} "
            f"({self.confidence:.0%})"
            + (f" from {Path(self.source_path).name}" if self.source_path else "")
        )


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ------------------------------------------------------------------ readers


def read_sdf_graph(path: Path) -> MoleculeGraph:
    """The first record of an SDF/MDL molfile, as a graph.

    Hand-parsed rather than delegated, because the counts line and the fixed
    columns are the whole format and a dependency that reinterprets them would
    be a second answer to what the file says. V3000 is refused explicitly rather
    than misread as V2000 — the counts line differs and a V2000 parser reads
    garbage from it without failing.
    """
    text = Path(path).read_text(errors="replace")
    lines = text.splitlines()
    if len(lines) < 4:
        raise ValueError(f"{path.name} is too short to be an SDF")

    counts = lines[3]
    if "V3000" in counts.upper():
        raise ValueError(
            f"{path.name} is a V3000 molfile. This build reads V2000; a V2000 "
            "parser applied to V3000 reads the wrong columns and does not fail."
        )
    try:
        atom_count = int(counts[0:3])
        bond_count = int(counts[3:6])
    except ValueError as exc:
        raise ValueError(
            f"{path.name} has an unreadable counts line: {counts!r}"
        ) from exc

    atoms: list[GraphAtom] = []
    for index in range(atom_count):
        line = lines[4 + index]
        element = line[31:34].strip()
        if not element:
            raise ValueError(f"{path.name}: atom {index + 1} has no element symbol")
        atoms.append(
            GraphAtom(index=index, element=element.capitalize(), name=f"{element}{index + 1}")
        )

    bonds: list[GraphBond] = []
    for index in range(bond_count):
        line = lines[4 + atom_count + index]
        a = int(line[0:3]) - 1
        b = int(line[3:6]) - 1
        raw_order = int(line[6:9])
        # 4 is aromatic in the MDL query sense. Treated as 1.5 and flagged, not
        # silently promoted to 2 — an aromatic bond is neither single nor double.
        order = 1.5 if raw_order == 4 else float(raw_order)
        bonds.append(
            GraphBond(
                a=a, b=b, order=order, aromatic=raw_order == 4,
                evidence=BondEvidence.CHEMISTRY_FILE,
            )
        )

    # The charge block. `M  CHG` supersedes the legacy column, which is why the
    # legacy one is not read at all: a file carrying both and disagreeing is
    # answered by the property block.
    charges: dict[int, int] = {}
    for line in lines[4 + atom_count + bond_count:]:
        if line.startswith("M  CHG"):
            fields = line.split()[3:]
            for i in range(0, len(fields) - 1, 2):
                charges[int(fields[i]) - 1] = int(fields[i + 1])
        elif line.startswith("M  END"):
            break

    if charges:
        atoms = [
            atom.model_copy(update={"formal_charge": charges.get(atom.index, 0)})
            for atom in atoms
        ]

    aromatic_atoms = {b.a for b in bonds if b.aromatic} | {b.b for b in bonds if b.aromatic}
    atoms = [
        atom.model_copy(update={"aromatic": atom.index in aromatic_atoms})
        for atom in atoms
    ]

    return MoleculeGraph(
        atoms=atoms, bonds=bonds, evidence=BondEvidence.CHEMISTRY_FILE,
        source_description=f"SDF {Path(path).name}",
    )


def read_mol2_graph(path: Path) -> MoleculeGraph:
    """A MOL2 file as a graph, through the project's existing reader.

    Reuses `ligands/mol2.py` rather than parsing again: it already knows that
    `ar` is aromatic and that `am` is an amide, and a second implementation
    would eventually disagree with it about one of them.
    """
    from titan.ligands.mol2 import read_mol2

    parsed = read_mol2(path)
    atoms = [
        GraphAtom(
            index=atom.serial - 1,
            # MOL2 has no element column. The SYBYL type carries it before the
            # dot — `C.3`, `N.ar`, `O.co2` — and the project's own
            # `element_of_type` knows the cases where that is not simply the
            # first character.
            element=(_element_of(atom.atom_type, atom.name) or "").capitalize(),
            name=atom.name,
            formal_charge=0,
            aromatic=".ar" in atom.atom_type.lower(),
        )
        for atom in parsed.atoms
    ]
    known = {a.index for a in atoms}
    bonds: list[GraphBond] = []
    for bond in parsed.bonds:
        a, b = bond.origin - 1, bond.target - 1
        if a not in known or b not in known:
            continue
        raw = bond.order.strip().lower()
        if raw == "ar":
            order, aromatic = 1.5, True
        elif raw == "am":
            order, aromatic = 1.0, False     # an amide C–N is a single bond
        elif raw in ("1", "2", "3"):
            order, aromatic = float(raw), False
        else:
            # `du` (dummy), `un` (unknown) and anything else. Not guessed: an
            # unknown order stays unknown, which is what stops the component
            # taking a route that needs one.
            order, aromatic = None, False
        bonds.append(
            GraphBond(
                a=a, b=b, order=order, aromatic=aromatic,
                evidence=BondEvidence.CHEMISTRY_FILE,
            )
        )
    return MoleculeGraph(
        atoms=atoms, bonds=bonds, evidence=BondEvidence.CHEMISTRY_FILE,
        source_description=f"MOL2 {Path(path).name}",
    )


def _element_of(atom_type: str, name: str) -> str:
    """The element a MOL2 atom is, from its type and then its name."""
    from titan.ligands.chemistry import element_of_name, element_of_type

    return element_of_type(atom_type) or element_of_name(name) or ""


def read_conect_records(path: Path) -> dict[int, set[int]]:
    """Bonds a PDB declared, by atom serial number.

    CONECT is connectivity and nothing more: the format has no field for bond
    order. A graph built from it carries `order=None` on every edge, which is
    an accurate description of what the file said.
    """
    connectivity: dict[int, set[int]] = {}
    with open(path, "r", errors="replace") as handle:
        for raw in handle:
            if not raw.startswith("CONECT"):
                continue
            try:
                serial = int(raw[6:11])
            except ValueError:
                continue
            partners: set[int] = set()
            for start in (11, 16, 21, 26):
                field = raw[start:start + 5].strip()
                if field:
                    try:
                        partners.add(int(field))
                    except ValueError:
                        continue
            if partners:
                connectivity.setdefault(serial, set()).update(partners)
    return connectivity


def read_mmcif_chem_comp(path: Path, residue_name: str) -> MoleculeGraph | None:
    """Bond orders an mmCIF declared for a component, if it declares any.

    `_chem_comp_bond` is the only place in a structure file where bond orders
    are stated rather than implied. Most deposited mmCIFs do not carry it; a
    component dictionary does. Returns None when the block is absent, which the
    caller reads as "fall through to the next source" rather than as an error.
    """
    try:
        import gemmi
    except ImportError:  # pragma: no cover - gemmi is a hard dependency elsewhere
        return None

    try:
        document = gemmi.cif.read(str(path))
    except Exception:
        return None

    order_words = {
        "sing": 1.0, "single": 1.0, "doub": 2.0, "double": 2.0,
        "trip": 3.0, "triple": 3.0, "arom": 1.5, "aromatic": 1.5,
    }

    for block in document:
        table = block.find(
            "_chem_comp_bond.",
            ["comp_id", "atom_id_1", "atom_id_2", "value_order"],
        )
        if not table:
            continue
        rows = [row for row in table if row[0].strip("'\"") == residue_name]
        if not rows:
            continue

        names: list[str] = []
        for row in rows:
            for column in (1, 2):
                name = row[column].strip("'\"")
                if name not in names:
                    names.append(name)
        index_of = {name: i for i, name in enumerate(names)}
        atoms = [
            GraphAtom(index=i, element=_element_from_atom_name(name), name=name)
            for name, i in index_of.items()
        ]
        bonds = []
        for row in rows:
            first, second = row[1].strip("'\""), row[2].strip("'\"")
            word = row[3].strip("'\"").lower()
            order = order_words.get(word)
            bonds.append(
                GraphBond(
                    a=index_of[first], b=index_of[second], order=order,
                    aromatic=order == 1.5,
                    evidence=BondEvidence.STRUCTURE_DECLARED,
                )
            )
        return MoleculeGraph(
            atoms=atoms, bonds=bonds, evidence=BondEvidence.STRUCTURE_DECLARED,
            source_description=f"mmCIF _chem_comp_bond for {residue_name}",
        )
    return None


def _element_from_atom_name(name: str) -> str:
    """The element a PDB-style atom name implies.

    Only ever used for names coming out of a chemical component dictionary,
    where the convention holds. It is a fallback with a known failure mode —
    `CA` is both calcium and an alpha carbon — and the caller reconciles against
    the structure's own element column, which is authoritative.
    """
    stripped = name.strip()
    if len(stripped) >= 2 and stripped[:2].capitalize() in ("Cl", "Br", "Fe", "Mg", "Zn", "Mn", "Se"):
        return stripped[:2].capitalize()
    return stripped[:1].upper() if stripped else ""


# ---------------------------------------------------------------- resolution


def find_chemistry_files(directory: Path) -> list[Path]:
    """Chemistry files sitting in a directory, in a stable order."""
    if not Path(directory).is_dir():
        return []
    return sorted(
        path for path in Path(directory).iterdir()
        if path.is_file() and path.suffix.lower() in READABLE_SUFFIXES
    )


def read_chemistry_file(path: Path) -> MoleculeGraph:
    """Dispatch on the extension, refusing what this build cannot read."""
    kind = READABLE_SUFFIXES.get(Path(path).suffix.lower())
    if kind == "sdf":
        return read_sdf_graph(Path(path))
    if kind == "mol2":
        return read_mol2_graph(Path(path))
    raise ValueError(
        f"{Path(path).name}: this build reads chemistry from SDF and MOL2. "
        f"SMILES and mmCIF component dictionaries are recognised as sources and "
        f"are not read here yet."
    )


def apply_chemistry(
    skeleton: MoleculeGraph,
    donor: MoleculeGraph,
    *,
    source: ChemistrySourceKind,
    source_path: Path | None = None,
) -> ChemistryEvidence:
    """Transfer a donor's bond orders and charges onto a structure's atoms.

    The correspondence is established first and the transfer is refused if it
    cannot be. Copying positionally is the failure this guards against: an SDF
    whose atom order differs from the PDB's by a single swapped hydrogen puts
    every subsequent order on the wrong bond, and the result parameterises
    without complaint.

    The skeleton keeps its own atom indices and names, because those are what
    the structure and every mapping downstream are keyed on. Only the chemistry
    moves.
    """
    diagnostics: list[Diagnostic] = []

    if len(skeleton.atoms) != len(donor.atoms):
        # Hydrogens are the usual reason. A donor with explicit hydrogens and a
        # structure without them describe different protonation states, and
        # which one is intended is a decision, not a detail.
        return ChemistryEvidence(
            graph=skeleton, source=ChemistrySourceKind.GEOMETRY_INFERENCE,
            source_path=str(source_path or ""),
            ambiguities=[
                f"the structure has {len(skeleton.atoms)} atoms and the chemistry "
                f"source has {len(donor.atoms)}"
            ],
            diagnostics=[
                Diagnostic(
                    code="PARAMETERIZATION.CHEMISTRY_ATOM_COUNT_MISMATCH",
                    severity="error",
                    title=(
                        f"The chemistry source describes {len(donor.atoms)} atoms "
                        f"and this component has {len(skeleton.atoms)}"
                    ),
                    detail=(
                        "Bond orders cannot be transferred between two different "
                        "sets of atoms. The usual cause is explicit hydrogens in "
                        "one and not the other, which means the two describe "
                        "different protonation states."
                    ),
                    source="parameterize.chemistry",
                    location=str(source_path or ""),
                    hint=(
                        "Supply a chemistry file whose atoms match this component, "
                        "in the protonation state you intend to simulate."
                    ),
                )
            ],
        )

    # Skeleton against donor: the connectivity must match, the orders must
    # not be compared. The skeleton has none — that is why the donor exists.
    mapping = atom_correspondence(skeleton, donor, compare_orders=False)
    if mapping is None:
        # Fall back to element-multiset matching to say something useful about
        # *why*, rather than only that it failed.
        if skeleton.elements != donor.elements:
            reason = (
                f"the structure is {skeleton.formula} and the source is "
                f"{donor.formula}"
            )
        else:
            reason = (
                "the two have the same atoms and different connectivity, so no "
                "atom-by-atom correspondence exists"
            )
        return ChemistryEvidence(
            graph=skeleton, source=ChemistrySourceKind.GEOMETRY_INFERENCE,
            source_path=str(source_path or ""),
            ambiguities=[reason],
            diagnostics=[
                Diagnostic(
                    code="PARAMETERIZATION.CHEMISTRY_MAPPING_FAILED",
                    severity="error",
                    title="The chemistry source does not correspond to this component",
                    detail=(
                        f"{reason}.\n\nTransferring bond orders without a verified "
                        "correspondence puts them on the wrong bonds, and the "
                        "resulting parameters describe a different molecule."
                    ),
                    source="parameterize.chemistry",
                    location=str(source_path or ""),
                )
            ],
        )

    donor_by_index = {a.index: a for a in donor.atoms}
    atoms = [
        atom.model_copy(
            update={
                "formal_charge": donor_by_index[mapping[atom.index]].formal_charge,
                "aromatic": donor_by_index[mapping[atom.index]].aromatic,
                "stereo": donor_by_index[mapping[atom.index]].stereo,
            }
        )
        for atom in skeleton.atoms
    ]

    reverse = {v: k for k, v in mapping.items()}
    bonds = [
        GraphBond(
            a=reverse[bond.a], b=reverse[bond.b], order=bond.order,
            aromatic=bond.aromatic, evidence=BondEvidence.CHEMISTRY_FILE,
        )
        for bond in donor.bonds
        if bond.a in reverse and bond.b in reverse
    ]

    graph = MoleculeGraph(
        atoms=atoms, bonds=bonds,
        evidence=BondEvidence.CHEMISTRY_FILE,
        source_description=donor.source_description,
    )

    unknown = [b for b in graph.bonds if b.order is None]
    if unknown:
        diagnostics.append(
            Diagnostic(
                code="PARAMETERIZATION.BOND_ORDER_INCOMPLETE",
                severity="error",
                title=f"{len(unknown)} bonds in the chemistry source carry no order",
                detail=(
                    "The file was read and some of its bonds are typed `un` or `du`. "
                    "A partially ordered graph is not a molecule; the missing bonds "
                    "are exactly where it differs from what a reader would assume."
                ),
                source="parameterize.chemistry",
                location=str(source_path or ""),
            )
        )

    # Aggregated, not one per atom. A component with no explicit hydrogens has
    # an implausible valence on *every* heavy atom, and 27 identical findings
    # push everything else off the panel while saying one thing.
    implausible = graph.implausible_valences()
    if implausible:
        under_coordinated = sum(
            1 for atom, degree in implausible
            if degree < min(TYPICAL_VALENCE.get(atom.element.capitalize(), (degree,)))
        )
        missing_hydrogens = (
            graph.hydrogen_count == 0 and under_coordinated == len(implausible)
        )
        diagnostics.append(
            Diagnostic(
                code="PARAMETERIZATION.IMPLAUSIBLE_VALENCE",
                severity="error" if missing_hydrogens else "warning",
                title=(
                    f"{len(implausible)} atoms have no explicit hydrogens"
                    if missing_hydrogens
                    else f"{len(implausible)} atoms have an unusual number of bonds"
                ),
                detail=(
                    (
                        "Every heavy atom is bonded fewer times than its element "
                        "normally is, and the component carries no hydrogens at all. "
                        "A parameterisation from this describes a different molecule "
                        "— and produces a complete-looking parameter set doing it."
                        if missing_hydrogens
                        else "Reported rather than corrected: which bond is spurious "
                        "is not something the connectivity can say."
                    )
                    + "\n\n"
                    + "\n".join(
                        f"  {a.name or a.element}{a.index}: {a.element} with "
                        f"{d} bond(s), charge {a.formal_charge:+d}"
                        for a, d in implausible[:10]
                    )
                    + (f"\n  … and {len(implausible) - 10} more"
                       if len(implausible) > 10 else "")
                ),
                source="parameterize.chemistry",
                location=str(source_path or ""),
                hint=(
                    "Supply a chemistry file with explicit hydrogens in the "
                    "protonation state you intend to simulate."
                    if missing_hydrogens else None
                ),
            )
        )

    return ChemistryEvidence(
        graph=graph,
        source=source,
        source_path=str(source_path or ""),
        source_sha256=file_digest(source_path) if source_path else "",
        mapping=mapping,
        diagnostics=diagnostics,
    )


def chemistry_from_geometry(
    atoms: list[GraphAtom],
    coordinates: list[tuple[float, float, float]],
    *,
    note: str = "",
) -> ChemistryEvidence:
    """The last resort: connectivity proposed from distance, with no orders.

    Produced so that a component with no chemistry source can still be
    *described* — classified, counted, shown — not so it can be parameterised.
    Every route that needs orders checks `carries_bond_orders` and refuses.
    """
    bonds = propose_bonds_from_geometry(atoms, coordinates)
    graph = MoleculeGraph(
        atoms=atoms, bonds=bonds, evidence=BondEvidence.GEOMETRY,
        source_description=note or "connectivity proposed from interatomic distance",
    )
    return ChemistryEvidence(
        graph=graph,
        source=ChemistrySourceKind.GEOMETRY_INFERENCE,
        ambiguities=["bond orders are not derivable from distance"],
        diagnostics=[
            Diagnostic(
                code="PARAMETERIZATION.CHEMISTRY_FROM_GEOMETRY",
                severity="warning",
                title=(
                    f"The connectivity of this {graph.formula} component was proposed "
                    "from interatomic distances"
                ),
                detail=(
                    f"{len(bonds)} bonds were proposed and none of them has an order. "
                    "Distance says which atoms are close; it does not say whether a "
                    "bond is single, double or aromatic, and it cannot see a "
                    "hydrogen that is not in the file."
                ),
                source="parameterize.chemistry",
                hint="Supply an SDF or MOL2 for this component.",
            )
        ],
    )
