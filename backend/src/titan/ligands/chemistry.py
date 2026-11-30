"""Chemical sanity checks on a parameterised ligand.

These checks exist because "tleap accepted it" is not the same as "the chemistry
is right". They were designed against two real parameter sets for the same two
ligands, one sound and one not:

    param/ADP        27 atoms,  0 H, carbons typed c1/c2, all bond orders 1
    param_Hfix/ADP   39 atoms, 12 H, carbons typed c3/ca/cd, orders 1/2/ar

Both load in tleap without an error. The first is ADP with no hydrogens and an
sp1 carbon in the ribose — the signature of antechamber run on a PDB, which
carries neither hydrogens nor bond orders.

A note on what does *not* work: comparing each atom's neighbour count against
the connectivity its GAFF type implies catches the broken PEP, but **not** the
broken ADP, because antechamber assigned types that are self-consistent with the
hydrogen-free connectivity it saw. The decisive signals are the absent hydrogens
and the uniformly single bond orders. The connectivity check is kept because it
catches a different failure, not because it catches this one.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.ligands.mol2 import Mol2File

#: Two-character GAFF types resolved before the single-character fallback, so
#: that 'cl' is chlorine rather than a carbon named 'c' followed by 'l'.
_TWO_CHAR_ELEMENTS: dict[str, str] = {"cl": "Cl", "br": "Br"}

_PREFIX_ELEMENTS: dict[str, str] = {
    "c": "C",
    "h": "H",
    "n": "N",
    "o": "O",
    "p": "P",
    "s": "S",
    "f": "F",
    "i": "I",
}

#: Number of bonded neighbours a GAFF type implies. Only types whose valence is
#: unambiguous are listed; anything absent is not checked.
_EXPECTED_DEGREE: dict[str, int] = {
    # carbon
    "c": 3, "c1": 2, "c2": 3, "c3": 4, "ca": 3, "cc": 3, "cd": 3, "ce": 3,
    "cf": 3, "cp": 3, "cq": 3, "cu": 3, "cv": 3, "cx": 3, "cy": 4, "cz": 3,
    "c5": 4, "c6": 4,
    # nitrogen
    "n": 3, "n1": 1, "n2": 2, "n3": 3, "n4": 4, "na": 3, "nb": 2, "nc": 2,
    "nd": 2, "ne": 2, "nf": 2, "nh": 3, "no": 3,
    # oxygen
    "o": 1, "oh": 2, "os": 2, "ow": 2,
    # phosphorus and sulfur
    "p2": 2, "p3": 3, "p4": 4, "p5": 4,
    "s": 1, "s2": 1, "s4": 3, "s6": 4, "sh": 2, "ss": 2,
    # hydrogen and halogens
    "h1": 1, "h2": 1, "h3": 1, "h4": 1, "h5": 1, "ha": 1, "hc": 1, "hn": 1,
    "ho": 1, "hp": 1, "hs": 1, "hw": 1, "hx": 1,
    "f": 1, "cl": 1, "br": 1, "i": 1,
}

#: sp1 types. Legitimate only in nitriles, alkynes and allenes.
_SP1_TYPES = {"c1", "n1"}

#: sp2 and aromatic carbon/nitrogen types. Their presence means the molecule has
#: multiple bonds, so a file whose every bond is order 1 has lost that.
_UNSATURATED_TYPES = {
    "c", "c2", "ca", "cc", "cd", "ce", "cf", "cp", "cq", "cu", "cv", "cz",
    "n2", "na", "nb", "nc", "nd", "ne", "nf", "no",
}

#: Charge sum tolerances against the nearest integer.
CHARGE_WARNING_TOLERANCE = 0.01
CHARGE_ERROR_TOLERANCE = 0.05


def element_of_type(atom_type: str) -> str | None:
    """Element implied by a GAFF/MD toolkit atom type."""
    lowered = atom_type.strip().lower()
    if not lowered:
        return None
    if lowered[:2] in _TWO_CHAR_ELEMENTS:
        return _TWO_CHAR_ELEMENTS[lowered[:2]]
    return _PREFIX_ELEMENTS.get(lowered[0])


def element_of_name(atom_name: str) -> str | None:
    """Element guessed from a PDB-style atom name, e.g. 'C5'' -> C, 'CL1' -> Cl.

    PDB atom names are not a reliable element source — this is a cross-check
    against the atom type, not a substitute for it.
    """
    stripped = atom_name.strip().lstrip("0123456789")
    if not stripped:
        return None
    two = stripped[:2].capitalize()
    if two in ("Cl", "Br", "Zn", "Mg", "Fe", "Mn", "Ca", "Na", "Se"):
        return two
    first = stripped[0].upper()
    return first if first.isalpha() else None


class LigandFacts(BaseModel):
    """A compact summary the UI can show without re-reading the file."""

    residue_name: str = ""
    atom_count: int = 0
    heavy_atom_count: int = 0
    hydrogen_count: int = 0
    total_charge: float = 0.0
    nearest_integer_charge: int = 0
    charge_method: str = ""
    element_counts: dict[str, int] = Field(default_factory=dict)
    atom_types: dict[str, int] = Field(default_factory=dict)
    bond_orders: list[str] = Field(default_factory=list)
    fragment_count: int = 1

    @property
    def formula(self) -> str:
        order = ["C", "H", "N", "O", "P", "S"]
        parts = []
        for element in order:
            count = self.element_counts.get(element)
            if count:
                parts.append(f"{element}{count if count > 1 else ''}")
        for element, count in sorted(self.element_counts.items()):
            if element not in order:
                parts.append(f"{element}{count if count > 1 else ''}")
        return "".join(parts)


def summarise(mol2: Mol2File) -> LigandFacts:
    elements: dict[str, int] = {}
    types: dict[str, int] = {}
    for atom in mol2.atoms:
        element = element_of_type(atom.atom_type) or "?"
        elements[element] = elements.get(element, 0) + 1
        types[atom.atom_type] = types.get(atom.atom_type, 0) + 1

    total = mol2.total_charge
    names = mol2.residue_names
    return LigandFacts(
        residue_name=names[0] if names else mol2.molecule_name,
        atom_count=len(mol2.atoms),
        heavy_atom_count=mol2.heavy_atom_count,
        hydrogen_count=mol2.hydrogen_count,
        total_charge=round(total, 6),
        nearest_integer_charge=round(total),
        charge_method=mol2.charge_method,
        element_counts=elements,
        atom_types=types,
        bond_orders=sorted(mol2.bond_orders_present),
        fragment_count=len(mol2.fragments()),
    )


def check_chemistry(
    mol2: Mol2File,
    *,
    declared_charge: int | None = None,
    label: str | None = None,
) -> list[Diagnostic]:
    """Validate a MOL2 as a candidate MD ligand."""
    facts = summarise(mol2)
    where = label or facts.residue_name or str(mol2.path or "ligand")
    diagnostics: list[Diagnostic] = []

    if not mol2.atoms:
        return [
            Diagnostic(
                code="LIGAND.EMPTY",
                severity="critical",
                title="The MOL2 file contains no atoms",
                detail="No @<TRIPOS>ATOM records were parsed.",
                source="ligands.chemistry",
                location=where,
            )
        ]

    diagnostics.extend(_check_hydrogens(facts, where))
    diagnostics.extend(_check_bond_orders(mol2, facts, where))
    diagnostics.extend(_check_hybridisation(mol2, facts, where))
    diagnostics.extend(_check_connectivity(mol2, where))
    diagnostics.extend(_check_charge(facts, declared_charge, where))
    diagnostics.extend(_check_naming(mol2, facts, where))
    diagnostics.extend(_check_fragments(facts, where))
    return diagnostics


# ----------------------------------------------------------------- individual


def _check_hydrogens(facts: LigandFacts, where: str) -> list[Diagnostic]:
    has_carbon = facts.element_counts.get("C", 0) > 0
    if not has_carbon or facts.hydrogen_count > 0:
        return []
    return [
        Diagnostic(
            code="LIGAND.NO_HYDROGENS",
            severity="critical",
            title=f"{where} has no hydrogens",
            detail=(
                f"{facts.heavy_atom_count} heavy atoms and not one hydrogen. An all-atom "
                "force field like GAFF2 requires explicit hydrogens: without them the "
                "molecule has the wrong mass, the wrong charge distribution and the wrong "
                "hydrogen-bonding behaviour.\n\n"
                "This is what antechamber produces when it is given a PDB, which carries "
                "neither hydrogens nor bond orders."
            ),
            source="ligands.chemistry",
            location=where,
            hint=(
                "Re-parameterise from an SDF or a MOL2 with explicit hydrogens and the "
                "protonation state you intend to simulate."
            ),
        )
    ]


def _check_bond_orders(mol2: Mol2File, facts: LigandFacts, where: str) -> list[Diagnostic]:
    orders = mol2.bond_orders_present
    if not orders or orders != {"1"}:
        return []
    unsaturated = sorted(t for t in facts.atom_types if t.lower() in _UNSATURATED_TYPES)
    if not unsaturated:
        return []
    return [
        Diagnostic(
            code="LIGAND.FLAT_BOND_ORDERS",
            severity="warning",
            title=f"{where} declares every bond as single, but is typed as unsaturated",
            detail=(
                "Atom types present: "
                + ", ".join(unsaturated)
                + ". These imply double, aromatic or conjugated bonds, yet every bond in "
                "the file has order 1.\n\n"
                "The MD toolkit topology is built from the atom types, so tleap may still "
                "produce a usable system. Anything else that reads this MOL2 — a viewer, "
                "RDKit, a docking tool — will see the wrong molecule."
            ),
            source="ligands.chemistry",
            location=where,
            hint="Bond orders are usually lost when the source structure was a PDB.",
        )
    ]


def _check_hybridisation(mol2: Mol2File, facts: LigandFacts, where: str) -> list[Diagnostic]:
    sp1 = [a for a in mol2.atoms if a.atom_type.lower() in _SP1_TYPES]
    if not sp1:
        return []
    has_triple = any(bond.order == "3" for bond in mol2.bonds)
    if has_triple:
        return []
    return [
        Diagnostic(
            code="LIGAND.IMPLAUSIBLE_HYBRIDISATION",
            severity="warning",
            title=f"{where} has {len(sp1)} sp-hybridised atoms but no triple bonds",
            detail=(
                "sp1 types (c1, n1) belong to alkynes, nitriles and allenes. Assigned "
                "elsewhere they usually mean the perception step saw the wrong "
                "connectivity.\n\n"
                + ", ".join(f"{a.name} ({a.atom_type})" for a in sp1[:10])
            ),
            source="ligands.chemistry",
            location=where,
            hint="Check the hybridisation against the molecule you intended to build.",
        )
    ]


def _check_connectivity(mol2: Mol2File, where: str) -> list[Diagnostic]:
    degrees = mol2.degree()
    mismatches: list[str] = []
    for atom in mol2.atoms:
        expected = _EXPECTED_DEGREE.get(atom.atom_type.lower())
        if expected is None:
            continue
        actual = degrees.get(atom.serial, 0)
        if actual != expected:
            mismatches.append(
                f"{atom.name} ({atom.atom_type}): {actual} bonds, type implies {expected}"
            )
    if not mismatches:
        return []
    return [
        Diagnostic(
            code="LIGAND.CONNECTIVITY_MISMATCH",
            severity="error",
            title=f"{where}: {len(mismatches)} atoms are bonded inconsistently with their type",
            detail=(
                "The atom type states a hybridisation the connectivity does not "
                "support.\n\n" + "\n".join(mismatches[:12])
            ),
            source="ligands.chemistry",
            location=where,
            hint="Usually means missing hydrogens or a bond the perception step missed.",
        )
    ]


def _check_charge(
    facts: LigandFacts, declared: int | None, where: str
) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []
    deviation = abs(facts.total_charge - facts.nearest_integer_charge)

    if deviation > CHARGE_ERROR_TOLERANCE:
        diagnostics.append(
            Diagnostic(
                code="LIGAND.NON_INTEGRAL_CHARGE",
                severity="error",
                title=f"{where} carries a non-integral total charge of {facts.total_charge:+.4f}",
                detail=(
                    "Partial charges must sum to the molecule's formal charge. A deviation "
                    "this large means the charge fit failed or atoms are missing."
                ),
                source="ligands.chemistry",
                location=where,
            )
        )
    elif deviation > CHARGE_WARNING_TOLERANCE:
        diagnostics.append(
            Diagnostic(
                code="LIGAND.CHARGE_ROUNDING",
                severity="warning",
                title=f"{where} charge sums to {facts.total_charge:+.4f}",
                detail=(
                    f"Off the nearest integer ({facts.nearest_integer_charge:+d}) by "
                    f"{deviation:.4f}. Small residues are normal rounding in the MOL2's "
                    "six decimal places; larger ones are not."
                ),
                source="ligands.chemistry",
                location=where,
            )
        )

    if declared is not None and facts.nearest_integer_charge != declared:
        diagnostics.append(
            Diagnostic(
                code="LIGAND.CHARGE_MISMATCH",
                severity="error",
                title=(
                    f"{where} was declared as {declared:+d} but its charges sum to "
                    f"{facts.nearest_integer_charge:+d}"
                ),
                detail=(
                    "The declared formal charge and the parameter file disagree. One of "
                    "them describes a different protonation state."
                ),
                source="ligands.chemistry",
                location=where,
                hint="Confirm which protonation state you intend to simulate.",
            )
        )

    return diagnostics


def _check_naming(mol2: Mol2File, facts: LigandFacts, where: str) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []

    names = mol2.atom_names
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        diagnostics.append(
            Diagnostic(
                code="LIGAND.DUPLICATE_ATOM_NAMES",
                severity="error",
                title=f"{where} has {len(duplicates)} repeated atom names",
                detail=(
                    "Atom names must be unique within a residue: they are how tleap "
                    "matches PDB atoms to the template.\n\n" + ", ".join(duplicates[:15])
                ),
                source="ligands.chemistry",
                location=where,
            )
        )

    residues = mol2.residue_names
    if len(residues) > 1:
        diagnostics.append(
            Diagnostic(
                code="LIGAND.MULTIPLE_RESIDUES",
                severity="error",
                title=f"{where} spans {len(residues)} residue names",
                detail=(
                    "A parameter set describes one residue. Found: " + ", ".join(residues)
                ),
                source="ligands.chemistry",
                location=where,
            )
        )

    if facts.residue_name and len(facts.residue_name) > 4:
        diagnostics.append(
            Diagnostic(
                code="LIGAND.RESIDUE_NAME_TOO_LONG",
                severity="error",
                title=f"Residue name {facts.residue_name!r} exceeds four characters",
                detail="MD toolkit topology and PDB records cannot represent it.",
                source="ligands.chemistry",
                location=where,
            )
        )

    disagreements = [
        f"{atom.name} (type {atom.atom_type} -> {element_of_type(atom.atom_type)}, "
        f"name -> {element_of_name(atom.name)})"
        for atom in mol2.atoms
        if element_of_type(atom.atom_type)
        and element_of_name(atom.name)
        and element_of_type(atom.atom_type) != element_of_name(atom.name)
    ]
    if disagreements:
        diagnostics.append(
            Diagnostic(
                code="LIGAND.ELEMENT_DISAGREEMENT",
                severity="warning",
                title=f"{where}: {len(disagreements)} atom names disagree with their type",
                detail=(
                    "PDB-style names are not authoritative, but a systematic disagreement "
                    "points at a mis-typed file.\n\n" + "\n".join(disagreements[:10])
                ),
                source="ligands.chemistry",
                location=where,
            )
        )

    unknown = sorted(
        {a.atom_type for a in mol2.atoms if element_of_type(a.atom_type) is None}
    )
    if unknown:
        diagnostics.append(
            Diagnostic(
                code="LIGAND.UNKNOWN_ATOM_TYPE",
                severity="warning",
                title=f"{where} uses {len(unknown)} unrecognised atom types",
                detail=", ".join(unknown),
                source="ligands.chemistry",
                location=where,
                hint="They may come from a force field TITAN does not know yet.",
            )
        )

    return diagnostics


def _check_fragments(facts: LigandFacts, where: str) -> list[Diagnostic]:
    if facts.fragment_count <= 1:
        return []
    return [
        Diagnostic(
            code="LIGAND.MULTI_FRAGMENT",
            severity="error",
            title=f"{where} contains {facts.fragment_count} disconnected fragments",
            detail=(
                "A charge fit spread over several molecules is not meaningful, and tleap "
                "would build them as a single residue."
            ),
            source="ligands.chemistry",
            location=where,
            hint="Split the file and parameterise each species separately.",
        )
    ]
