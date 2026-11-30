"""What a component *is*, carried from where it was known.

The four ADP and four PEP of the PfPK2 system came out of the imaging partition
as `unknown_nonpolymer`. The cause was not a missing rule: it was asking the
wrong file. `tleap`'s `savePdb` writes **every** atom as an `ATOM` record —
measured, 148 ATOM and zero HETATM for ADP and PEP — and the classifier used
`hetero` as evidence. Reclassifying from that file threw away information the
project already had.

The obvious patch makes it worse:

    a non-standard residue with more than one atom is a ligand

That turns a covalently bound cofactor into a free ligand, a glycan into a
ligand, a modified residue in the middle of a chain into a ligand, and a lipid
into a ligand. Each of those is a different thing to a force field, to a
restraint mask, and to the unit periodicity is allowed to move.

So the category travels:

    original structure -> preparation -> tleap -> topology -> imaging entity

and is only *inferred* when there is no lineage to travel along — in which case
it says so, and says how confident it is.

**`ATOM`/`HETATM` is not chemical authority anywhere in this module.** It is a
column in a file format that several producers fill differently. Connectivity,
the canonical residue sets and the recorded history are.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

#: What a component is, for every consumer that has to treat it differently.
#: Deliberately finer than "ligand or not": a covalent cofactor moves with the
#: chain under periodicity, a free ligand does not, and a modified residue is
#: part of the polymer even though its name is not in any standard list.
ComponentRole = Literal[
    "polymer",
    "modified_polymer",
    "ligand",
    "cofactor",
    "covalent_cofactor",
    "solvent",
    "ion",
    "unknown_nonpolymer",
]

COMPONENT_ROLES: tuple[ComponentRole, ...] = (
    "polymer",
    "modified_polymer",
    "ligand",
    "cofactor",
    "covalent_cofactor",
    "solvent",
    "ion",
    "unknown_nonpolymer",
)

#: Roles that move with the polymer when periodicity is applied. A covalent
#: cofactor imaged as a free molecule is a bond drawn across the box.
BOUND_TO_POLYMER: frozenset[str] = frozenset(
    {"polymer", "modified_polymer", "covalent_cofactor"}
)

#: Where a classification came from, in decreasing authority.
ClassificationSource = Literal[
    "original_structure",
    "preparation_plan",
    "ligand_parameters",
    "topology_connectivity",
    "canonical_residue_set",
    "unresolved",
]

#: How much the source is worth. Used to decide which of two sources wins and
#: to tell the user when a category was inferred rather than known.
SOURCE_CONFIDENCE: dict[str, float] = {
    "original_structure": 1.0,
    "preparation_plan": 0.95,
    "ligand_parameters": 0.9,
    "topology_connectivity": 0.6,
    "canonical_residue_set": 0.5,
    "unresolved": 0.0,
}

#: The Inspector's `ResidueClass`, mapped onto component roles. A translation of
#: a canonical vocabulary — not a classification.
_FROM_RESIDUE_CLASS: dict[str, ComponentRole] = {
    "amino_acid": "polymer",
    "nucleic_acid": "polymer",
    "modified": "modified_polymer",
    "water": "solvent",
    "ion": "ion",
    "ligand": "ligand",
}


class ComponentClassification(BaseModel, frozen=True):
    """One component's role, and the evidence for it."""

    role: ComponentRole = "unknown_nonpolymer"
    source: ClassificationSource = "unresolved"
    bonded_to_polymer: bool = False
    inferred: bool = Field(
        default=False,
        description="True when no lineage carried the role and it was deduced",
    )
    note: str = ""

    @property
    def confidence(self) -> float:
        return SOURCE_CONFIDENCE.get(self.source, 0.0)

    @property
    def moves_with_polymer(self) -> bool:
        return self.role in BOUND_TO_POLYMER

    def describe(self) -> str:
        parts = [self.role.replace("_", " ")]
        parts.append(f"from {self.source.replace('_', ' ')}")
        if self.inferred:
            parts.append("inferred")
        return " · ".join(parts)


def from_residue_class(residue_class: str) -> ComponentRole | None:
    """Translate the Inspector's vocabulary, or admit it does not resolve."""
    return _FROM_RESIDUE_CLASS.get(residue_class)


def classify_from_lineage(residue) -> ComponentClassification:
    """The category an `EntityLineage` already carries.

    This is the path a real project takes: the original structure was read
    before `tleap` flattened it, the class travelled through the preparation
    mapping, and nothing needs to be re-derived.
    """
    role = from_residue_class(getattr(residue, "residue_class", "unknown"))
    if role is None:
        return ComponentClassification(role="unknown_nonpolymer", source="unresolved")
    return ComponentClassification(role=role, source="original_structure")


def infer_from_connectivity(
    *,
    residue_names: set[str],
    atom_count: int,
    bonded_to_polymer: bool,
    residue_count: int = 1,
) -> ComponentClassification:
    """The fallback, for a topology imported with no history behind it.

    Explicitly lower confidence, and explicitly *not* built on `ATOM`/`HETATM`.
    The evidence is: whether the residues are in the canonical polymer, water
    and ion sets, whether the component is covalently bonded to a polymer, and
    how many atoms and residues it has.
    """
    from titan.protocol.selection import _ION_NAMES, _POLYMER
    from titan.structure.snapshot import WATERS

    names = {n.strip().upper() for n in residue_names if n}
    standard = {n for n in names if n in _POLYMER}
    waters = {n for n in names if n in WATERS}
    ions = {n for n in names if n in _ION_NAMES}
    unknown = names - standard - waters - ions

    if standard and not unknown:
        return ComponentClassification(
            role="polymer", source="canonical_residue_set", inferred=True,
            bonded_to_polymer=True,
            note="every residue is in the canonical polymer set",
        )

    if standard and unknown:
        # A chain carrying residues no list knows: a modified residue, or a
        # covalently attached group. Either way it belongs to the polymer and
        # must not be imaged as a free molecule.
        return ComponentClassification(
            role="modified_polymer", source="topology_connectivity", inferred=True,
            bonded_to_polymer=True,
            note=(
                f"bonded to standard polymer residues alongside {len(unknown)} "
                "the canonical sets do not contain"
            ),
        )

    if waters and not unknown and not standard:
        return ComponentClassification(
            role="solvent", source="canonical_residue_set", inferred=True,
            note="the canonical water set",
        )

    if ions and not unknown and not standard and atom_count == residue_count:
        return ComponentClassification(
            role="ion", source="canonical_residue_set", inferred=True,
            note="a single-atom component in the canonical ion set",
        )

    if bonded_to_polymer:
        return ComponentClassification(
            role="covalent_cofactor", source="topology_connectivity", inferred=True,
            bonded_to_polymer=True,
            note=(
                "covalently bonded to a polymer chain, so it is not a free "
                "ligand and must move with it"
            ),
        )

    if atom_count > 1:
        # A free, multi-atom, non-standard component. This is the case the
        # naive patch would have called `ligand` outright; it is *probably* one,
        # and the confidence says so rather than the name pretending otherwise.
        return ComponentClassification(
            role="ligand", source="topology_connectivity", inferred=True,
            note=(
                "a free multi-atom component not in any canonical set; a "
                "cofactor, glycan or lipid would look the same here"
            ),
        )

    return ComponentClassification(
        role="unknown_nonpolymer", source="unresolved", inferred=True,
        note="a single unbonded atom that is not a known ion",
    )
