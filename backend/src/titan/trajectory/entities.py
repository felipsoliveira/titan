"""The units periodicity is allowed to move.

A periodic image can be chosen for an atom, but it must not be chosen for an
atom *independently of the molecule it belongs to*. Shift one carbon of a ring
by a lattice vector and leave the rest, and the ring is drawn with a bond
stretching across the box. The picture is wrong in a way that looks like a
rendering bug rather than a coordinate error.

So the unit is the **connected molecule**, read from the topology's bond graph,
and every atom of an entity receives the same shift.

`imaging.molecule_partition` already finds the connected components; it returns
a flat list, which is enough for `autoimage_solute` and not enough here. A
continuous representation needs to know *what each entity is*, because the
anchor policy differs: an ion is its own coordinate, a ligand moves about its
centre, a polymer is anchored on a semantic selection.

**Classification is carried, not re-derived.** The Inspector already decided
what each residue is, and that decision travels through `PreparationMapping`
into `EntityLineage.residue_class`. Re-deriving it here from residue names would
be a second definition of what counts as water, and the two would drift the
first time someone added a residue name to one list and not the other. An entity
whose class does not resolve stays whole and carries a diagnostic; it is never
quietly treated as solvent.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.structure.lineage import LineageIndex
from titan.trajectory.imaging import molecule_partition

EntityCategory = Literal[
    "polymer",
    "ligand_or_cofactor",
    "solvent_molecule",
    "ion",
    "unknown_nonpolymer",
]

ENTITY_CATEGORIES: tuple[EntityCategory, ...] = (
    "polymer",
    "ligand_or_cofactor",
    "solvent_molecule",
    "ion",
    "unknown_nonpolymer",
)

#: Where a category's placement anchor comes from. Named, because "centre" is
#: ambiguous: a geometric centre and a centre of mass are different points, and
#: calling one the other is the kind of quiet error this project keeps finding.
AnchorPolicy = Literal[
    "semantic_selection",
    "geometric_centre",
    "single_atom",
]

#: `ComponentRole` mapped onto imaging categories. A translation, not a
#: classification: the role was decided where it was knowable and travelled here.
_ROLE_TO_CATEGORY: dict[str, EntityCategory] = {
    "polymer": "polymer",
    "modified_polymer": "polymer",
    "covalent_cofactor": "polymer",   # bonded to the chain; moves with it
    "ligand": "ligand_or_cofactor",
    "cofactor": "ligand_or_cofactor",
    "solvent": "solvent_molecule",
    "ion": "ion",
    "unknown_nonpolymer": "unknown_nonpolymer",
}

DEFAULT_ANCHORS: dict[EntityCategory, AnchorPolicy] = {
    "polymer": "semantic_selection",
    "ligand_or_cofactor": "geometric_centre",
    "solvent_molecule": "geometric_centre",
    "ion": "single_atom",
    "unknown_nonpolymer": "geometric_centre",
}


class ImagingEntity(BaseModel, frozen=True):
    """One connected molecule, and how its position is anchored."""

    entity_id: int
    atom_indices: tuple[int, ...]
    residue_indices: tuple[int, ...] = ()
    category: EntityCategory = "unknown_nonpolymer"
    connectivity_source: str = "topology_bond_graph"
    anchor_policy: AnchorPolicy = "geometric_centre"

    #: Where the category came from, and whether it was deduced rather than
    #: carried. An inferred category is usable and is not presented as known.
    classification_source: str = "unresolved"
    classification_inferred: bool = False
    bonded_to_polymer: bool = False

    #: Only for the panel. Never used to identify or classify anything.
    label: str = ""

    @property
    def atom_count(self) -> int:
        return len(self.atom_indices)

    @property
    def is_single_atom(self) -> bool:
        return len(self.atom_indices) == 1


class EntityPartition(BaseModel):
    """Every atom in the topology, assigned to exactly one imaging entity."""

    entities: list[ImagingEntity] = Field(default_factory=list)
    topology_atom_count: int = 0
    anchor_configuration: dict[str, str] = Field(default_factory=dict)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    def counts(self) -> dict[str, int]:
        counts = {category: 0 for category in ENTITY_CATEGORIES}
        for entity in self.entities:
            counts[entity.category] += 1
        return counts

    @property
    def unknown_count(self) -> int:
        return sum(1 for e in self.entities if e.category == "unknown_nonpolymer")

    def entity_of_atom(self, topology_atom_index: int) -> ImagingEntity | None:
        for entity in self.entities:
            if topology_atom_index in entity.atom_indices:
                return entity
        return None

    def fingerprint(self) -> str:
        """A hash of the partition, so a checkpoint can refuse a different one.

        Covers the atom grouping, the categories and the anchor policies: a
        checkpoint replayed against a partition that grouped atoms differently
        would apply shifts to the wrong sets.
        """
        import hashlib

        digest = hashlib.sha256()
        digest.update(str(self.topology_atom_count).encode())
        for entity in self.entities:
            digest.update(
                f"{entity.entity_id}|{entity.category}|{entity.anchor_policy}|"
                f"{','.join(str(i) for i in entity.atom_indices)};".encode()
            )
        return digest.hexdigest()

    def describe(self) -> str:
        counts = self.counts()
        parts = [f"{len(self.entities):,} entities"]
        parts.extend(
            f"{count:,} {name.replace('_', ' ')}"
            for name, count in counts.items()
            if count
        )
        return " · ".join(parts)


def build_entity_partition(
    topology,
    lineage: LineageIndex,
    *,
    anchors: dict[EntityCategory, AnchorPolicy] | None = None,
) -> EntityPartition:
    """Group the topology into imaging entities and classify each one.

    `topology` is a loaded ParmEd structure — the bond graph is the only source
    of connectivity. `lineage` carries the Inspector's classification.
    """
    policies = {**DEFAULT_ANCHORS, **(anchors or {})}
    partition = EntityPartition(
        topology_atom_count=len(topology.atoms),
        anchor_configuration={k: v for k, v in policies.items()},
    )

    groups = molecule_partition(topology)
    unresolved: list[int] = []
    inferred: list[int] = []

    # Which atoms belong to a standard polymer residue, so a component bonded to
    # one can be recognised as attached rather than free. Read from the
    # canonical set, never from a record type in a file.
    polymer_atoms = _polymer_atoms(topology, lineage)
    attached_atoms = atoms_bonded_to_polymer(topology, polymer_atoms)

    for entity_id, atoms in enumerate(sorted(groups, key=lambda g: min(g))):
        ordered = tuple(sorted(atoms))
        roles: set[str] = set()
        residue_names: set[str] = set()
        residues: set[int] = set()
        label = ""
        for index in ordered:
            atom = lineage.atom_by_topology_index(index)
            if atom is None:
                continue
            residue = atom.residue
            if residue.topology_residue_index is not None:
                residues.add(residue.topology_residue_index)
            roles.add(getattr(residue, "component_role", "unknown_nonpolymer"))
            residue_names.add(residue.residue_name)
            if not label:
                label = f"{residue.residue_name} {residue.original}"

        attached = bool(attached_atoms.intersection(ordered))
        category, classification = _category_for(
            roles, residue_names, ordered, attached
        )
        if classification.inferred:
            inferred.append(entity_id)
        if category == "unknown_nonpolymer":
            unresolved.append(entity_id)

        partition.entities.append(
            ImagingEntity(
                entity_id=entity_id,
                atom_indices=ordered,
                residue_indices=tuple(sorted(residues)),
                category=category,
                anchor_policy=policies[category],
                label=label,
                classification_source=classification.source,
                classification_inferred=classification.inferred,
                bonded_to_polymer=classification.bonded_to_polymer,
            )
        )

    covered = sum(e.atom_count for e in partition.entities)
    if covered != partition.topology_atom_count:
        partition.diagnostics.append(
            Diagnostic(
                code="ENTITIES.INCOMPLETE_PARTITION",
                severity="critical",
                title=(
                    f"{covered:,} of {partition.topology_atom_count:,} atoms were "
                    "assigned to an entity"
                ),
                detail=(
                    "Every atom must belong to exactly one imaging unit. An atom "
                    "outside the partition would keep its stored image while its "
                    "molecule moved, which draws a bond across the box."
                ),
                source="trajectory.entities",
            )
        )

    if inferred and not unresolved:
        partition.diagnostics.append(
            Diagnostic(
                code="ENTITIES.CLASSIFICATION_INFERRED",
                severity="info",
                title=(
                    f"{len(inferred):,} entities were classified from connectivity "
                    "rather than from a recorded role"
                ),
                detail=(
                    "No earlier stage carried a component role for them, so the "
                    "category was deduced from the bond graph and the canonical "
                    "residue sets. That is a weaker claim than a role that "
                    "travelled from the original structure, and it is recorded as "
                    "inferred rather than presented as known.\n\n"
                    "`ATOM` and `HETATM` were not consulted: tleap's savePdb "
                    "writes every atom as ATOM, so the column carries no chemistry."
                ),
                source="trajectory.entities",
                hint="Import the structure through the Inspector to carry roles forward.",
            )
        )

    if unresolved:
        partition.diagnostics.append(
            Diagnostic(
                code="ENTITIES.UNCLASSIFIED",
                severity="warning",
                title=(
                    f"{len(unresolved):,} entities could not be classified from the "
                    "Inspector's residue classes"
                ),
                detail=(
                    "They are kept whole and imaged about their geometric centre, "
                    "which is safe. They are *not* assumed to be solvent or ions: "
                    "an ion is imaged as a single atom and a water as a small rigid "
                    "molecule, and guessing either for an unknown entity would move "
                    "it by a lattice vector for the wrong reason.\n\n"
                    f"Entity ids: {', '.join(str(i) for i in unresolved[:12])}"
                    + (" …" if len(unresolved) > 12 else "")
                ),
                source="trajectory.entities",
                hint="Run the Inspector on this structure so its residues are classified.",
            )
        )

    partition.diagnostics.append(
        Diagnostic(
            code="ENTITIES.PARTITIONED",
            severity="info",
            title=partition.describe(),
            detail=(
                "Connectivity from the topology bond graph. Every atom of an entity "
                "receives the same lattice shift, so molecules cannot be torn."
            ),
            source="trajectory.entities",
        )
    )
    return partition


def _polymer_atoms(topology, lineage: LineageIndex) -> set[int]:
    """Atoms belonging to a component already known to be polymer."""
    found: set[int] = set()
    for atom in lineage.atoms:
        if getattr(atom.residue, "component_role", "") in ("polymer", "modified_polymer"):
            found.add(atom.topology_atom_index)
    if found:
        return found
    # No lineage role to go on: fall back to the canonical residue set, which is
    # a chemical vocabulary rather than a file column.
    from titan.protocol.selection import _POLYMER

    for residue in topology.residues:
        if residue.name.strip().upper() in _POLYMER:
            found.update(a.idx for a in residue.atoms)
    return found


def atoms_bonded_to_polymer(topology, polymer_atoms: set[int]) -> set[int]:
    """Non-polymer atoms sharing a bond with a polymer atom.

    Computed **once**, in a single pass over the bond list. The obvious form —
    scanning every bond for every entity — is 77,370 x 275,082 on the PfPK2
    system, which does not finish. Connectivity answers "is this attached?";
    `HETATM` does not, and neither does a nested loop.
    """
    attached: set[int] = set()
    if not polymer_atoms:
        return attached
    for bond in topology.bonds:
        a, b = bond.atom1.idx, bond.atom2.idx
        if a in polymer_atoms and b not in polymer_atoms:
            attached.add(b)
        elif b in polymer_atoms and a not in polymer_atoms:
            attached.add(a)
    return attached


def _category_for(
    roles: set[str],
    residue_names: set[str],
    atoms: tuple[int, ...],
    attached: bool,
):
    """Turn the carried roles into an imaging category, or infer one.

    The carried role wins. Only when nothing carried a usable role does this
    fall back to connectivity and the canonical residue sets — and it records
    that it did.
    """
    from titan.structure.components import (
        ComponentClassification,
        infer_from_connectivity,
    )

    known = {r for r in roles if r and r != "unknown_nonpolymer"}
    if known:
        # A component bonded to the chain moves with the chain, whatever else it
        # is: a covalent cofactor is not a free ligand.
        if known & {"polymer", "modified_polymer", "covalent_cofactor"}:
            return "polymer", ComponentClassification(
                role="polymer" if known == {"polymer"} else "modified_polymer",
                source="original_structure", bonded_to_polymer=True,
            )
        if known == {"ion"}:
            role = "ion" if len(atoms) == 1 else "cofactor"
            return _ROLE_TO_CATEGORY[role], ComponentClassification(
                role=role, source="original_structure"  # type: ignore[arg-type]
            )
        if known == {"solvent"}:
            return "solvent_molecule", ComponentClassification(
                role="solvent", source="original_structure"
            )
        primary = sorted(known)[0]
        return _ROLE_TO_CATEGORY.get(primary, "unknown_nonpolymer"), (
            ComponentClassification(role=primary, source="original_structure")  # type: ignore[arg-type]
        )

    classification = infer_from_connectivity(
        residue_names=residue_names,
        atom_count=len(atoms),
        bonded_to_polymer=attached,
        residue_count=max(1, len(residue_names)),
    )
    return _ROLE_TO_CATEGORY.get(classification.role, "unknown_nonpolymer"), classification
