"""The canonical identity lineage.

One entity carries five different identities as it moves through the pipeline:

    original PDB      K 704 in chain A
    prepared PDB      K 683 in chain A          (renumbered, ADR 0006)
    tleap unit        residue 2681              (position in the unit, ADR 0002)
    topology          residue index 2680        (0-based, in the prmtop)
    scene             atom index 22060          (position in the rendered array)

Every one of those numbers is correct in its own frame of reference, and every
translation between them is a place where the wrong one can be used. It has
happened three times in this project already:

* tleap merged four K⁺ because it keys on `(name, resseq, icode)` and ignores
  the chain;
* disulfide bonds were nearly emitted against PDB numbering, where `bond mol.N`
  means the Nth residue of the unit;
* the restraint projection joined a *prepared* structure on *original*
  identities and lost every ligand atom — 148 of them — while the polymer
  matched by accident.

Each was found and fixed locally. This module exists so there is no longer a
local place to fix: every translation goes through `LineageIndex`, and nothing
reconstructs an identity from parts.

For anything dynamic the anchor is **`topology_atom_index`**. A trajectory frame
is an array of coordinates in topology order; the frame changes, the coordinate
changes, the chemical identity does not. Names and residue numbers stay in the
Inspector, where humans read them, and never enter the animation path.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from titan.structure.identity import ResidueUID
from titan.structure.plan import PreparationMapping, ResidueMappingEntry


class EntityLineage(BaseModel, frozen=True):
    """One residue, in every numbering the pipeline uses."""

    original: ResidueUID
    prepared: ResidueUID
    residue_name: str
    prepared_name: str = ""
    residue_class: str = Field(
        default="unknown",
        description="The Inspector's classification, carried, never re-derived",
    )
    #: The component role, and where it came from. Carried from the original
    #: structure when there is one — `tleap`'s savePdb writes every atom as
    #: ATOM, so re-deriving a role from the prepared file discards what the
    #: project already knew. See `structure/components.py`.
    component_role: str = "unknown_nonpolymer"
    classification_source: str = "unresolved"
    classification_inferred: bool = False
    bonded_to_polymer: bool = False
    tleap_index: int = Field(description="1-based position in the tleap unit")
    topology_residue_index: int | None = Field(
        default=None, description="0-based index in the prmtop"
    )
    scene_residue_id: str | None = Field(
        default=None, description="Canonical uid_key of the residue in the scene"
    )
    topology_atom_range: tuple[int, int] | None = Field(
        default=None, description="Inclusive 0-based atom indices in the topology"
    )

    @property
    def original_key(self) -> str:
        from titan.presentation.scene import uid_key

        return uid_key(self.original)

    @property
    def prepared_key(self) -> str:
        from titan.presentation.scene import uid_key

        return uid_key(self.prepared)

    @property
    def renumbered(self) -> bool:
        return self.original.resseq != self.prepared.resseq

    def describe(self) -> str:
        parts = [f"{self.residue_name} {self.original}"]
        if self.renumbered:
            parts.append(f"prepared {self.prepared}")
        parts.append(f"unit {self.tleap_index}")
        if self.topology_residue_index is not None:
            parts.append(f"topology residue {self.topology_residue_index}")
        return " · ".join(parts)


class AtomLineage(BaseModel, frozen=True):
    """One atom, anchored on its topology index.

    `topology_atom_index` is the position in a trajectory's coordinate array,
    which makes it the only identifier that survives playback. Everything else
    here is for humans.
    """

    topology_atom_index: int
    atom_name: str
    element: str = ""
    residue: EntityLineage
    scene_atom_index: int | None = None

    @property
    def label(self) -> str:
        return f"{self.atom_name} · {self.residue.residue_name} {self.residue.original}"

    @property
    def drawn(self) -> bool:
        return self.scene_atom_index is not None


class LineageIndex(BaseModel):
    """The single place identities are translated.

    Built once from a preparation mapping, optionally enriched with a topology
    and a scene. Every lookup is a dictionary read; nothing is derived at the
    call site.
    """

    residues: list[EntityLineage] = Field(default_factory=list)
    atoms: list[AtomLineage] = Field(default_factory=list)
    topology_path: Path | None = None
    topology_atom_count: int | None = None
    scene_label: str | None = None

    model_config = {"arbitrary_types_allowed": True}

    # ------------------------------------------------------------- indexes

    def _residue_maps(self):
        if not hasattr(self, "_by_tleap_cache"):
            object.__setattr__(self, "_by_tleap_cache", {r.tleap_index: r for r in self.residues})
            object.__setattr__(
                self, "_by_original_cache", {r.original_key: r for r in self.residues}
            )
            object.__setattr__(
                self, "_by_prepared_cache", {r.prepared_key: r for r in self.residues}
            )
            object.__setattr__(
                self,
                "_by_topology_atom_cache",
                {a.topology_atom_index: a for a in self.atoms},
            )
            object.__setattr__(
                self,
                "_by_scene_atom_cache",
                {a.scene_atom_index: a for a in self.atoms if a.scene_atom_index is not None},
            )
        return self._by_tleap_cache  # type: ignore[attr-defined]

    # ------------------------------------------------------------- lookups

    def by_tleap_index(self, index: int) -> EntityLineage | None:
        self._residue_maps()
        return self._by_tleap_cache.get(index)  # type: ignore[attr-defined]

    def by_original_key(self, key: str) -> EntityLineage | None:
        self._residue_maps()
        return self._by_original_cache.get(key)  # type: ignore[attr-defined]

    def by_prepared_key(self, key: str) -> EntityLineage | None:
        self._residue_maps()
        return self._by_prepared_cache.get(key)  # type: ignore[attr-defined]

    def by_scene_key(self, key: str, *, scene_label: str | None = None) -> EntityLineage | None:
        """Resolve a scene residue id against the view it came from.

        The prepared view carries prepared identities and the original view
        carries original ones. Picking the wrong map is the mistake that lost
        148 ligand atoms; it is made once, here, from the label the view states.
        """
        label = scene_label or self.scene_label
        if label == "prepared":
            return self.by_prepared_key(key)
        return self.by_original_key(key)

    def atom_by_topology_index(self, index: int) -> AtomLineage | None:
        self._residue_maps()
        return self._by_topology_atom_cache.get(index)  # type: ignore[attr-defined]

    def atom_by_scene_index(self, index: int) -> AtomLineage | None:
        self._residue_maps()
        return self._by_scene_atom_cache.get(index)  # type: ignore[attr-defined]

    def atoms_of(self, residue: EntityLineage) -> list[AtomLineage]:
        return [a for a in self.atoms if a.residue.tleap_index == residue.tleap_index]

    # --------------------------------------------------------- projections

    def scene_indices_for_topology(self, indices: list[int]) -> tuple[list[int], list[int]]:
        """Translate topology atom indices into scene indices.

        Returns `(found, missing)` — never a partial answer presented as whole.
        """
        self._residue_maps()
        found: list[int] = []
        missing: list[int] = []
        for index in indices:
            atom = self._by_topology_atom_cache.get(index)  # type: ignore[attr-defined]
            if atom is not None and atom.scene_atom_index is not None:
                found.append(atom.scene_atom_index)
            else:
                missing.append(index)
        return found, missing

    def topology_indices_for_scene(self, indices: list[int]) -> list[int]:
        self._residue_maps()
        return [
            atom.topology_atom_index
            for index in indices
            if (atom := self._by_scene_atom_cache.get(index)) is not None  # type: ignore[attr-defined]
        ]

    @property
    def renumbered_residues(self) -> list[EntityLineage]:
        return [r for r in self.residues if r.renumbered]

    def summary(self) -> dict[str, int]:
        return {
            "residues": len(self.residues),
            "atoms": len(self.atoms),
            "renumbered": len(self.renumbered_residues),
            "drawn_atoms": sum(1 for a in self.atoms if a.drawn),
        }


def build_lineage(
    mapping: PreparationMapping,
    *,
    topology: Path | None = None,
    scene: object | None = None,
) -> LineageIndex:
    """Assemble the lineage from what is available.

    The mapping alone gives residue-level lineage. A topology adds atom indices —
    the anchor everything dynamic uses. A scene adds the drawing positions.
    """
    index = LineageIndex(topology_path=Path(topology) if topology else None)

    for entry in mapping.entries:
        if entry.tleap_index <= 0:
            continue
        index.residues.append(
            EntityLineage(
                original=ResidueUID(
                    chain=entry.original_chain,
                    resseq=entry.original_resseq,
                    icode=entry.original_icode,
                    occurrence=entry.original_occurrence,
                ),
                prepared=ResidueUID(
                    chain=entry.prepared_chain,
                    resseq=entry.prepared_resseq,
                    icode=entry.prepared_icode,
                ),
                residue_name=entry.original_resname,
                prepared_name=entry.prepared_resname,
                residue_class=entry.residue_class,
                component_role=entry.component_role,
                classification_source=entry.classification_source,
                tleap_index=entry.tleap_index,
                topology_residue_index=entry.tleap_index - 1,
            )
        )

    if topology is not None:
        _attach_topology(index, Path(topology))
    if scene is not None:
        _attach_scene(index, scene)

    return index


def identity_mapping(snapshot) -> PreparationMapping:
    """A mapping for a structure that TITAN did not prepare.

    The case where a user brings a `prmtop` and the PDB tleap wrote beside it.
    The unit index is simply the residue order, so the mapping is the identity —
    but it is still built from the file rather than assumed.

    That matters more than it sounds. `savePdb` writes a **blank chain
    identifier**, so a caller who writes `chain="A"` by hand produces keys that
    match nothing, and every downstream join silently returns empty.
    """
    mapping = PreparationMapping(source=snapshot.path)
    for index, residue in enumerate(
        sorted(snapshot.residues, key=lambda r: r.order), start=1
    ):
        mapping.entries.append(
            ResidueMappingEntry(
                original_chain=residue.uid.chain,
                original_resseq=residue.uid.resseq,
                original_icode=residue.uid.icode,
                original_resname=residue.name,
                original_occurrence=residue.uid.occurrence,
                prepared_chain=residue.uid.chain,
                prepared_resseq=residue.uid.resseq,
                prepared_icode=residue.uid.icode,
                prepared_resname=residue.name,
                residue_class=residue.residue_class,
                component_role=_role_of(residue.residue_class),
                classification_source=(
                    "original_structure"
                    if _role_of(residue.residue_class) != "unknown_nonpolymer"
                    else "unresolved"
                ),
                tleap_index=index,
            )
        )
    return mapping


def _role_of(residue_class: str) -> str:
    from titan.structure.components import from_residue_class

    return from_residue_class(residue_class) or "unknown_nonpolymer"


def _attach_topology(index: LineageIndex, topology: Path) -> None:
    """Give every residue its atom range, and build the atom lineage."""
    try:
        import parmed
    except ImportError:
        return
    if not topology.is_file():
        return

    structure = parmed.load_file(str(topology))
    index.topology_atom_count = len(structure.atoms)
    by_tleap = {r.tleap_index: r for r in index.residues}

    updated: list[EntityLineage] = []
    atoms: list[AtomLineage] = []

    for residue in structure.residues:
        tleap_index = residue.idx + 1
        lineage = by_tleap.get(tleap_index)
        if lineage is None:
            continue
        first = residue.atoms[0].idx
        last = residue.atoms[-1].idx
        lineage = lineage.model_copy(
            update={
                "topology_residue_index": residue.idx,
                "topology_atom_range": (first, last),
                "prepared_name": residue.name,
            }
        )
        updated.append(lineage)
        for atom in residue.atoms:
            atoms.append(
                AtomLineage(
                    topology_atom_index=atom.idx,
                    atom_name=atom.name,
                    element=_element_of(atom),
                    residue=lineage,
                )
            )

    if updated:
        index.residues = updated
        index.atoms = atoms


def _element_of(atom) -> str:
    name = getattr(atom, "element_name", "") or ""
    if name:
        return name
    number = getattr(atom, "atomic_number", 0)
    return "H" if number == 1 else ""


def _attach_scene(index: LineageIndex, scene_view) -> None:
    """Record where each atom is drawn, if it is drawn at all."""
    label = getattr(scene_view, "label", None)
    index.scene_label = label

    positions: dict[tuple[str, str], int] = {}
    for position, atom in enumerate(getattr(scene_view, "atoms", [])):
        positions[(atom.residue_id, atom.name)] = position

    # Residues first, then rebuild the atoms against the *updated* residues.
    # An AtomLineage holds its residue by value, so updating only the residue
    # list leaves every atom pointing at a copy without `scene_residue_id` —
    # which makes an undrawn atom indistinguishable from an atom whose residue
    # is missing, and turns every reduced-detail scene into a hard failure.
    index.residues = [
        r.model_copy(
            update={
                "scene_residue_id": (
                    r.prepared_key if label == "prepared" else r.original_key
                )
            }
        )
        for r in index.residues
    ]
    by_tleap = {r.tleap_index: r for r in index.residues}

    updated_atoms: list[AtomLineage] = []
    for atom in index.atoms:
        residue = by_tleap.get(atom.residue.tleap_index)
        if residue is None:
            updated_atoms.append(atom)
            continue
        updated_atoms.append(
            atom.model_copy(
                update={
                    "residue": residue,
                    "scene_atom_index": positions.get(
                        (residue.scene_residue_id, atom.atom_name)
                    ),
                }
            )
        )
    index.atoms = updated_atoms
