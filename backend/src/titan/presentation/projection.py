"""Projecting a topology selection onto the atoms actually in the scene.

A restraint mask is not a set of residues. `:1-2668,2673,2676,2679-2680&!@H=`
selects the *heavy atoms* of those residues, and a viewer that lit the whole
residue would show hydrogens being held that are not — a picture that is
confidently wrong about the thing the user opened it to check.

So the projection is computed at atom granularity, by joining on
`(tleap unit index, atom name)`: the atom order inside a residue is not
preserved between the prepared PDB and the topology — tleap builds hydrogens
from its templates and places them where the template says — so position cannot
be used, and the name can.

Level of detail complicates the arithmetic honestly. At `trace` detail the scene
holds 2,852 of 22,092 atoms, so a selection of 22,052 topology atoms cannot have
22,052 counterparts. That is expected and is reported as such. What is *not*
expected, and blocks, is a selected atom whose residue is fully present in the
scene and which still has no counterpart: that means the two are describing
different systems.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.presentation.scene import StructureView
from titan.protocol.selection import ResolvedSelection
from titan.structure.composition import SelectionComposition
from titan.structure.lineage import build_lineage
from titan.structure.plan import PreparationMapping


class SelectionProjection(BaseModel):
    """A selection, expressed as the exact atoms the viewer should light."""

    semantic: str
    label: str = ""
    tool_mask: str = ""

    topology_atom_count: int = Field(
        default=0, description="Atoms ParmedMask selects in the prmtop — the truth"
    )
    residue_ids: list[str] = Field(
        default_factory=list, description="For navigation and summary, not for drawing"
    )
    atom_index_ranges: list[tuple[int, int]] = Field(
        default_factory=list,
        description="Inclusive ranges into scene.atoms; what actually lights up",
    )
    scene_atom_count: int = 0
    omitted_by_detail: int = Field(
        default=0, description="Selected atoms the scene does not carry at this detail"
    )
    #: What the selection is made of, and what it excludes that touches it.
    #: `None` means the analysis did not run — no topology, or no coordinates —
    #: which reads very differently from "nothing is excluded".
    composition: SelectionComposition | None = None
    granularity: Literal["atom", "residue"] = "atom"
    exact: bool = Field(
        default=False,
        description="Every selected topology atom has a counterpart in the scene",
    )
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    def atom_indices(self) -> list[int]:
        indices: list[int] = []
        for start, end in self.atom_index_ranges:
            indices.extend(range(start, end + 1))
        return indices

    def describe(self) -> str:
        text = f"{self.label or self.semantic}: {self.topology_atom_count:,} atoms"
        if not self.exact:
            text += f" ({self.scene_atom_count:,} shown at this detail)"
        return text


def compress_indices(indices: list[int]) -> list[tuple[int, int]]:
    """[0,1,2,5,7,8] -> [(0,2),(5,5),(7,8)].

    Selections run to tens of thousands of atoms. Ranges keep the payload
    proportional to the number of runs rather than the number of atoms, and a
    contiguous selection — the common case — costs one pair.
    """
    if not indices:
        return []
    ordered = sorted(set(indices))
    ranges: list[tuple[int, int]] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append((start, previous))
        start = previous = value
    ranges.append((start, previous))
    return ranges


def project_selection(
    resolved: ResolvedSelection,
    view: StructureView,
    mapping: PreparationMapping,
    topology: Path | None,
) -> SelectionProjection:
    """Map a resolved topology selection onto scene atom indices."""
    projection = SelectionProjection(
        semantic=resolved.semantic,
        label=resolved.label,
        tool_mask=resolved.tool_mask,
        topology_atom_count=resolved.topology_atom_count or 0,
        composition=resolved.composition,
    )

    if not resolved.tool_mask:
        projection.diagnostics.append(
            Diagnostic(
                code="PROJECTION.NO_MASK",
                severity="error",
                title=f"Selection '{resolved.label or resolved.semantic}' has no mask",
                detail="There is nothing to project onto the scene.",
                source="presentation.projection",
            )
        )
        return projection

    # The resolver already ran the mask against the topology and kept the
    # indices. Re-running it here loaded the 55 MB prmtop a second time to
    # recompute an answer that was already in hand.
    selected = (
        list(resolved.topology_atom_indices)
        if resolved.topology_atom_indices
        else _selected_atoms(topology, resolved.tool_mask, projection)
    )
    if selected is None:
        # Without a topology the projection falls back to whole residues, and
        # says so rather than pretending to atom accuracy.
        return _residue_level_fallback(resolved, view, projection)

    # Every translation goes through the canonical lineage. Rebuilding the join
    # here is what lost 148 ligand atoms the first time: the prepared view keys
    # on prepared identities, and only the lineage knows which map to use.
    lineage = build_lineage(mapping, topology=topology, scene=view)
    residue_view = {residue.id: residue for residue in view.residues}

    hit_indices: list[int] = []
    residue_ids: set[str] = set()
    omitted = 0
    inconsistent: list[str] = []

    for topology_index in selected:
        atom = lineage.atom_by_topology_index(topology_index)
        if atom is None:
            inconsistent.append(f"topology atom {topology_index} is absent from the mapping")
            continue

        residue_id = atom.residue.scene_residue_id
        if residue_id is not None:
            residue_ids.add(residue_id)

        if atom.scene_atom_index is not None:
            hit_indices.append(atom.scene_atom_index)
            continue

        residue = residue_view.get(residue_id) if residue_id else None
        if residue is None:
            inconsistent.append(f"{atom.label} has no residue in the scene")
        elif residue.truncated:
            omitted += 1  # legitimately not carried at this level of detail
        else:
            inconsistent.append(f"{residue_id}.{atom.atom_name}")

    projection.atom_index_ranges = compress_indices(hit_indices)
    projection.scene_atom_count = len(hit_indices)
    projection.omitted_by_detail = omitted
    projection.residue_ids = sorted(residue_ids)
    projection.exact = omitted == 0 and not inconsistent

    if inconsistent:
        projection.diagnostics.append(
            Diagnostic(
                code="PROJECTION.SCENE_TOPOLOGY_MISMATCH",
                severity="critical",
                title=(
                    f"{len(inconsistent)} selected atoms have no counterpart in the "
                    "scene, and the level of detail does not explain it"
                ),
                detail=(
                    "The topology and the structure being displayed describe different "
                    "systems. Highlighting a selection that is nearly right is worse "
                    "than not highlighting it.\n\n" + "\n".join(inconsistent[:12])
                ),
                source="presentation.projection",
                hint="Rebuild the scene from the structure this topology was built from.",
            )
        )
    elif omitted:
        projection.diagnostics.append(
            Diagnostic(
                code="PROJECTION.PARTIAL_AT_THIS_DETAIL",
                severity="info",
                title=(
                    f"{projection.scene_atom_count:,} of "
                    f"{projection.topology_atom_count:,} selected atoms are drawn"
                ),
                detail=(
                    f"The scene is at '{view.detail}' detail, which omits "
                    f"{omitted:,} of the selected atoms. The count shown is the "
                    "topology's, which is what MD toolkit will restrain."
                ),
                source="presentation.projection",
                hint="Export the scene at full detail to see every selected atom.",
            )
        )

    _check_counts(projection, len(selected))
    return projection


def _selected_atoms(
    topology: Path | None, mask: str, projection: SelectionProjection
) -> list[int] | None:
    """Topology atom indices the mask selects — the anchor everything shares."""
    if topology is None or not Path(topology).is_file():
        return None
    try:
        import parmed
        from parmed.amber import AmberMask as ParmedMask
    except ImportError:
        return None

    try:
        structure = parmed.load_file(str(topology))
        flags = ParmedMask(structure, mask).Selection()
    except Exception as exc:
        projection.diagnostics.append(
            Diagnostic(
                code="PROJECTION.MASK_REJECTED",
                severity="error",
                title=f"The topology rejected mask {mask}",
                detail=f"{type(exc).__name__}: {exc}",
                source="presentation.projection",
                location=str(topology),
            )
        )
        return []

    return [index for index, chosen in enumerate(flags) if chosen]


def _residue_level_fallback(
    resolved: ResolvedSelection, view: StructureView, projection: SelectionProjection
) -> SelectionProjection:
    """Whole-residue projection, used only when no topology is available."""
    index_by_residue: dict[str, list[int]] = {}
    for position, atom in enumerate(view.atoms):
        index_by_residue.setdefault(atom.residue_id, []).append(position)

    residue_ids = [r.id for r in view.residues]
    wanted = set(resolved.residue_uids) & set(residue_ids)
    indices = [i for rid in wanted for i in index_by_residue.get(rid, [])]

    projection.granularity = "residue"
    projection.residue_ids = sorted(wanted)
    projection.atom_index_ranges = compress_indices(indices)
    projection.scene_atom_count = len(indices)
    projection.exact = False
    projection.diagnostics.append(
        Diagnostic(
            code="PROJECTION.RESIDUE_GRANULARITY",
            severity="warning",
            title="Selection shown at residue granularity",
            detail=(
                "Without a topology the atom-level part of the mask cannot be applied, "
                "so whole residues are highlighted. A mask containing an atom filter "
                f"such as `&!@H=` selects fewer atoms than are lit here."
            ),
            source="presentation.projection",
            hint="Provide the topology to project the selection exactly.",
        )
    )
    return projection


def _check_counts(projection: SelectionProjection, selected_count: int) -> None:
    """The counts must reconcile: drawn + omitted = selected."""
    if projection.topology_atom_count == 0 and selected_count:
        projection.topology_atom_count = selected_count

    accounted = projection.scene_atom_count + projection.omitted_by_detail
    if projection.blocking:
        return
    if accounted != projection.topology_atom_count:
        projection.diagnostics.append(
            Diagnostic(
                code="PROJECTION.COUNT_MISMATCH",
                severity="critical",
                title=(
                    f"Projection does not reconcile: {projection.scene_atom_count:,} "
                    f"drawn + {projection.omitted_by_detail:,} omitted != "
                    f"{projection.topology_atom_count:,} selected"
                ),
                detail=(
                    "Every selected atom must be either drawn or accounted for as "
                    "omitted. A gap means the projection lost atoms silently."
                ),
                source="presentation.projection",
            )
        )
