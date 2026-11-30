"""Following one thing through a trajectory.

The naive version of this feature is three lines: take `reader.track(index)`,
point the camera at each position, done. It produces a camera that lurches a box
length whenever the atom crosses a periodic boundary, that drifts off with the
system's centre of mass, and that cannot tell an ion moving from an ion standing
still while the protein moves past it. All three are answered by *which
coordinates* the position is read from, so this module never reads a position
without stating its space.

The stages, in the order `spaces.PIPELINE` fixes:

    raw coordinates
      -> imaging / PBC          (imaging.apply_imaging)
      -> centring               (on the alignment selection's centroid)
      -> alignment              (superposition.superpose, full topology)
      -> target position        (read from the output space)
      -> camera                 (the frontend, and only the frontend)

Two rules hold the whole thing together.

**Identity is `topology_atom_index` and nothing else.** Not a chain, not a
residue name, not a PDB number, not a combination that "should be unique". This
module resolves targets through `LineageIndex` and never reconstructs an
identity from parts — four K+ that share `A/704` in the input are four distinct
topology indices, and every other identifier merges some of them.

**The fit uses the topology, the drawing uses the scene.** At trace detail the
scene holds a fraction of the atoms. Fitting on what happens to be drawn would
make the alignment change when the user changed the level of detail, so the
superposition is computed on the full topology selection and the frontend
applies the resulting matrix to whatever it has. That is also why the transform
is sent as nine numbers plus three rather than as a second copy of every
coordinate.

The camera smoothing is not here, and not anywhere in the backend. It is a
visual convenience with no scientific content, and everything this module
reports — positions, distances, matrices, frames, times — is the unsmoothed
truth.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.structure.lineage import LineageIndex
from titan.trajectory.imaging import (
    PBC_DEPENDENT,
    PeriodicityMode,
    UnitCell,
    apply_imaging,
    missing_box_diagnostic,
    molecule_partition,
)
from titan.trajectory.reader import TrajectoryReader
from titan.trajectory.representation import (
    CameraMode,
    CoordinateRepresentation,
    REPRESENTATION_LABELS,
    resolve_representation,
)
from titan.trajectory.spaces import (
    CoordinateSpace,
    SPACE_DESCRIPTIONS,
    STAGE_ORDER,
    output_space,
)
from titan.trajectory.superposition import (
    Superposition,
    identity_superposition,
    superpose,
)

#: Where the camera looks and what the coordinates mean are separate settings.
#: They were one enumeration, and combining them produced a panel that read
#: "Raw coordinates" over imaged coordinates. See `representation.py`.

#: Semantic alignment selections, and the minimum atoms each should resolve to
#: before it is worth trusting. Three atoms determine a rotation; a fit on four
#: is technically determined and practically noise.
_MINIMUM_FIT_ATOMS = 4


class FollowTarget(BaseModel, frozen=True):
    """What is being followed, anchored on topology indices.

    There is deliberately no constructor that takes a chain and a residue
    number. Targets come from `resolve_target*`, which go through the lineage.
    """

    topology_atom_indices: tuple[int, ...]
    label: str
    kind: Literal["atom", "residue"] = "atom"
    scene_atom_indices: tuple[int, ...] = ()
    omitted_from_scene: int = 0

    @property
    def atom_count(self) -> int:
        return len(self.topology_atom_indices)

    @property
    def drawn(self) -> bool:
        return bool(self.scene_atom_indices)

    def position(self, coordinates) -> np.ndarray:
        """The target's position: one atom, or the centroid of a residue."""
        indices = np.asarray(self.topology_atom_indices, dtype=np.int64)
        return np.asarray(coordinates, dtype="f8")[indices].mean(axis=0)


class AlignmentSelection(BaseModel):
    """The atoms a superposition is fitted on, resolved against the topology."""

    semantic: str
    tool_mask: str = ""
    reference_frame: int = 0
    topology_atom_indices: list[int] = Field(default_factory=list)
    scene_atom_count: int = Field(
        default=0, description="How many of them the scene happens to draw"
    )
    omitted_from_scene: int = 0
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def atom_count(self) -> int:
        return len(self.topology_atom_indices)

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def valid(self) -> bool:
        return bool(self.topology_atom_indices) and not self.blocking

    def describe(self) -> str:
        parts = [self.semantic, f"{self.atom_count:,} topology atoms"]
        if self.omitted_from_scene:
            parts.append(f"{self.omitted_from_scene:,} not drawn")
        parts.append(f"reference frame {self.reference_frame}")
        return " · ".join(parts)

    def check(self) -> list[Diagnostic]:
        """Whether this selection can carry a superposition.

        Defined here rather than in `resolve_alignment` because a selection can
        also be constructed directly — by a caller with its own atom list — and
        an invariant enforced only at one of two entry points is not enforced.
        """
        if not self.topology_atom_indices:
            return [
                Diagnostic(
                    code="FOLLOW.ALIGNMENT_EMPTY",
                    severity="error",
                    title=f"The alignment selection '{self.semantic}' matches no atoms",
                    detail=(
                        "An empty fit is the identity transform. The structure would "
                        "be drawn unaligned while the interface reported it as "
                        "aligned — the one failure mode that looks exactly like "
                        "success."
                    ),
                    source="trajectory.follow",
                    hint="Choose a selection this system contains, such as 'solute'.",
                )
            ]
        if self.atom_count < _MINIMUM_FIT_ATOMS:
            return [
                Diagnostic(
                    code="FOLLOW.ALIGNMENT_TOO_SMALL",
                    severity="error",
                    title=f"Only {self.atom_count} atoms to fit on",
                    detail=(
                        "Three non-collinear atoms determine a rotation exactly, "
                        "which means the fit has no redundancy: any noise in those "
                        "atoms becomes rotation of the whole structure."
                    ),
                    source="trajectory.follow",
                    hint="Align on the protein backbone rather than a single residue.",
                )
            ]
        return []


class TransformProvenance(BaseModel):
    """Where a transform came from, in enough detail to recompute it."""

    algorithm: str = "kabsch-svd"
    convention: str = (
        "row-major 3x3 acting on column vectors: x' = R @ x + t; "
        "for an (N,3) array that is coords @ R.T + t"
    )
    reference_frame: int = 0
    alignment_semantic: str = ""
    alignment_mask: str = ""
    alignment_atom_count: int = 0
    periodicity: PeriodicityMode = "none"
    pipeline: list[str] = Field(default_factory=lambda: list(STAGE_ORDER))
    topology: Path | None = None
    trajectory: Path | None = None
    trajectory_sha256: str | None = None
    reflection_corrected: bool = False


class FrameTransform(BaseModel):
    """Everything the frontend needs for one frame, and nothing it does not."""

    frame_index: int
    source_frame_index: int
    time: str | None = None

    input_space: CoordinateSpace = "raw"
    output_space: CoordinateSpace = "raw"

    rotation: list[list[float]] = Field(
        default_factory=lambda: np.eye(3).tolist(),
        description="Row-major, column-vector convention; see TransformProvenance",
    )
    translation: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])

    fitted_atom_count: int = 0
    rmsd: float = 0.0
    rmsd_before: float = 0.0

    target_position: list[float] = Field(
        default_factory=list, description="In the output space"
    )
    target_position_input: list[float] = Field(
        default_factory=list, description="In the input space, before the transform"
    )

    imaged_atoms: int = 0
    imaged_molecules: int = 0
    box: tuple[float, float, float, float, float, float] | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def is_identity_transform(self) -> bool:
        return bool(
            np.allclose(np.asarray(self.rotation), np.eye(3), atol=1e-9)
            and np.allclose(np.asarray(self.translation), 0.0, atol=1e-9)
        )


class FollowPlan(BaseModel):
    """A resolved follow: one target, one alignment, one transform per frame."""

    camera: CameraMode = "highlight"
    representation: CoordinateRepresentation = "raw"
    periodicity: PeriodicityMode = "none"
    target: FollowTarget
    alignment: AlignmentSelection | None = None
    reference_frame: int = 0

    input_space: CoordinateSpace = "raw"
    output_space: CoordinateSpace = "raw"

    frames: list[FrameTransform] = Field(default_factory=list)
    provenance: TransformProvenance = Field(default_factory=TransformProvenance)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Diagnostic]:
        found = [d for d in self.diagnostics if d.blocking]
        for frame in self.frames:
            found.extend(frame.blocking)
        return found

    @property
    def ok(self) -> bool:
        return not self.blocking

    @property
    def aligns(self) -> bool:
        return self.representation == "aligned_internal_motion"

    @property
    def follows(self) -> bool:
        return self.camera == "follow_target"

    def transform(self, frame_index: int) -> FrameTransform | None:
        for frame in self.frames:
            if frame.frame_index == frame_index:
                return frame
        return None

    def target_path(self) -> np.ndarray:
        """The followed position per frame, in the output space."""
        return np.asarray(
            [f.target_position for f in self.frames if f.target_position], dtype="f8"
        )

    def describe(self) -> str:
        parts = [
            f"{REPRESENTATION_LABELS[self.representation]} · {self.target.label}",
            f"{len(self.frames):,} frames",
            f"{self.input_space} -> {self.output_space}",
        ]
        if self.alignment is not None and self.aligns:
            parts.append(f"fit on {self.alignment.atom_count:,} atoms")
        return " · ".join(parts)


# ------------------------------------------------------------------ targets


def resolve_target_atom(lineage: LineageIndex, topology_atom_index: int) -> FollowTarget | None:
    """A single atom, addressed the only way an atom can be addressed."""
    atom = lineage.atom_by_topology_index(topology_atom_index)
    if atom is None:
        return None
    scene = (atom.scene_atom_index,) if atom.scene_atom_index is not None else ()
    return FollowTarget(
        topology_atom_indices=(atom.topology_atom_index,),
        label=atom.label,
        kind="atom",
        scene_atom_indices=scene,
        omitted_from_scene=0 if scene else 1,
    )


def resolve_target_residue(lineage: LineageIndex, tleap_index: int) -> FollowTarget | None:
    """A whole residue, followed by its centroid.

    Addressed by tleap unit index because that is what the lineage keys
    residues on. The four K+ have unit indices 2681, 2687, 2693 and 2699 — four
    values where every PDB-level identifier gives one.
    """
    residue = lineage.by_tleap_index(tleap_index)
    if residue is None:
        return None
    atoms = lineage.atoms_of(residue)
    if not atoms:
        return None
    drawn = tuple(a.scene_atom_index for a in atoms if a.scene_atom_index is not None)
    return FollowTarget(
        topology_atom_indices=tuple(a.topology_atom_index for a in atoms),
        label=f"{residue.residue_name} {residue.original}",
        kind="residue",
        scene_atom_indices=drawn,
        omitted_from_scene=len(atoms) - len(drawn),
    )


def resolve_target_from_scene(lineage: LineageIndex, scene_atom_index: int) -> FollowTarget | None:
    """What the interface actually calls: a click becomes a topology index."""
    atom = lineage.atom_by_scene_index(scene_atom_index)
    if atom is None:
        return None
    return resolve_target_atom(lineage, atom.topology_atom_index)


# --------------------------------------------------------------- alignment


def resolve_alignment(
    lineage: LineageIndex,
    topology: Path | None,
    *,
    semantic: str = "protein_backbone",
    reference_frame: int = 0,
    mapping=None,
) -> AlignmentSelection:
    """Compile a semantic alignment selection against the real topology.

    Semantic rather than a hand-written mask: `:1-2676@N,CA,C,O` is only correct
    for the numbering it was written against, and a rebuild that renumbers
    anything turns it into a fit on the wrong atoms — which still succeeds, and
    still produces a plausible picture.
    """
    from titan.protocol.selection import SelectionResolver
    from titan.protocol.spec import SelectionSpec

    selection = AlignmentSelection(semantic=semantic, reference_frame=reference_frame)

    if mapping is None:
        selection.diagnostics.append(
            Diagnostic(
                code="FOLLOW.NO_MAPPING",
                severity="error",
                title="No preparation mapping, so no selection can be resolved",
                detail=(
                    "A semantic selection is compiled through the lineage. Without "
                    "the mapping there is nothing to compile against."
                ),
                source="trajectory.follow",
            )
        )
        return selection

    resolver = SelectionResolver(mapping, topology=topology)
    resolved = resolver.resolve(SelectionSpec(semantic=semantic))
    selection.tool_mask = resolved.tool_mask
    selection.diagnostics.extend(d for d in resolved.diagnostics if d.blocking)

    if resolved.topology_atom_count is None:
        selection.diagnostics.append(
            Diagnostic(
                code="FOLLOW.ALIGNMENT_UNREADABLE",
                severity="error",
                title="The alignment selection could not be read from the topology",
                detail=(
                    f"Mask `{resolved.tool_mask}` was compiled but the topology at "
                    f"{topology} could not be interrogated. The fit would fall back "
                    "to some other set of atoms, silently."
                ),
                source="trajectory.follow",
                location=str(topology) if topology else None,
            )
        )
        return selection

    indices = resolved.topology_atom_indices
    selection.topology_atom_indices = list(indices)

    drawn, missing = lineage.scene_indices_for_topology(list(indices))
    selection.scene_atom_count = len(drawn)
    selection.omitted_from_scene = len(missing)

    selection.diagnostics.extend(selection.check())

    if selection.omitted_from_scene and not selection.blocking:
        # Not a problem. It is the normal case at reduced detail, and it is
        # exactly why the fit runs on the topology rather than on the scene.
        selection.diagnostics.append(
            Diagnostic(
                code="FOLLOW.ALIGNMENT_PARTIALLY_DRAWN",
                severity="info",
                title=(
                    f"{selection.omitted_from_scene:,} of {len(indices):,} alignment "
                    "atoms are not drawn at this level of detail"
                ),
                detail=(
                    "The superposition is computed on all of them, from the "
                    "topology. Changing the level of detail changes what is drawn "
                    "and not what is fitted, so the alignment does not shift."
                ),
                source="trajectory.follow",
            )
        )

    return selection


# -------------------------------------------------------------- the plan


def build_follow_plan(
    reader: TrajectoryReader,
    lineage: LineageIndex,
    target: FollowTarget,
    *,
    camera: CameraMode = "highlight",
    representation: CoordinateRepresentation = "raw",
    periodicity: PeriodicityMode | None = None,
    alignment: AlignmentSelection | None = None,
    reference_frame: int = 0,
    topology=None,
    frame_indices: list[int] | None = None,
) -> FollowPlan:
    """Resolve a follow into one transform per frame.

    `camera` and `representation` are independent. The camera cannot change the
    coordinate space, and the representation cannot change the target — which is
    why they are two arguments and not one.

    `topology` is a loaded ParmEd structure, used for the molecule partition
    that `autoimage_solute` needs; it is optional for the modes that do not.
    """
    resolved = resolve_representation(
        representation, camera=camera, periodicity=periodicity
    )
    plan = FollowPlan(
        camera=resolved.camera,
        representation=resolved.representation,
        periodicity=resolved.periodicity,
        target=target,
        alignment=alignment,
        reference_frame=reference_frame,
        diagnostics=list(resolved.diagnostics),
    )
    if resolved.blocking:
        return plan

    periodicity = resolved.periodicity

    indices = (
        list(range(reader.metadata.frame_count))
        if frame_indices is None
        else list(frame_indices)
    )
    if not indices:
        plan.diagnostics.append(
            Diagnostic(
                code="FOLLOW.NO_FRAMES",
                severity="error",
                title="There are no frames to follow through",
                detail="",
                source="trajectory.follow",
            )
        )
        return plan

    if not 0 <= reference_frame < reader.metadata.frame_count:
        plan.diagnostics.append(
            Diagnostic(
                code="FOLLOW.REFERENCE_OUT_OF_RANGE",
                severity="error",
                title=f"Reference frame {reference_frame} is not in the trajectory",
                detail=(
                    f"The trajectory has frames 0..{reader.metadata.frame_count - 1}. "
                    "Every alignment in the plan would be fitted against nothing."
                ),
                source="trajectory.follow",
            )
        )
        return plan

    if max(target.topology_atom_indices) >= reader.metadata.atom_count:
        plan.diagnostics.append(
            Diagnostic(
                code="FOLLOW.TARGET_OUTSIDE_TRAJECTORY",
                severity="critical",
                title="The target's topology index is past the end of the trajectory",
                detail=(
                    f"Target atom {max(target.topology_atom_indices)} in a trajectory "
                    f"of {reader.metadata.atom_count:,} atoms. The lineage and the "
                    "trajectory describe different systems."
                ),
                source="trajectory.follow",
                hint="Check the topology matches the trajectory (check_compatibility).",
            )
        )
        return plan

    wants_pbc = periodicity in PBC_DEPENDENT
    if wants_pbc and not reader.metadata.has_box:
        plan.diagnostics.append(missing_box_diagnostic(periodicity))
        return plan

    needs_alignment = resolved.aligns
    if needs_alignment:
        if alignment is None:
            plan.diagnostics.append(
                Diagnostic(
                    code="FOLLOW.ALIGNMENT_REQUIRED",
                    severity="error",
                    title="'follow_aligned' needs an alignment selection",
                    detail=(
                        "There is no defensible default: aligning on everything "
                        "includes the solvent, and aligning on nothing is the "
                        "identity."
                    ),
                    source="trajectory.follow",
                    hint="Resolve one with resolve_alignment(semantic='protein_backbone').",
                )
            )
            return plan
        # Re-checked here, not merely trusted: the selection may have been built
        # directly rather than resolved, and an unfittable one must produce a
        # diagnostic rather than an exception three lines further down.
        faults = alignment.blocking or alignment.check()
        if faults:
            plan.diagnostics.extend(faults)
            return plan
        if max(alignment.topology_atom_indices) >= reader.metadata.atom_count:
            plan.diagnostics.append(
                Diagnostic(
                    code="FOLLOW.ALIGNMENT_OUTSIDE_TRAJECTORY",
                    severity="critical",
                    title="The alignment selection is not inside this trajectory",
                    detail=(
                        f"It reaches atom {max(alignment.topology_atom_indices)} in a "
                        f"trajectory of {reader.metadata.atom_count:,} atoms."
                    ),
                    source="trajectory.follow",
                )
            )
            return plan

    molecules = None
    if periodicity == "autoimage_solute":
        if topology is None:
            plan.diagnostics.append(
                Diagnostic(
                    code="FOLLOW.NO_TOPOLOGY_FOR_IMAGING",
                    severity="error",
                    title="'autoimage_solute' needs the topology's bond graph",
                    detail=(
                        "Molecules are found from bonds, not from residue numbering: "
                        "a protein is one molecule of many residues, and imaging it "
                        "per residue scatters it across the box."
                    ),
                    source="trajectory.follow",
                )
            )
            return plan
        molecules = molecule_partition(topology)

    # The anchor for imaging is the alignment selection when there is one, and
    # the target otherwise. Both are already topology indices.
    anchor_atoms = (
        list(alignment.topology_atom_indices)
        if alignment is not None and alignment.topology_atom_indices
        else list(target.topology_atom_indices)
    )

    plan.provenance = TransformProvenance(
        reference_frame=reference_frame,
        alignment_semantic=alignment.semantic if alignment else "",
        alignment_mask=alignment.tool_mask if alignment else "",
        alignment_atom_count=alignment.atom_count if alignment else 0,
        periodicity=periodicity,
        topology=getattr(topology, "name", None) if topology is not None else None,
        trajectory=reader.path,
    )

    # ---- the reference, imaged the same way every other frame will be ----
    reference_coordinates = None
    if needs_alignment:
        reference_frame_data = reader.frame(reference_frame)
        reference_imaged = apply_imaging(
            reference_frame_data.coordinates,
            mode=periodicity,
            cell=UnitCell.from_box(reference_frame_data.box),
            molecules=molecules,
            anchor_atoms=anchor_atoms,
            target_atoms=list(target.topology_atom_indices),
        )
        if reference_imaged.blocking:
            plan.diagnostics.extend(reference_imaged.blocking)
            return plan
        reference_coordinates = np.asarray(reference_imaged.coordinates, dtype="f8")

    fit_indices = (
        np.asarray(alignment.topology_atom_indices, dtype=np.int64)
        if needs_alignment and alignment is not None
        else None
    )

    imaging_ran = False
    for position, source_index in enumerate(indices):
        frame = reader.frame(source_index)
        cell = UnitCell.from_box(frame.box)

        imaged = apply_imaging(
            frame.coordinates,
            mode=periodicity,
            cell=cell,
            molecules=molecules,
            anchor_atoms=anchor_atoms,
            target_atoms=list(target.topology_atom_indices),
        )

        record = FrameTransform(
            frame_index=position,
            source_frame_index=source_index,
            time=frame.time.format() if frame.time is not None else None,
            box=frame.box,
            imaged_atoms=imaged.moved_atoms,
            imaged_molecules=imaged.moved_molecules,
        )
        record.diagnostics.extend(imaged.diagnostics)
        if imaged.blocking:
            plan.frames.append(record)
            plan.diagnostics.extend(imaged.blocking)
            return plan

        imaging_ran = imaging_ran or imaged.applied
        coordinates = np.asarray(imaged.coordinates, dtype="f8")
        record.input_space = "imaged" if imaged.applied else "raw"

        fit: Superposition
        if needs_alignment and fit_indices is not None and reference_coordinates is not None:
            fit = superpose(coordinates[fit_indices], reference_coordinates[fit_indices])
            if fit.blocking:
                record.diagnostics.extend(fit.diagnostics)
                plan.frames.append(record)
                plan.diagnostics.extend(fit.blocking)
                return plan
            record.output_space = "aligned"
            plan.provenance.reflection_corrected = (
                plan.provenance.reflection_corrected or fit.reflection_corrected
            )
        else:
            fit = identity_superposition()
            record.output_space = record.input_space

        record.rotation = fit.rotation
        record.translation = fit.translation
        record.fitted_atom_count = fit.fitted_atom_count
        record.rmsd = fit.rmsd
        record.rmsd_before = fit.rmsd_before

        position_input = target.position(coordinates)
        record.target_position_input = [float(v) for v in position_input]
        record.target_position = [float(v) for v in fit.apply_one(position_input)]

        plan.frames.append(record)

    plan.input_space = output_space(imaged=imaging_ran, aligned=False)
    plan.output_space = output_space(imaged=imaging_ran, aligned=needs_alignment)

    plan.diagnostics.append(
        Diagnostic(
            code="FOLLOW.RESOLVED",
            severity="info",
            title=plan.describe(),
            detail=(
                f"{resolved.describe()}.\n"
                f"Input coordinates: {plan.input_space} — "
                f"{SPACE_DESCRIPTIONS[plan.input_space]}.\n"
                f"Output coordinates: {plan.output_space} — "
                f"{SPACE_DESCRIPTIONS[plan.output_space]}.\n"
                f"Periodicity: {periodicity}. Pipeline: {' -> '.join(STAGE_ORDER)}."
            ),
            source="trajectory.follow",
        )
    )
    return plan


def transform_payload(plan: FollowPlan) -> dict:
    """The follow plan as the viewer consumes it.

    Nine numbers and three per frame, not a second copy of the coordinates. The
    frontend multiplies whatever atoms it is drawing; the backend does not need
    to know how many those are.
    """
    return {
        "camera": plan.camera,
        "representation": plan.representation,
        "periodicity": plan.periodicity,
        "input_space": plan.input_space,
        "output_space": plan.output_space,
        "reference_frame": plan.reference_frame,
        "target": {
            "label": plan.target.label,
            "kind": plan.target.kind,
            "topology_atom_indices": list(plan.target.topology_atom_indices),
            "scene_atom_indices": list(plan.target.scene_atom_indices),
            "omitted_from_scene": plan.target.omitted_from_scene,
        },
        "alignment": (
            {
                "semantic": plan.alignment.semantic,
                "mask": plan.alignment.tool_mask,
                "topology_atom_count": plan.alignment.atom_count,
                "scene_atom_count": plan.alignment.scene_atom_count,
                "omitted_from_scene": plan.alignment.omitted_from_scene,
            }
            if plan.alignment is not None
            else None
        ),
        "provenance": plan.provenance.model_dump(mode="json"),
        "frames": [
            {
                "frame": f.frame_index,
                "source_frame": f.source_frame_index,
                "time": f.time,
                "rotation": f.rotation,
                "translation": f.translation,
                # Both spaces, and the key names say which is which. The
                # interface can switch mode without asking for a new plan, and
                # the camera must use the position from the same space the atoms
                # are drawn in. Sending only the output-space position put the
                # camera 10.6 px off centre in `follow_imaged` — which read as
                # bad interpolation rather than as a wrong coordinate.
                "target_position_input_space": f.target_position_input,
                "target_position_output_space": f.target_position,
                "input_space": f.input_space,
                "output_space": f.output_space,
                "rmsd": f.rmsd,
                "fitted_atoms": f.fitted_atom_count,
            }
            for f in plan.frames
        ],
    }


def sha256_of(path: Path, *, limit: int = 1 << 22) -> str:
    """Hash the first `limit` bytes — enough to identify a 3 GB trajectory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        digest.update(handle.read(limit))
    return digest.hexdigest()
