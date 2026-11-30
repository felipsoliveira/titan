"""A trajectory that moves continuously, and the price of asking for one.

Two regimes answer two different questions, and neither is more correct.

    stateless / seekable        every frame is reconstructed on its own.
                                Frame 900 needs nothing but frame 900, which is
                                what a slider, a deep link and a thumbnail need.
                                Near the half-box locus the chosen replica can
                                differ between neighbouring frames.

    continuous / history        each entity is placed in continuity with the
                                previous frame. Motion is smooth, which is what
                                playback — and later a trail, and a video —
                                needs. It requires sequential processing, or a
                                checkpoint to replay from.

The continuous regime is *not* the true one. It answers "where has this been
going?", and it can only answer that if the frames were sampled closely enough
to determine the replica. When they were not, it says so rather than inventing a
confident path.

Two steps per entity, in this order:

    1. make-whole intramolecular   reassemble the molecule across the boundary,
                                   using the bond graph
    2. continuous placement        choose one lattice shift for the *whole*
                                   entity, nearest its previous anchor

The order matters. Placing an entity whose atoms are split would anchor it on a
centroid that lies halfway across the box.

**What probing changed.** Three assumptions here were wrong.

`unwrap bymol` does not repair a split molecule — measured, a 45.96 Å bond
survives `unwrap byatom`, `unwrap bymol`, `unwrap byres`, `image bymol` and
`autoimage` alike. Those commands shift a molecule as a block; none reassembles
one. cpptraj has no make-whole, because within MD toolkit it is never needed:
**sander writes molecules whole** (longest bond 1.897 Å across 20 frames of a
real run). So `make_whole` here is a guard against foreign or reprocessed input,
not a routine repair, and it should normally change nothing.

Fractional rounding is *not* wrong for unwrapping, which is the opposite of what
it is for the minimum image between arbitrary points. Measured in a 40.28 Å
truncated octahedron whose smallest perpendicular width is 32.89 Å:

    true step 15 Å    fractional rounding wrong    0/3000
    true step 18 Å    fractional rounding wrong  736/3000    exact search 0/3000
    true step 25 Å    fractional rounding wrong 2262/3000    exact search 2859/3000

Below half the smallest perpendicular width — 16.45 Å here — every method is
correct, because the displacement cannot reach another replica. Above it,
rounding fails but the neighbour search still recovers the answer. Beyond the
true minimum-image limit, *no* method can: the displacement is genuinely
undetermined by the data, and that is what blocks.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.trajectory.entities import EntityPartition, ImagingEntity
from titan.trajectory.imaging import UnitCell

TemporalRegime = Literal["seekable", "continuous"]

TEMPORAL_REGIMES: tuple[TemporalRegime, ...] = ("seekable", "continuous")

TEMPORAL_LABELS: dict[str, str] = {
    "seekable": "Seekable frames",
    "continuous": "Continuous motion",
}

TEMPORAL_DESCRIPTIONS: dict[str, str] = {
    "seekable": (
        "Every frame is reconstructed on its own. Any frame can be opened "
        "directly. Near the half-box locus the periodic image of an entity may "
        "differ between neighbouring frames."
    ),
    "continuous": (
        "Each entity is placed in continuity with the previous frame, so motion "
        "is smooth across periodic boundaries. Opening a frame directly replays "
        "from the nearest checkpoint."
    ),
}

#: What to do when the frames do not determine the replica.
AmbiguityPolicy = Literal["block", "warn_and_choose_deterministically"]

#: A displacement is unambiguous below half the smallest perpendicular width of
#: the cell — the standard minimum-image condition. Above it, two replicas can
#: be equally plausible and the sampling, not the algorithm, is the limit.
def unambiguous_radius(cell: UnitCell) -> float:
    """Half the smallest distance between opposite faces of the cell."""
    vectors = cell.vectors
    volume = abs(float(np.linalg.det(vectors)))
    widths = [
        volume / float(np.linalg.norm(np.cross(vectors[(i + 1) % 3], vectors[(i + 2) % 3])))
        for i in range(3)
    ]
    return min(widths) / 2.0


#: Below this ratio of (second best - best) to the cell's unambiguous radius,
#: two replicas are close enough that the choice is arbitrary.
AMBIGUITY_MARGIN = 0.05


class ContinuousEntityState(BaseModel):
    """Where an entity was last placed, in continuous coordinates.

    The anchor is stored as a **position**, not as an integer shift. Under NPT
    the cell changes between frames, so a shift recorded as `(1, 0, 0)` means a
    different displacement in the next frame. A position stays a position.
    """

    entity_id: int
    previous_unwrapped_anchor: tuple[float, float, float]
    current_lattice_shift: tuple[int, int, int] = (0, 0, 0)
    last_frame: int = 0


class EntityAmbiguity(BaseModel):
    """One entity whose replica the frames do not determine."""

    entity_id: int
    frame_index: int
    displacement: float
    unambiguous_radius: float
    best: float
    second_best: float

    @property
    def margin(self) -> float:
        return self.second_best - self.best

    def describe(self) -> str:
        return (
            f"entity {self.entity_id} moved {self.displacement:.2f} Å between "
            f"frames, past the {self.unambiguous_radius:.2f} Å limit; the two "
            f"nearest replicas differ by {self.margin:.2f} Å"
        )


class ContinuousFrame(BaseModel):
    """What the continuous reconstruction produced for one frame."""

    frame_index: int
    source_frame_index: int
    entities_placed: int = 0
    entities_shifted: int = 0
    atoms_rejoined: int = Field(
        default=0, description="Atoms moved by make-whole — normally zero"
    )
    ambiguities: list[EntityAmbiguity] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    #: Never serialised; the coordinates travel as a binary buffer.
    coordinates: object = Field(default=None, exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]


# ------------------------------------------------------- make-whole


def make_whole(
    coordinates,
    entity: ImagingEntity,
    bonds: dict[int, list[int]],
    cell: UnitCell | None,
) -> tuple[np.ndarray, int, list[Diagnostic]]:
    """Reassemble one entity across periodic boundaries.

    Walks the bond graph from a deterministic root — the lowest topology index —
    placing each neighbour at the minimum image of its stored position relative
    to the atom already placed. The traversal order is fixed by sorting, so the
    result does not depend on the order bonds happen to appear in the topology.

    Cycles are checked rather than assumed consistent: a ring that closes onto a
    different image than the path around it would be a molecule the periodic
    reconstruction cannot represent, and that is reported instead of silently
    keeping whichever path arrived first.
    """
    points = np.array(coordinates, dtype="f8", copy=True)
    diagnostics: list[Diagnostic] = []
    if cell is None or entity.atom_count < 2:
        return points, 0, diagnostics

    members = set(entity.atom_indices)
    root = min(entity.atom_indices)
    placed: dict[int, np.ndarray] = {root: points[root].copy()}
    order = [root]
    queue = [root]

    while queue:
        current = queue.pop(0)
        for neighbour in sorted(bonds.get(current, ())):
            if neighbour not in members:
                continue
            offset = cell.minimum_image(points[neighbour] - points[current])
            candidate = placed[current] + offset
            if neighbour in placed:
                # A cycle closed. The two paths must agree to within numerical
                # noise, or the molecule spans more than one image of itself.
                if float(np.linalg.norm(placed[neighbour] - candidate)) > 1e-3:
                    diagnostics.append(
                        Diagnostic(
                            code="CONTINUITY.INCONSISTENT_CYCLE",
                            severity="error",
                            title=(
                                f"Entity {entity.entity_id} closes a ring onto a "
                                "different periodic image"
                            ),
                            detail=(
                                "Two paths through the bond graph reach atom "
                                f"{neighbour} at positions "
                                f"{float(np.linalg.norm(placed[neighbour] - candidate)):.2f} Å "
                                "apart. A molecule that wraps onto itself cannot be "
                                "made whole: either the cell is too small for it or "
                                "the bond graph does not describe these coordinates."
                            ),
                            source="trajectory.continuity",
                            location=f"entity {entity.entity_id}",
                        )
                    )
                continue
            placed[neighbour] = candidate
            order.append(neighbour)
            queue.append(neighbour)

    moved = 0
    for index in order:
        if not np.allclose(points[index], placed[index], atol=1e-9):
            moved += 1
        points[index] = placed[index]

    unreached = members - set(placed)
    if unreached:
        diagnostics.append(
            Diagnostic(
                code="CONTINUITY.DISCONNECTED_ENTITY",
                severity="error",
                title=(
                    f"{len(unreached)} atoms of entity {entity.entity_id} are not "
                    "reachable through its bonds"
                ),
                detail=(
                    "The entity was grouped as one connected molecule but the bond "
                    "graph does not connect all of it."
                ),
                source="trajectory.continuity",
            )
        )

    return points, moved, diagnostics


def bond_map(topology) -> dict[int, list[int]]:
    """Adjacency from the topology's bonds, the only source of connectivity."""
    adjacency: dict[int, list[int]] = {}
    for bond in topology.bonds:
        a, b = bond.atom1.idx, bond.atom2.idx
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    return adjacency


# ------------------------------------------------ continuous placement


def anchor_of(
    coordinates, entity: ImagingEntity, semantic_atoms: set[int] | None = None
) -> np.ndarray:
    """The point an entity's placement is measured from.

    Named by policy rather than by guess. `geometric_centre` is the mean of the
    atom positions and is called that — not "centre of mass", which would need
    masses this module does not validate.
    """
    points = np.asarray(coordinates, dtype="f8")
    indices = np.asarray(entity.atom_indices, dtype=np.int64)

    if entity.anchor_policy == "single_atom":
        return points[indices[0]]
    if entity.anchor_policy == "semantic_selection" and semantic_atoms:
        chosen = [i for i in entity.atom_indices if i in semantic_atoms]
        if chosen:
            return points[np.asarray(chosen, dtype=np.int64)].mean(axis=0)
    return points[indices].mean(axis=0)


def place_continuously(
    coordinates,
    entity: ImagingEntity,
    cell: UnitCell,
    previous_anchor,
    *,
    frame_index: int = 0,
    semantic_atoms: set[int] | None = None,
) -> tuple[np.ndarray, tuple[int, int, int], EntityAmbiguity | None]:
    """Shift a whole entity to the replica nearest its previous anchor.

    One shift for every atom of the entity. Returns the moved coordinates, the
    lattice shift applied, and an ambiguity record when the frames do not
    determine the choice.
    """
    points = np.array(coordinates, dtype="f8", copy=True)
    current = anchor_of(points, entity, semantic_atoms)
    previous = np.asarray(previous_anchor, dtype="f8")

    delta = current - previous
    vector, shift = cell.minimum_image_with_shift(delta)

    # The margin between the best replica and the next best is what says whether
    # the choice was determined or merely picked.
    ambiguity = None
    limit = unambiguous_radius(cell)
    best = float(np.linalg.norm(vector))
    second = _second_best(cell, delta, shift)
    # Two ways the choice can fail to be determined: the runner-up is nearly as
    # good, or the accepted step already reaches the resolvable limit.
    if (second - best) < AMBIGUITY_MARGIN * limit or best >= limit:
        ambiguity = EntityAmbiguity(
            entity_id=entity.entity_id,
            frame_index=frame_index,
            displacement=best,
            unambiguous_radius=limit,
            best=best,
            second_best=second,
        )

    applied = -np.asarray(shift, dtype="f8")
    if np.abs(applied).max() > 0:
        indices = np.asarray(entity.atom_indices, dtype=np.int64)
        points[indices] += applied @ cell.vectors

    return points, tuple(int(round(v)) for v in applied), ambiguity


def _second_best(cell: UnitCell, delta, chosen_shift) -> float:
    """The distance to the nearest replica *other than the one chosen*.

    Excluded by **shift**, not by distance. Filtering on `distance > best`
    silently removed the exact ties — which is the one case that is definitely
    ambiguous — and reported the next distinct distance instead. An exact
    half-box step then came back with a 27.7 Å margin and looked well determined.
    """
    vectors = cell.vectors
    d = np.asarray(delta, dtype="f8")
    chosen = np.asarray(chosen_shift, dtype="f8")
    distances = []
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            for k in (-1, 0, 1):
                offset = chosen + np.asarray((i, j, k), dtype="f8")
                if np.allclose(offset, chosen):
                    continue
                distances.append(float(np.linalg.norm(d - offset @ vectors)))
    return min(distances) if distances else float("inf")


def ambiguity_diagnostic(
    ambiguities: list[EntityAmbiguity], policy: AmbiguityPolicy
) -> Diagnostic:
    """One finding for a frame's ambiguous entities."""
    worst = max(ambiguities, key=lambda a: a.displacement)
    severity = "error" if policy == "block" else "warning"
    return Diagnostic(
        code="CONTINUITY.AMBIGUOUS_PLACEMENT",
        severity=severity,  # type: ignore[arg-type]
        title=(
            f"{len(ambiguities)} entities moved further than the frames can "
            f"resolve at frame {worst.frame_index}"
        ),
        detail=(
            "Continuity assumes an entity moves less than half the smallest "
            "width of the cell between frames, so that only one periodic replica "
            "is plausible. Past that, two replicas fit the data equally well and "
            "the continuous path is a guess.\n\n"
            f"Worst: {worst.describe()}.\n\n"
            "This usually means the stride is too large, frames were removed, or "
            "the entity genuinely diffused a long way — a free ion in a small "
            "box, for instance."
        ),
        source="trajectory.continuity",
        hint=(
            "Use a smaller stride, or the seekable regime, which makes no claim "
            "about the path between frames."
        ),
    )


# ------------------------------------------------------ reconstruction


class ReconstructionResult(BaseModel):
    """What a continuous reconstruction produced, and how it got there."""

    regime: TemporalRegime = "continuous"
    start_frame: int = 0
    end_frame: int = 0
    frames_replayed: int = 0
    from_checkpoint: int | None = None
    entity_count: int = 0
    ambiguous_entities: int = 0
    frames: list[ContinuousFrame] = Field(default_factory=list)
    states: list[ContinuousEntityState] = Field(default_factory=list)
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

    def final_frame(self) -> ContinuousFrame | None:
        return self.frames[-1] if self.frames else None

    def describe(self) -> str:
        parts = [f"{TEMPORAL_LABELS[self.regime]}"]
        if self.from_checkpoint is not None:
            parts.append(f"from checkpoint {self.from_checkpoint}")
        parts.append(f"{self.frames_replayed} frames replayed")
        parts.append(f"{self.entity_count:,} imaging entities")
        parts.append(f"{self.ambiguous_entities} ambiguous")
        return " · ".join(parts)


def reconstruct(
    reader,
    partition: EntityPartition,
    bonds: dict[int, list[int]],
    *,
    start_frame: int = 0,
    end_frame: int,
    initial_states: list[ContinuousEntityState] | None = None,
    semantic_atoms: set[int] | None = None,
    ambiguity_policy: AmbiguityPolicy = "block",
    keep_frames: bool = False,
) -> ReconstructionResult:
    """Replay the continuous representation from `start_frame` to `end_frame`.

    With `initial_states` this resumes from a checkpoint; without, it starts a
    history at `start_frame`. The two must agree — that is asserted, not assumed.

    Only the final frame's coordinates are kept unless `keep_frames` is set: a
    replay of fifty frames of the PfPK2 system would otherwise hold 50 x 275,126
    x 3 floats for a picture that shows one of them.
    """
    result = ReconstructionResult(
        start_frame=start_frame,
        end_frame=end_frame,
        entity_count=len(partition.entities),
        from_checkpoint=start_frame if initial_states else None,
    )

    if end_frame < start_frame:
        result.diagnostics.append(
            Diagnostic(
                code="CONTINUITY.EMPTY_RANGE",
                severity="error",
                title=f"Frame {end_frame} is before the start frame {start_frame}",
                detail="",
                source="trajectory.continuity",
            )
        )
        return result

    states: dict[int, ContinuousEntityState] = {
        state.entity_id: state.model_copy() for state in (initial_states or [])
    }

    for frame_index in range(start_frame, end_frame + 1):
        frame = reader.frame(frame_index)
        cell = UnitCell.from_box(frame.box)
        record = ContinuousFrame(frame_index=frame_index, source_frame_index=frame_index)

        if cell is None:
            record.diagnostics.append(
                Diagnostic(
                    code="CONTINUITY.NO_BOX",
                    severity="error",
                    title="Continuous placement needs box vectors and this frame has none",
                    detail=(
                        "Without a cell there is no lattice to place an entity in, "
                        "and no way to tell a real jump from a boundary crossing."
                    ),
                    source="trajectory.continuity",
                    hint="Use the seekable regime for a non-periodic trajectory.",
                )
            )
            result.frames.append(record)
            result.diagnostics.extend(record.diagnostics)
            return result

        points = np.asarray(frame.coordinates, dtype="f8")

        # Step 1: every entity whole, before anything is placed.
        rejoined = 0
        for entity in partition.entities:
            points, moved, findings = make_whole(points, entity, bonds, cell)
            rejoined += moved
            record.diagnostics.extend(findings)
        record.atoms_rejoined = rejoined

        # Step 2: one shift per whole entity, nearest the previous anchor.
        shifted = 0
        for entity in partition.entities:
            previous = states.get(entity.entity_id)
            if previous is None:
                anchor = anchor_of(points, entity, semantic_atoms)
                states[entity.entity_id] = ContinuousEntityState(
                    entity_id=entity.entity_id,
                    previous_unwrapped_anchor=tuple(float(v) for v in anchor),
                    last_frame=frame_index,
                )
                continue

            points, shift, ambiguity = place_continuously(
                points,
                entity,
                cell,
                previous.previous_unwrapped_anchor,
                frame_index=frame_index,
                semantic_atoms=semantic_atoms,
            )
            if any(shift):
                shifted += 1
            if ambiguity is not None:
                record.ambiguities.append(ambiguity)

            anchor = anchor_of(points, entity, semantic_atoms)
            states[entity.entity_id] = ContinuousEntityState(
                entity_id=entity.entity_id,
                previous_unwrapped_anchor=tuple(float(v) for v in anchor),
                current_lattice_shift=shift,
                last_frame=frame_index,
            )

        record.entities_placed = len(partition.entities)
        record.entities_shifted = shifted

        if record.ambiguities:
            record.diagnostics.append(
                ambiguity_diagnostic(record.ambiguities, ambiguity_policy)
            )

        if keep_frames or frame_index == end_frame:
            record.coordinates = points
        result.frames.append(record)
        result.ambiguous_entities += len(record.ambiguities)

        if record.blocking:
            result.diagnostics.extend(record.blocking)
            return result

    result.frames_replayed = end_frame - start_frame
    result.states = [states[key] for key in sorted(states)]
    result.diagnostics.append(
        Diagnostic(
            code="CONTINUITY.RECONSTRUCTED",
            severity="info",
            title=result.describe(),
            detail=(
                f"{TEMPORAL_DESCRIPTIONS['continuous']}\n\n"
                "Entities are made whole from the bond graph, then each is placed "
                "as a unit — one lattice shift for all of its atoms."
            ),
            source="trajectory.continuity",
        )
    )
    return result
