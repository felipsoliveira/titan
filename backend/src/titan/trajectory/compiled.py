"""The continuous reconstruction, as array operations instead of a loop.

The reference implementation in `continuity.py` walks 77,370 entities twice per
frame in Python. Measured on the real 275,126-atom system: 63.5 s for
make-whole, 43.9 s for placement, 107 s per frame, 3.3 GB peak. A 25-frame
export took 45 minutes.

The arithmetic was never the problem — the loop was. So the partition is
compiled once into flat arrays and every frame becomes a handful of whole-array
operations:

    entity_offsets        (E+1,)  CSR-style boundaries into the flat index
    entity_atom_indices   (N,)    every atom, grouped by entity
    entity_sizes          (E,)
    entity_anchor_atom    (E,)    for single-atom anchors
    entity_uses_centre    (E,)    bool
    bond_a, bond_b        (B,)    the bond list, once

Nothing per-frame allocates a Python list, builds an `ImagingEntity`, or looks
up an identity. The partition and the anchor policy are computed before the
first frame and never again.

**make-whole has a measured fast path.** sander writes molecules whole — the
longest bond over 20 real frames was 1.897 Å — so on MD toolkit output nothing needs
reassembly. Instead of walking every bond graph, one vectorised pass over the
bond list finds bonds longer than a threshold; only the entities carrying one
are reconstructed. On a well-formed frame that is zero entities and the pass
costs one array subtraction.

The fast path does **not** skip foreign input. A split molecule has a bond
spanning most of a box, which is exactly what the pass detects.

This is a second implementation of something that already works, so it is
checked against the first rather than trusted: `tests/test_compiled.py` runs both
over orthorhombic and triclinic cells, ions, waters, ligands, polymers, torn
molecules, changing cells and ambiguous steps, and requires them to agree.
"""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.trajectory.continuity import (
    AMBIGUITY_MARGIN,
    AmbiguityPolicy,
    ContinuousEntityState,
    EntityAmbiguity,
    ambiguity_diagnostic,
    unambiguous_radius,
)
from titan.trajectory.entities import EntityPartition
from titan.trajectory.imaging import _NEIGHBOURS, TIE_TOLERANCE, UnitCell

#: A bond longer than this is not a bond: it is a molecule split across the
#: boundary. Real bonds top out near 2 Å; the shortest cell dimension in any
#: solvated system is tens of angstrom, so the gap is wide and the threshold is
#: not delicate.
BROKEN_BOND_ANGSTROM = 5.0


class CompiledPartition(BaseModel):
    """The partition, flattened once into arrays the per-frame path reads."""

    entity_count: int = 0
    atom_count: int = 0

    #: Excluded from serialisation: these are arrays, and the wire carries the
    #: manifest rather than the working set.
    offsets: object = Field(default=None, exclude=True)
    atom_indices: object = Field(default=None, exclude=True)
    sizes: object = Field(default=None, exclude=True)
    anchor_atom: object = Field(default=None, exclude=True)
    uses_centre: object = Field(default=None, exclude=True)
    semantic_offsets: object = Field(default=None, exclude=True)
    semantic_indices: object = Field(default=None, exclude=True)
    semantic_sizes: object = Field(default=None, exclude=True)
    entity_of_atom: object = Field(default=None, exclude=True)
    bond_a: object = Field(default=None, exclude=True)
    bond_b: object = Field(default=None, exclude=True)

    model_config = {"arbitrary_types_allowed": True}


def compile_partition(
    partition: EntityPartition,
    topology,
    *,
    semantic_atoms: set[int] | None = None,
) -> CompiledPartition:
    """Flatten a partition into arrays. Done once, before the first frame."""
    entities = partition.entities
    sizes = np.fromiter((e.atom_count for e in entities), dtype=np.int64,
                        count=len(entities))
    offsets = np.zeros(len(entities) + 1, dtype=np.int64)
    np.cumsum(sizes, out=offsets[1:])

    flat = np.empty(int(offsets[-1]), dtype=np.int64)
    anchor_atom = np.empty(len(entities), dtype=np.int64)
    uses_centre = np.ones(len(entities), dtype=bool)

    # The semantic anchor is a subset of an entity's atoms, so it needs its own
    # ragged structure rather than a mask evaluated per frame.
    semantic_flat: list[int] = []
    semantic_offsets = np.zeros(len(entities) + 1, dtype=np.int64)

    for index, entity in enumerate(entities):
        start = offsets[index]
        flat[start : start + entity.atom_count] = entity.atom_indices
        anchor_atom[index] = entity.atom_indices[0]
        uses_centre[index] = entity.anchor_policy != "single_atom"

        chosen: list[int] = []
        if entity.anchor_policy == "semantic_selection" and semantic_atoms:
            chosen = [a for a in entity.atom_indices if a in semantic_atoms]
        semantic_flat.extend(chosen)
        semantic_offsets[index + 1] = len(semantic_flat)

    semantic_sizes = np.diff(semantic_offsets)

    entity_of_atom = np.full(len(topology.atoms), -1, dtype=np.int64)
    entity_of_atom[flat] = np.repeat(np.arange(len(entities), dtype=np.int64), sizes)

    bonds = np.fromiter(
        (i for bond in topology.bonds for i in (bond.atom1.idx, bond.atom2.idx)),
        dtype=np.int64,
    ).reshape(-1, 2)

    return CompiledPartition(
        entity_count=len(entities),
        atom_count=len(topology.atoms),
        offsets=offsets,
        atom_indices=flat,
        sizes=sizes,
        anchor_atom=anchor_atom,
        uses_centre=uses_centre,
        semantic_offsets=semantic_offsets,
        semantic_indices=np.asarray(semantic_flat, dtype=np.int64),
        semantic_sizes=semantic_sizes,
        entity_of_atom=entity_of_atom,
        bond_a=bonds[:, 0].copy(),
        bond_b=bonds[:, 1].copy(),
    )


def anchors_of(points, compiled: CompiledPartition) -> np.ndarray:
    """Every entity's anchor, in one pass.

    `np.add.reduceat` sums each entity's slice of the flat index without
    materialising a list per entity — which is the whole cost being removed.
    """
    flat = points[compiled.atom_indices]
    sums = np.add.reduceat(flat, compiled.offsets[:-1], axis=0)
    centres = sums / compiled.sizes[:, None]

    # Semantic anchors override the centre where one was resolved.
    if compiled.semantic_indices.size:
        has = compiled.semantic_sizes > 0
        if has.any():
            starts = compiled.semantic_offsets[:-1][has]
            semantic_sums = np.add.reduceat(
                points[compiled.semantic_indices], starts, axis=0
            )
            centres[has] = semantic_sums / compiled.semantic_sizes[has][:, None]

    single = ~compiled.uses_centre
    if single.any():
        centres[single] = points[compiled.anchor_atom[single]]
    return centres


def broken_entities(points, compiled: CompiledPartition, cell: UnitCell) -> np.ndarray:
    """Entities carrying a bond too long to be a bond.

    One vectorised subtraction over the whole bond list. On MD toolkit output this
    returns an empty array and make-whole does nothing further — measured: the
    longest bond over 20 real sander frames was 1.897 Å.
    """
    if compiled.bond_a.size == 0:
        return np.empty(0, dtype=np.int64)
    delta = points[compiled.bond_b] - points[compiled.bond_a]
    long = (delta * delta).sum(axis=1) > BROKEN_BOND_ANGSTROM**2
    if not long.any():
        return np.empty(0, dtype=np.int64)
    return np.unique(compiled.entity_of_atom[compiled.bond_a[long]])


def minimum_image_batch(cell: UnitCell, delta):
    """Minimum image for a whole array, returning vectors and lattice shifts."""
    return cell.minimum_image_with_shift(np.atleast_2d(np.asarray(delta, dtype="f8")))


def second_best_batch(cell: UnitCell, delta, chosen_shift) -> np.ndarray:
    """Distance to the nearest replica other than the chosen one, per row."""
    vectors = cell.vectors
    d = np.asarray(delta, dtype="f8")
    chosen = np.asarray(chosen_shift, dtype="f8")
    best = np.full(d.shape[0], np.inf)
    for offset in _NEIGHBOURS:
        if not offset.any():
            continue
        candidate = d - (chosen + offset) @ vectors
        distance = np.sqrt((candidate * candidate).sum(axis=1))
        np.minimum(best, distance, out=best)
    return best


def place_frame(
    points,
    compiled: CompiledPartition,
    cell: UnitCell,
    previous_anchors,
    *,
    frame_index: int = 0,
) -> tuple[np.ndarray, np.ndarray, list[EntityAmbiguity]]:
    """Place every entity in one pass. Returns coordinates, anchors, ambiguities."""
    current = anchors_of(points, compiled)
    previous = np.asarray(previous_anchors, dtype="f8")

    delta = current - previous
    vector, shift = minimum_image_batch(cell, delta)
    applied = -shift

    moving = np.abs(applied).sum(axis=1) > 0
    if moving.any():
        displacement = applied @ cell.vectors
        points[compiled.atom_indices] += np.repeat(
            displacement, compiled.sizes, axis=0
        )

    limit = unambiguous_radius(cell)
    best = np.sqrt((vector * vector).sum(axis=1))
    second = second_best_batch(cell, delta, shift)
    flagged = np.nonzero((second - best) < AMBIGUITY_MARGIN * limit)[0]
    flagged = np.union1d(flagged, np.nonzero(best >= limit)[0])

    ambiguities = [
        EntityAmbiguity(
            entity_id=int(index),
            frame_index=frame_index,
            displacement=float(best[index]),
            unambiguous_radius=limit,
            best=float(best[index]),
            second_best=float(second[index]),
        )
        for index in flagged
    ]
    return points, anchors_of(points, compiled), ambiguities


def make_whole_frame(
    points,
    compiled: CompiledPartition,
    partition: EntityPartition,
    bonds: dict[int, list[int]],
    cell: UnitCell,
) -> tuple[np.ndarray, int, list[Diagnostic]]:
    """Reassemble only the entities that are actually split.

    The detection is vectorised; the repair falls back to the reference
    traversal, because a torn molecule is rare and correctness there matters
    more than speed.
    """
    from titan.trajectory.continuity import make_whole

    affected = broken_entities(points, compiled, cell)
    if affected.size == 0:
        return points, 0, []

    moved_total = 0
    findings: list[Diagnostic] = []
    for entity_id in affected:
        entity = partition.entities[int(entity_id)]
        points, moved, entity_findings = make_whole(points, entity, bonds, cell)
        moved_total += moved
        findings.extend(entity_findings)
    return points, moved_total, findings


def reconstruct_compiled(
    reader,
    partition: EntityPartition,
    bonds: dict[int, list[int]],
    *,
    start_frame: int = 0,
    end_frame: int,
    initial_states: list[ContinuousEntityState] | None = None,
    semantic_atoms: set[int] | None = None,
    ambiguity_policy: AmbiguityPolicy = "block",
    topology=None,
    on_frame=None,
):
    """The vectorised equivalent of `continuity.reconstruct`.

    `on_frame(index, coordinates, record)` is called per frame so the caller can
    stream a chunk out and let the buffer go. Nothing accumulates coordinates
    here: holding 5,000 frames of 275,126 atoms would be 16 GB.
    """
    from titan.trajectory.continuity import ContinuousFrame, ReconstructionResult

    result = ReconstructionResult(
        start_frame=start_frame,
        end_frame=end_frame,
        entity_count=len(partition.entities),
        from_checkpoint=start_frame if initial_states else None,
    )
    compiled = compile_partition(partition, topology, semantic_atoms=semantic_atoms)

    anchors: np.ndarray | None = None
    if initial_states:
        anchors = np.asarray(
            [state.previous_unwrapped_anchor for state in initial_states], dtype="f8"
        )

    for frame_index in range(start_frame, end_frame + 1):
        frame = reader.frame(frame_index)
        cell = UnitCell.from_box(frame.box)
        record = ContinuousFrame(frame_index=frame_index, source_frame_index=frame_index)

        if cell is None:
            record.diagnostics.append(
                Diagnostic(
                    code="CONTINUITY.NO_BOX", severity="error",
                    title="Continuous placement needs box vectors and this frame has none",
                    detail="",
                    source="trajectory.compiled",
                    hint="Use the seekable regime for a non-periodic trajectory.",
                )
            )
            result.frames.append(record)
            result.diagnostics.extend(record.diagnostics)
            return result

        points = np.array(frame.coordinates, dtype="f8")

        points, rejoined, findings = make_whole_frame(
            points, compiled, partition, bonds, cell
        )
        record.atoms_rejoined = rejoined
        record.diagnostics.extend(findings)

        if anchors is None:
            anchors = anchors_of(points, compiled)
        else:
            points, anchors, ambiguities = place_frame(
                points, compiled, cell, anchors, frame_index=frame_index
            )
            record.ambiguities = ambiguities

        record.entities_placed = compiled.entity_count
        if record.ambiguities:
            record.diagnostics.append(
                ambiguity_diagnostic(record.ambiguities, ambiguity_policy)
            )

        result.ambiguous_entities += len(record.ambiguities)
        result.frames.append(record)

        if record.blocking:
            result.diagnostics.extend(record.blocking)
            return result

        if on_frame is not None:
            # The anchors ride along so a caller streaming the pass can emit a
            # checkpoint at a cadence point without recomputing anything.
            record.__dict__["_anchors"] = anchors
            on_frame(frame_index, points, record)

    result.frames_replayed = end_frame - start_frame
    result.states = [
        ContinuousEntityState(
            entity_id=index,
            previous_unwrapped_anchor=(float(a[0]), float(a[1]), float(a[2])),
            last_frame=end_frame,
        )
        for index, a in enumerate(anchors)
    ]
    return result
