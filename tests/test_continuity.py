"""The continuous regime: whole entities, history, checkpoints.

Everything here is built so the right answer is known before the code runs. A
real trajectory cannot tell you whether an ion "really" crossed a boundary or
jumped; a frame you constructed can.

The reference for the continuous path is the *truth used to build the frames* —
never a second call into the reconstruction.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.diagnostics import Diagnostic
from titan.trajectory.checkpoints import (
    ALGORITHM_VERSION,
    CheckpointStore,
    ContinuousCheckpoint,
)
from titan.trajectory.continuity import (
    TEMPORAL_REGIMES,
    ContinuousEntityState,
    anchor_of,
    make_whole,
    place_continuously,
    reconstruct,
    unambiguous_radius,
)
from titan.trajectory.entities import (
    EntityPartition,
    ImagingEntity,
)
from titan.trajectory.imaging import UnitCell

ORTHO = UnitCell(lengths=(30.0, 40.0, 50.0), angles=(90.0, 90.0, 90.0))
TRICLINIC = UnitCell(lengths=(30.0, 41.0, 55.0), angles=(88.0, 97.0, 103.0))
OCTAHEDRON = UnitCell(lengths=(40.2848151,) * 3, angles=(109.471219,) * 3)


class FakeReader:
    """A trajectory of frames built by hand, with a box that may vary."""

    def __init__(self, frames, boxes):
        self._frames = [np.asarray(f, dtype="f8") for f in frames]
        self._boxes = boxes

    def frame(self, index):
        class Frame:
            pass

        f = Frame()
        f.coordinates = self._frames[index]
        f.box = self._boxes[index]
        f.index = index
        return f

    @property
    def frame_count(self):
        return len(self._frames)


def wrap_entities(points, entities, cell):
    """Fold each entity into the primary cell, as a wrapped trajectory would."""
    out = np.array(points, dtype="f8", copy=True)
    inverse = np.linalg.inv(cell.vectors)
    for entity in entities:
        index = np.asarray(entity.atom_indices, dtype=np.int64)
        centre = out[index].mean(axis=0)
        out[index] -= np.floor(centre @ inverse) @ cell.vectors
    return out


def single_atom_entities(count, category="ion"):
    return [
        ImagingEntity(
            entity_id=i,
            atom_indices=(i,),
            category=category,
            anchor_policy="single_atom",
        )
        for i in range(count)
    ]


def partition_of(entities, atom_count):
    return EntityPartition(entities=list(entities), topology_atom_count=atom_count)


def run(frames, boxes, entities, **kwargs):
    reader = FakeReader(frames, boxes)
    return reconstruct(
        reader,
        partition_of(entities, frames[0].shape[0]),
        kwargs.pop("bonds", {}),
        start_frame=kwargs.pop("start_frame", 0),
        end_frame=kwargs.pop("end_frame", len(frames) - 1),
        **kwargs,
    )


# =========================================== the two regimes are different


def test_the_regimes_are_named_and_neither_is_called_correct():
    from titan.trajectory.continuity import (
        TEMPORAL_DESCRIPTIONS,
        TEMPORAL_LABELS,
    )

    assert TEMPORAL_REGIMES == ("seekable", "continuous")
    for regime in TEMPORAL_REGIMES:
        assert regime in TEMPORAL_LABELS and regime in TEMPORAL_DESCRIPTIONS
        text = TEMPORAL_DESCRIPTIONS[regime].lower()
        assert "correct" not in text and "true" not in text


def test_the_unambiguous_radius_is_half_the_smallest_perpendicular_width():
    """The standard minimum-image limit, not half the shortest edge.

    For the truncated octahedron the two differ: the edge is 40.28 A but the
    perpendicular width is 32.89 A, so the limit is 16.45 A and not 20.14 A.
    """
    assert unambiguous_radius(ORTHO) == pytest.approx(15.0)
    assert unambiguous_radius(OCTAHEDRON) == pytest.approx(16.446, abs=1e-2)
    assert unambiguous_radius(OCTAHEDRON) < OCTAHEDRON.lengths[0] / 2


# =============================== case 1-2: an ion crossing a face


@pytest.mark.parametrize(
    "cell,name", [(ORTHO, "orthorhombic"), (TRICLINIC, "triclinic")]
)
def test_case_1_2_an_ion_crossing_a_face_does_not_jump(cell, name):
    """Criterion 11 and 12 together, in both box shapes."""
    entities = single_atom_entities(1)
    direction = cell.vectors[0] / np.linalg.norm(cell.vectors[0])
    truth = [np.array([[2.0, 5.0, 5.0]]) + direction * 2.0 * k for k in range(25)]
    frames = [wrap_entities(p, entities, cell) for p in truth]
    boxes = [(*cell.lengths, *cell.angles)] * len(frames)

    # Seekable: the stored coordinates jump when the ion leaves the cell.
    stored = np.asarray([f[0] for f in frames])
    assert np.linalg.norm(np.diff(stored, axis=0), axis=1).max() > 20.0, (
        f"{name}: the wrapped trajectory is supposed to jump"
    )

    result = run(frames, boxes, entities, keep_frames=True)

    assert result.ok, [d.title for d in result.blocking]
    path = np.asarray([np.asarray(f.coordinates)[0] for f in result.frames])
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert steps.max() == pytest.approx(2.0, abs=1e-6), f"{name}: {steps.max()}"
    # And it matches the truth it was built from, up to the starting image.
    assert np.allclose(path - path[0], np.asarray(truth)[:, 0] - truth[0][0], atol=1e-6)


# ================================= case 3-6: whole entities


@pytest.fixture
def ring():
    """A six-atom ring: bonds close a cycle, so make-whole must be consistent."""
    angles = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    coordinates = np.stack(
        [1.4 * np.cos(angles), 1.4 * np.sin(angles), np.zeros(6)], axis=1
    )
    bonds = {i: [(i - 1) % 6, (i + 1) % 6] for i in range(6)}
    return coordinates, bonds


def test_case_6_a_ring_crossing_the_boundary_stays_a_ring(ring):
    """Criterion 4: a ligand is chemically whole after crossing."""
    base, bonds = ring
    entity = ImagingEntity(
        entity_id=0,
        atom_indices=tuple(range(6)),
        category="ligand_or_cofactor",
        anchor_policy="geometric_centre",
    )
    # Put the ring astride the +x face and fold every atom in, which splits it.
    placed = base + np.array([ORTHO.lengths[0], 20.0, 25.0])
    inverse = np.linalg.inv(ORTHO.vectors)
    split = placed - np.floor(placed @ inverse) @ ORTHO.vectors

    def longest_bond(points):
        return max(
            float(np.linalg.norm(points[a] - points[b]))
            for a, neighbours in bonds.items()
            for b in neighbours
        )

    assert longest_bond(split) > 20.0, "the ring is supposed to be torn"

    whole, moved, findings = make_whole(split, entity, bonds, ORTHO)

    assert not findings, [d.title for d in findings]
    assert moved > 0
    assert longest_bond(whole) == pytest.approx(1.4, abs=0.1)


def test_a_consistent_cycle_produces_no_diagnostic(ring):
    base, bonds = ring
    entity = ImagingEntity(entity_id=0, atom_indices=tuple(range(6)))
    whole, _, findings = make_whole(base + 10.0, entity, bonds, ORTHO)
    assert not findings
    assert np.allclose(whole, base + 10.0)


def test_case_7_a_cycle_that_closes_onto_another_image_is_reported():
    """A molecule larger than the cell cannot be made whole.

    The ring is built with a circumference longer than the box, so walking round
    it arrives back at the root a lattice vector away. Keeping whichever path
    got there first would silently draw a molecule that spans two images.
    """
    cell = UnitCell(lengths=(10.0, 10.0, 10.0), angles=(90.0, 90.0, 90.0))
    # Eight atoms spaced 2 A around a 16 A circumference in a 10 A box.
    coordinates = np.zeros((8, 3))
    coordinates[:, 0] = np.arange(8) * 2.0
    bonds = {i: [(i - 1) % 8, (i + 1) % 8] for i in range(8)}
    entity = ImagingEntity(entity_id=0, atom_indices=tuple(range(8)))

    _, _, findings = make_whole(coordinates, entity, bonds, cell)

    codes = {d.code for d in findings}
    assert "CONTINUITY.INCONSISTENT_CYCLE" in codes
    assert all(d.blocking for d in findings)


def test_case_5_water_molecules_stay_whole_across_the_boundary():
    """Criterion 5, and the shift is one shift for all three atoms."""
    water = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    bonds = {0: [1, 2], 1: [0], 2: [0]}
    entity = ImagingEntity(
        entity_id=0,
        atom_indices=(0, 1, 2),
        category="solvent_molecule",
        anchor_policy="geometric_centre",
    )
    direction = np.array([1.0, 0.0, 0.0])
    truth = [water + np.array([1.0, 5.0, 5.0]) + direction * 1.5 * k for k in range(30)]
    frames = [wrap_entities(p, [entity], ORTHO) for p in truth]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * len(frames)

    result = run(frames, boxes, [entity], bonds=bonds, keep_frames=True)

    assert result.ok
    for record in result.frames:
        points = np.asarray(record.coordinates)
        assert np.linalg.norm(points[1] - points[0]) == pytest.approx(0.96, abs=1e-6)
        assert np.linalg.norm(points[2] - points[0]) == pytest.approx(0.96, abs=0.01)


def test_case_4_a_ligand_receives_one_shift_for_every_atom():
    """Criterion 2: never a different image for atoms of the same entity."""
    ligand = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [3.0, 0.0, 0.0]])
    entity = ImagingEntity(
        entity_id=0,
        atom_indices=(0, 1, 2),
        category="ligand_or_cofactor",
        anchor_policy="geometric_centre",
    )
    # Sitting astride the face: its centre is inside, two atoms are not.
    points = ligand + np.array([ORTHO.lengths[0] - 1.5, 10.0, 10.0])
    previous = np.array([ORTHO.lengths[0] - 1.5 + 1.5, 10.0, 10.0])

    moved, shift, _ = place_continuously(points, entity, ORTHO, previous)

    applied = moved - points
    assert np.allclose(applied, applied[0]), "the atoms received different shifts"


def test_case_5_polymer_uses_its_semantic_anchor():
    """Criterion 7: the polymer anchor is the resolved selection, not the centre."""
    points = np.array(
        [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]]
    )
    entity = ImagingEntity(
        entity_id=0,
        atom_indices=(0, 1, 2, 3),
        category="polymer",
        anchor_policy="semantic_selection",
    )

    semantic = anchor_of(points, entity, {0, 1})
    geometric = anchor_of(points, entity, None)

    assert np.allclose(semantic, [5.0, 0.0, 0.0])
    assert np.allclose(geometric, [15.0, 0.0, 0.0])
    assert not np.allclose(semantic, geometric), "the two anchors must differ here"


def test_a_polymer_falls_back_to_the_centre_only_when_told_nothing():
    entity = ImagingEntity(
        entity_id=0, atom_indices=(0, 1), category="polymer",
        anchor_policy="semantic_selection",
    )
    points = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0]])
    assert np.allclose(anchor_of(points, entity, set()), [2.0, 0.0, 0.0])


# ==================================== case 8-9: ambiguity


def test_case_9_a_step_at_the_resolvable_limit_blocks():
    """Criterion 23: no false confidence where the choice is genuinely a toss-up.

    A step of exactly the unambiguous radius has two replicas equally far away.
    That *is* detectable from the wrapped data, and it blocks.
    """
    entities = single_atom_entities(1)
    step = unambiguous_radius(ORTHO)          # exactly half the smallest width
    truth = [np.array([[2.0, 5.0, 5.0]]) + np.array([step, 0.0, 0.0]) * k for k in range(4)]
    frames = [wrap_entities(p, entities, ORTHO) for p in truth]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * len(frames)

    result = run(frames, boxes, entities, ambiguity_policy="block")

    assert not result.ok
    finding = next(
        d for d in result.blocking if d.code == "CONTINUITY.AMBIGUOUS_PLACEMENT"
    )
    assert "stride" in finding.detail or "stride" in (finding.hint or "")
    assert result.ambiguous_entities >= 1


def test_the_same_step_can_be_allowed_by_explicit_policy():
    entities = single_atom_entities(1)
    step = unambiguous_radius(ORTHO)
    truth = [np.array([[2.0, 5.0, 5.0]]) + np.array([step, 0.0, 0.0]) * k for k in range(4)]
    frames = [wrap_entities(p, entities, ORTHO) for p in truth]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * len(frames)

    result = run(
        frames, boxes, entities,
        ambiguity_policy="warn_and_choose_deterministically", keep_frames=True,
    )

    assert result.ok, "an explicit policy may allow it"
    assert result.ambiguous_entities >= 1
    assert any(
        d.code == "CONTINUITY.AMBIGUOUS_PLACEMENT" and d.severity == "warning"
        for f in result.frames for d in f.diagnostics
    )


def test_a_step_far_past_the_limit_is_silently_reconstructed_the_short_way():
    """The limitation, asserted rather than hoped away.

    A true step of 21 Å in a 30 Å box is stored as a −9 Å step. Those two are
    the *same numbers*: nothing in the file distinguishes "moved 21 Å forward"
    from "moved 9 Å backward". The reconstruction takes the short path, reports
    no ambiguity — because there is none to see — and is wrong.

    No algorithm can do better; the information is not in the data. What can be
    done is to say so, which is why this test exists and why the ADR records it
    as a property of the regime rather than a defect.
    """
    entities = single_atom_entities(1)
    limit = unambiguous_radius(ORTHO)
    step = limit * 1.4                      # 21 Å in a 30 Å box
    truth = [np.array([[2.0, 5.0, 5.0]]) + np.array([step, 0.0, 0.0]) * k for k in range(4)]
    frames = [wrap_entities(p, entities, ORTHO) for p in truth]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * len(frames)

    result = run(frames, boxes, entities, ambiguity_policy="block", keep_frames=True)

    assert result.ok, "there is nothing detectable to block on"
    assert result.ambiguous_entities == 0

    path = np.asarray([np.asarray(f.coordinates)[0] for f in result.frames])
    steps = np.diff(path, axis=0)[:, 0]
    # It went backwards by 9 Å instead of forwards by 21 Å.
    assert np.allclose(steps, -(ORTHO.lengths[0] - step), atol=1e-6)
    assert not np.allclose(steps, step, atol=1e-6), "the true motion was not recovered"


def test_case_8_two_nearly_equidistant_replicas_are_flagged():
    entities = single_atom_entities(1)
    half = ORTHO.lengths[0] / 2
    truth = [np.array([[2.0, 5.0, 5.0]]), np.array([[2.0 + half, 5.0, 5.0]])]
    frames = [wrap_entities(p, entities, ORTHO) for p in truth]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * 2

    result = run(frames, boxes, entities, ambiguity_policy="warn_and_choose_deterministically")

    assert result.ambiguous_entities == 1
    ambiguity = result.frames[1].ambiguities[0]
    assert ambiguity.margin == pytest.approx(0.0, abs=1e-6), (
        "an exact half-box step has two equidistant replicas"
    )


def test_a_well_sampled_walk_raises_nothing():
    entities = single_atom_entities(1)
    truth = [np.array([[2.0, 5.0, 5.0]]) + np.array([2.0, 0.0, 0.0]) * k for k in range(40)]
    frames = [wrap_entities(p, entities, ORTHO) for p in truth]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * len(frames)

    result = run(frames, boxes, entities)

    assert result.ok
    assert result.ambiguous_entities == 0


# ================================ case 10: a box that changes


def test_case_10_a_cell_that_changes_between_frames_stays_continuous():
    """Criterion 10. The state is a position, not an integer shift.

    Under NPT the cell breathes. A shift recorded as `(1, 0, 0)` is a different
    displacement in every frame, so storing shifts rather than positions would
    drift as the box changed.
    """
    entities = single_atom_entities(1)
    truth, frames, boxes = [], [], []
    position = np.array([[2.0, 5.0, 5.0]])
    for k in range(30):
        scale = 1.0 + 0.02 * np.sin(k / 3.0)          # a breathing box
        cell = UnitCell(
            lengths=tuple(v * scale for v in ORTHO.lengths), angles=ORTHO.angles
        )
        position = position + np.array([1.7, 0.0, 0.0])
        truth.append(position.copy())
        frames.append(wrap_entities(position, entities, cell))
        boxes.append((*cell.lengths, *cell.angles))

    result = run(frames, boxes, entities, keep_frames=True)

    assert result.ok, [d.title for d in result.blocking]
    path = np.asarray([np.asarray(f.coordinates)[0] for f in result.frames])
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert steps.max() == pytest.approx(1.7, abs=1e-6), (
        f"a changing cell broke continuity: largest step {steps.max():.3f}"
    )


# ================================ case 11-13: checkpoints


@pytest.fixture
def walk_case():
    """A long enough walk that a checkpoint in the middle is meaningful."""
    entities = single_atom_entities(3)
    rng = np.random.default_rng(5)
    start = np.array([[2.0, 5.0, 5.0], [10.0, 20.0, 30.0], [25.0, 35.0, 45.0]])
    truth = [start]
    for _ in range(59):
        truth.append(truth[-1] + rng.normal(scale=1.2, size=(3, 3)))
    frames = [wrap_entities(p, entities, ORTHO) for p in truth]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * len(frames)
    return entities, frames, boxes, np.asarray(truth)


def test_case_11_replay_from_a_checkpoint_equals_playback_from_zero(walk_case):
    """Criterion 14, the contract checkpoints exist for."""
    entities, frames, boxes, _ = walk_case
    reader = FakeReader(frames, boxes)
    partition = partition_of(entities, 3)

    full = reconstruct(reader, partition, {}, start_frame=0, end_frame=59, keep_frames=True)
    assert full.ok

    # A checkpoint at frame 30, then replay to 59.
    to_thirty = reconstruct(reader, partition, {}, start_frame=0, end_frame=30)
    resumed = reconstruct(
        reader, partition, {}, start_frame=30, end_frame=59,
        initial_states=to_thirty.states, keep_frames=True,
    )

    assert resumed.ok
    assert np.allclose(
        np.asarray(full.frames[-1].coordinates),
        np.asarray(resumed.frames[-1].coordinates),
        atol=1e-12,
    ), "replay from a checkpoint diverged from playback"
    assert resumed.from_checkpoint == 30
    assert resumed.frames_replayed == 29


def test_a_checkpoint_at_every_cadence_reproduces_the_same_frame(walk_case):
    entities, frames, boxes, _ = walk_case
    reader = FakeReader(frames, boxes)
    partition = partition_of(entities, 3)
    reference = reconstruct(reader, partition, {}, start_frame=0, end_frame=50,
                            keep_frames=True)

    for checkpoint_frame in (0, 10, 20, 40, 50):
        seed = reconstruct(reader, partition, {}, start_frame=0, end_frame=checkpoint_frame)
        resumed = reconstruct(
            reader, partition, {}, start_frame=checkpoint_frame, end_frame=50,
            initial_states=seed.states, keep_frames=True,
        )
        assert np.allclose(
            np.asarray(reference.frames[-1].coordinates),
            np.asarray(resumed.frames[-1].coordinates),
            atol=1e-12,
        ), f"checkpoint {checkpoint_frame} diverged"


def test_case_12_an_incompatible_checkpoint_is_refused_not_partly_reused():
    """Criterion 18."""
    expected = ContinuousCheckpoint(
        frame_index=-1, trajectory_identity="a.nc", trajectory_hash="aaa",
        topology_hash="bbb", entity_partition_hash="ccc",
    )
    store = CheckpointStore()
    store.add(
        ContinuousCheckpoint(
            frame_index=100, trajectory_identity="a.nc", trajectory_hash="aaa",
            topology_hash="DIFFERENT", entity_partition_hash="ccc",
        )
    )

    chosen, findings = store.validate_against(expected, 150)

    assert chosen is None, "a mismatching checkpoint must not be used at all"
    finding = findings[0]
    assert finding.code == "CHECKPOINT.INCOMPATIBLE"
    assert finding.blocking
    assert "topology_hash" in finding.detail


@pytest.mark.parametrize(
    "field,value",
    [
        ("algorithm_version", ALGORITHM_VERSION + 1),
        ("trajectory_hash", "other"),
        ("entity_partition_hash", "other"),
        ("ambiguity_policy", "warn_and_choose_deterministically"),
    ],
)
def test_every_identity_field_invalidates_a_checkpoint(field, value):
    expected = ContinuousCheckpoint(
        frame_index=-1, trajectory_identity="a.nc", trajectory_hash="aaa",
        topology_hash="bbb", entity_partition_hash="ccc",
    )
    other = expected.model_copy(update={"frame_index": 100, field: value})
    assert field in other.matches(expected)


def test_a_matching_checkpoint_is_accepted_and_says_what_it_replays():
    expected = ContinuousCheckpoint(
        frame_index=-1, trajectory_identity="a.nc", trajectory_hash="aaa",
        topology_hash="bbb", entity_partition_hash="ccc",
    )
    store = CheckpointStore()
    for frame in (0, 100, 200):
        store.add(expected.model_copy(update={"frame_index": frame}))

    chosen, findings = store.validate_against(expected, 250)

    assert chosen is not None and chosen.frame_index == 200
    assert findings[0].code == "CHECKPOINT.REUSED"
    assert "replaying 50 frames" in findings[0].title


def test_case_13_seeking_before_the_first_checkpoint_starts_from_the_beginning():
    expected = ContinuousCheckpoint(
        frame_index=-1, trajectory_identity="a.nc", trajectory_hash="aaa",
        topology_hash="bbb", entity_partition_hash="ccc",
    )
    store = CheckpointStore()
    store.add(expected.model_copy(update={"frame_index": 100}))

    chosen, findings = store.validate_against(expected, 40)

    assert chosen is None
    assert findings[0].code == "CHECKPOINT.NONE_AVAILABLE"
    assert not findings[0].blocking, "starting from frame 0 is not an error"


def test_the_nearest_checkpoint_before_a_frame_is_chosen():
    base = ContinuousCheckpoint(
        frame_index=-1, trajectory_identity="a.nc", trajectory_hash="aaa",
        topology_hash="bbb", entity_partition_hash="ccc",
    )
    store = CheckpointStore()
    for frame in (0, 100, 200, 300):
        store.add(base.model_copy(update={"frame_index": frame}))

    assert store.nearest_before(250).frame_index == 200
    assert store.nearest_before(300).frame_index == 300
    assert store.nearest_before(99).frame_index == 0


# ============================= determinism and independence


def test_the_result_does_not_depend_on_how_often_it_is_asked(walk_case):
    """Criteria 15 and 16: speed, pause and resume are not scientific inputs.

    Playback rate lives in a render loop; the reconstruction is driven by the
    sequence of frames. Replaying in chunks — which is what pausing and resuming
    produce — must give the same answer as one pass.
    """
    entities, frames, boxes, _ = walk_case
    reader = FakeReader(frames, boxes)
    partition = partition_of(entities, 3)

    one_pass = reconstruct(reader, partition, {}, start_frame=0, end_frame=59,
                           keep_frames=True)

    # Three "sessions", as if the user paused twice.
    states = None
    last = None
    for start, end in ((0, 12), (12, 41), (41, 59)):
        chunk = reconstruct(
            reader, partition, {}, start_frame=start, end_frame=end,
            initial_states=states, keep_frames=True,
        )
        states = chunk.states
        last = chunk

    assert np.allclose(
        np.asarray(one_pass.frames[-1].coordinates),
        np.asarray(last.frames[-1].coordinates),
        atol=1e-12,
    )


def test_reconstruction_is_reproducible(walk_case):
    entities, frames, boxes, _ = walk_case
    reader = FakeReader(frames, boxes)
    partition = partition_of(entities, 3)

    first = reconstruct(reader, partition, {}, start_frame=0, end_frame=59,
                        keep_frames=True)
    second = reconstruct(reader, partition, {}, start_frame=0, end_frame=59,
                         keep_frames=True)

    assert np.allclose(
        np.asarray(first.frames[-1].coordinates),
        np.asarray(second.frames[-1].coordinates),
        atol=1e-15,
    )
    assert [s.previous_unwrapped_anchor for s in first.states] == [
        s.previous_unwrapped_anchor for s in second.states
    ]


def test_a_frame_without_a_box_blocks_the_continuous_regime():
    entities = single_atom_entities(1)
    frames = [np.array([[1.0, 1.0, 1.0]]), np.array([[2.0, 1.0, 1.0]])]

    result = run(frames, [None, None], entities)

    assert not result.ok
    finding = next(d for d in result.blocking if d.code == "CONTINUITY.NO_BOX")
    assert "seekable" in (finding.hint or "")


def test_make_whole_normally_changes_nothing():
    """Measured: sander writes molecules whole, so this is a guard, not a repair.

    If it starts moving atoms on MD toolkit output, either the input was reprocessed
    by something that wraps per atom, or the bond graph does not match the
    coordinates. Both are worth noticing.
    """
    water = np.array([[10.0, 10.0, 10.0], [10.96, 10.0, 10.0], [9.76, 10.93, 10.0]])
    entity = ImagingEntity(entity_id=0, atom_indices=(0, 1, 2))
    bonds = {0: [1, 2], 1: [0], 2: [0]}

    whole, moved, findings = make_whole(water, entity, bonds, ORTHO)

    assert moved == 0
    assert not findings
    assert np.allclose(whole, water)
