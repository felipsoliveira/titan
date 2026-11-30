"""The vectorised path, checked against the reference it replaces.

A faster second implementation of something that already works is a liability
until it is proven identical. The reference — `continuity.reconstruct`, the
per-entity Python loop — stays in the tree for exactly this: it is slow, it is
simple, and it is the definition.

Every case the reference is tested on is run through both here, and the
coordinates must agree to within floating-point noise. Where they cannot agree
by construction, the difference is asserted rather than tolerated.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.trajectory.compiled import (
    BROKEN_BOND_ANGSTROM,
    anchors_of,
    broken_entities,
    compile_partition,
    reconstruct_compiled,
)
from titan.trajectory.continuity import reconstruct
from titan.trajectory.entities import EntityPartition, ImagingEntity
from titan.trajectory.imaging import UnitCell

ORTHO = UnitCell(lengths=(30.0, 40.0, 50.0), angles=(90.0, 90.0, 90.0))
TRICLINIC = UnitCell(lengths=(30.0, 41.0, 55.0), angles=(88.0, 97.0, 103.0))
OCTAHEDRON = UnitCell(lengths=(40.2848151,) * 3, angles=(109.471219,) * 3)


class FakeAtom:
    def __init__(self, idx):
        self.idx = idx


class FakeBond:
    def __init__(self, a, b):
        self.atom1, self.atom2 = FakeAtom(a), FakeAtom(b)


class FakeTopology:
    def __init__(self, atom_count, bonds):
        self.atoms = [FakeAtom(i) for i in range(atom_count)]
        self.bonds = [FakeBond(a, b) for a, b in bonds]


class FakeReader:
    def __init__(self, frames, boxes):
        self._frames = [np.asarray(f, dtype="f8") for f in frames]
        self._boxes = boxes

    def frame(self, index):
        class Frame:
            pass

        f = Frame()
        f.coordinates = self._frames[index]
        f.box = self._boxes[index]
        return f


def wrap_entities(points, entities, cell):
    out = np.array(points, dtype="f8", copy=True)
    inverse = np.linalg.inv(cell.vectors)
    for entity in entities:
        index = np.asarray(entity.atom_indices, dtype=np.int64)
        centre = out[index].mean(axis=0)
        out[index] -= np.floor(centre @ inverse) @ cell.vectors
    return out


def both_paths(frames, boxes, entities, bonds_pairs, *, semantic=None, policy="warn_and_choose_deterministically"):
    """Run the reference and the compiled path over the same input."""
    partition = EntityPartition(
        entities=list(entities), topology_atom_count=frames[0].shape[0]
    )
    topology = FakeTopology(frames[0].shape[0], bonds_pairs)
    adjacency: dict[int, list[int]] = {}
    for a, b in bonds_pairs:
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)

    reference = reconstruct(
        FakeReader(frames, boxes), partition, adjacency,
        start_frame=0, end_frame=len(frames) - 1,
        semantic_atoms=semantic, ambiguity_policy=policy, keep_frames=True,
    )

    captured: dict[int, np.ndarray] = {}
    compiled = reconstruct_compiled(
        FakeReader(frames, boxes), partition, adjacency,
        start_frame=0, end_frame=len(frames) - 1,
        semantic_atoms=semantic, ambiguity_policy=policy, topology=topology,
        on_frame=lambda i, points, record: captured.__setitem__(i, points.copy()),
    )
    return reference, compiled, captured


def assert_identical(reference, captured, label):
    assert reference.ok, f"{label}: reference failed"
    for record in reference.frames:
        if record.coordinates is None:
            continue
        expected = np.asarray(record.coordinates)
        got = captured[record.frame_index]
        assert np.allclose(expected, got, atol=1e-9), (
            f"{label}: frame {record.frame_index} differs by "
            f"{np.abs(expected - got).max():.3e} Å"
        )


# ---------------------------------------------------- the two agree


@pytest.mark.parametrize(
    "cell,label",
    [(ORTHO, "orthorhombic"), (TRICLINIC, "triclinic"), (OCTAHEDRON, "octahedron")],
)
def test_an_ion_crossing_a_face_agrees_in_every_cell(cell, label):
    entities = [
        ImagingEntity(entity_id=0, atom_indices=(0,), category="ion",
                      anchor_policy="single_atom")
    ]
    direction = cell.vectors[0] / np.linalg.norm(cell.vectors[0])
    truth = [np.array([[2.0, 5.0, 5.0]]) + direction * 2.0 * k for k in range(20)]
    frames = [wrap_entities(p, entities, cell) for p in truth]
    boxes = [(*cell.lengths, *cell.angles)] * len(frames)

    reference, compiled, captured = both_paths(frames, boxes, entities, [])

    assert compiled.ok
    assert_identical(reference, captured, label)


def test_waters_agree_and_stay_whole():
    water = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
    entities, bonds, base = [], [], []
    for m in range(6):
        offset = 3 * m
        entities.append(
            ImagingEntity(entity_id=m, atom_indices=(offset, offset + 1, offset + 2),
                          category="solvent_molecule", anchor_policy="geometric_centre")
        )
        bonds += [(offset, offset + 1), (offset, offset + 2)]
        base.append(water + np.array([2.0 + 4 * m, 5.0, 5.0]))
    start = np.vstack(base)

    truth = [start + np.array([1.5 * k, 0.0, 0.0]) for k in range(20)]
    frames = [wrap_entities(p, entities, ORTHO) for p in truth]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * len(frames)

    reference, compiled, captured = both_paths(frames, boxes, entities, bonds)

    assert compiled.ok
    assert_identical(reference, captured, "water")
    last = captured[len(frames) - 1]
    for m in range(6):
        offset = 3 * m
        assert np.linalg.norm(last[offset + 1] - last[offset]) == pytest.approx(0.96, abs=1e-6)


def test_a_ligand_and_a_polymer_agree_with_their_anchor_policies():
    rng = np.random.default_rng(4)
    polymer = rng.normal(scale=3.0, size=(20, 3)) + np.array([10.0, 20.0, 25.0])
    ligand = rng.normal(scale=1.0, size=(8, 3)) + np.array([25.0, 20.0, 25.0])
    start = np.vstack([polymer, ligand])

    entities = [
        ImagingEntity(entity_id=0, atom_indices=tuple(range(20)), category="polymer",
                      anchor_policy="semantic_selection"),
        ImagingEntity(entity_id=1, atom_indices=tuple(range(20, 28)),
                      category="ligand_or_cofactor", anchor_policy="geometric_centre"),
    ]
    bonds = [(i, i + 1) for i in range(19)] + [(i, i + 1) for i in range(20, 27)]
    semantic = {0, 1, 2, 3, 4}

    truth = [start + np.array([1.4 * k, 0.7 * k, 0.0]) for k in range(18)]
    frames = [wrap_entities(p, entities, TRICLINIC) for p in truth]
    boxes = [(*TRICLINIC.lengths, *TRICLINIC.angles)] * len(frames)

    reference, compiled, captured = both_paths(
        frames, boxes, entities, bonds, semantic=semantic
    )

    assert compiled.ok
    assert_identical(reference, captured, "ligand+polymer")


def test_a_changing_cell_agrees():
    entities = [
        ImagingEntity(entity_id=0, atom_indices=(0,), category="ion",
                      anchor_policy="single_atom")
    ]
    frames, boxes = [], []
    position = np.array([[2.0, 5.0, 5.0]])
    for k in range(20):
        scale = 1.0 + 0.02 * np.sin(k / 3.0)
        cell = UnitCell(lengths=tuple(v * scale for v in ORTHO.lengths),
                        angles=ORTHO.angles)
        position = position + np.array([1.7, 0.0, 0.0])
        frames.append(wrap_entities(position, entities, cell))
        boxes.append((*cell.lengths, *cell.angles))

    reference, compiled, captured = both_paths(frames, boxes, entities, [])

    assert compiled.ok
    assert_identical(reference, captured, "changing cell")


def test_ambiguous_steps_are_flagged_the_same_way():
    entities = [
        ImagingEntity(entity_id=0, atom_indices=(0,), category="ion",
                      anchor_policy="single_atom")
    ]
    step = 15.0     # exactly the unambiguous radius of ORTHO
    truth = [np.array([[2.0, 5.0, 5.0]]) + np.array([step, 0.0, 0.0]) * k for k in range(5)]
    frames = [wrap_entities(p, entities, ORTHO) for p in truth]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * len(frames)

    reference, compiled, _ = both_paths(frames, boxes, entities, [])

    assert reference.ambiguous_entities == compiled.ambiguous_entities
    assert compiled.ambiguous_entities > 0


def test_a_torn_foreign_molecule_is_repaired_by_both():
    """The fast path must not skip input that genuinely needs make-whole."""
    ring = np.stack(
        [
            1.4 * np.cos(np.linspace(0, 2 * np.pi, 6, endpoint=False)),
            1.4 * np.sin(np.linspace(0, 2 * np.pi, 6, endpoint=False)),
            np.zeros(6),
        ],
        axis=1,
    )
    entities = [
        ImagingEntity(entity_id=0, atom_indices=tuple(range(6)),
                      category="ligand_or_cofactor", anchor_policy="geometric_centre")
    ]
    bonds = [(i, (i + 1) % 6) for i in range(6)]

    placed = ring + np.array([ORTHO.lengths[0], 20.0, 25.0])
    inverse = np.linalg.inv(ORTHO.vectors)
    split = placed - np.floor(placed @ inverse) @ ORTHO.vectors

    frames = [split, split + np.array([0.5, 0.0, 0.0])]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * 2

    reference, compiled, captured = both_paths(frames, boxes, entities, bonds)

    assert compiled.ok
    assert_identical(reference, captured, "torn ring")
    last = captured[1]
    longest = max(
        float(np.linalg.norm(last[a] - last[b])) for a, b in bonds
    )
    assert longest == pytest.approx(1.4, abs=0.1), "the ring was not reassembled"


def test_no_box_blocks_in_both_paths():
    entities = [
        ImagingEntity(entity_id=0, atom_indices=(0,), category="ion",
                      anchor_policy="single_atom")
    ]
    frames = [np.array([[1.0, 1.0, 1.0]]), np.array([[2.0, 1.0, 1.0]])]
    reference, compiled, _ = both_paths(frames, [None, None], entities, [])

    assert not reference.ok and not compiled.ok
    assert any(d.code == "CONTINUITY.NO_BOX" for d in compiled.blocking)


# ------------------------------------------------------- the fast path


def test_the_fast_path_detects_nothing_on_a_whole_frame():
    """sander writes molecules whole; the detection pass should find nothing."""
    water = np.array([[10.0, 10.0, 10.0], [10.96, 10.0, 10.0], [9.76, 10.93, 10.0]])
    entities = [ImagingEntity(entity_id=0, atom_indices=(0, 1, 2))]
    topology = FakeTopology(3, [(0, 1), (0, 2)])
    partition = EntityPartition(entities=entities, topology_atom_count=3)
    compiled = compile_partition(partition, topology)

    assert broken_entities(water, compiled, ORTHO).size == 0


def test_the_fast_path_detects_a_split_molecule():
    """It must not be a way of skipping foreign input."""
    torn = np.array([[29.5, 10.0, 10.0], [0.5, 10.0, 10.0], [29.0, 10.9, 10.0]])
    entities = [ImagingEntity(entity_id=0, atom_indices=(0, 1, 2))]
    topology = FakeTopology(3, [(0, 1), (0, 2)])
    partition = EntityPartition(entities=entities, topology_atom_count=3)
    compiled = compile_partition(partition, topology)

    found = broken_entities(torn, compiled, ORTHO)
    assert found.tolist() == [0]
    assert BROKEN_BOND_ANGSTROM < 29.0, "the threshold must be well below a box"


# ---------------------------------------------------- compiled arrays


def test_the_compiled_partition_covers_every_atom_exactly_once():
    entities = [
        ImagingEntity(entity_id=0, atom_indices=(0, 1, 2)),
        ImagingEntity(entity_id=1, atom_indices=(3,)),
        ImagingEntity(entity_id=2, atom_indices=(4, 5)),
    ]
    topology = FakeTopology(6, [(0, 1), (0, 2), (4, 5)])
    partition = EntityPartition(entities=entities, topology_atom_count=6)
    compiled = compile_partition(partition, topology)

    assert sorted(compiled.atom_indices.tolist()) == list(range(6))
    assert compiled.sizes.tolist() == [3, 1, 2]
    assert compiled.offsets.tolist() == [0, 3, 4, 6]
    assert compiled.entity_of_atom.tolist() == [0, 0, 0, 1, 2, 2]


def test_anchors_honour_each_policy():
    points = np.array(
        [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0], [100.0, 0.0, 0.0]]
    )
    entities = [
        ImagingEntity(entity_id=0, atom_indices=(0, 1, 2), category="polymer",
                      anchor_policy="semantic_selection"),
        ImagingEntity(entity_id=1, atom_indices=(3,), category="ion",
                      anchor_policy="single_atom"),
    ]
    topology = FakeTopology(4, [])
    partition = EntityPartition(entities=entities, topology_atom_count=4)

    centre = anchors_of(points, compile_partition(partition, topology))
    assert np.allclose(centre[0], [4.0, 0.0, 0.0]), "geometric centre of 0,4,8"
    assert np.allclose(centre[1], [100.0, 0.0, 0.0]), "the ion is its own anchor"

    semantic = anchors_of(
        points, compile_partition(partition, topology, semantic_atoms={0, 1})
    )
    assert np.allclose(semantic[0], [2.0, 0.0, 0.0]), "the semantic subset"
    assert np.allclose(semantic[1], [100.0, 0.0, 0.0])


def test_the_compiled_path_is_reproducible():
    entities = [
        ImagingEntity(entity_id=0, atom_indices=(0,), category="ion",
                      anchor_policy="single_atom")
    ]
    rng = np.random.default_rng(3)
    truth = [np.array([[2.0, 5.0, 5.0]])]
    for _ in range(19):
        truth.append(truth[-1] + rng.normal(scale=1.1, size=(1, 3)))
    frames = [wrap_entities(p, entities, ORTHO) for p in truth]
    boxes = [(*ORTHO.lengths, *ORTHO.angles)] * len(frames)

    _, _, first = both_paths(frames, boxes, entities, [])
    _, _, second = both_paths(frames, boxes, entities, [])

    for index in first:
        assert np.array_equal(first[index], second[index])
