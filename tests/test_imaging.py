"""Periodicity: unit cells, minimum image, and the three modes.

The measurements that justify `imaging.py` are re-run here rather than quoted.
The one that matters most is the truncated octahedron: the obvious
implementation is wrong there, and the PfPK2 system is one.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.trajectory.imaging import (
    PBC_DEPENDENT,
    PERIODICITY_MODES,
    UnitCell,
    apply_imaging,
)

#: The real PfPK2 cell, read from the tetramer project's system.parm7.
PFPK2_BOX = (158.228111, 158.228111, 158.228111, 109.471219, 109.471219, 109.471219)

ORTHORHOMBIC = (34.0, 38.8, 26.6, 90.0, 90.0, 90.0)


def brute_force_minimum_image(cell: UnitCell, displacement, reach: int = 3):
    """The definition, computed the slow way: try every image and take the least."""
    vectors = cell.vectors
    offsets = np.array(
        [
            (i, j, k)
            for i in range(-reach, reach + 1)
            for j in range(-reach, reach + 1)
            for k in range(-reach, reach + 1)
        ],
        dtype="f8",
    )
    candidates = np.asarray(displacement, dtype="f8") - offsets @ vectors
    return candidates[np.argmin(np.linalg.norm(candidates, axis=1))]


# ------------------------------------------------------------- unit cells


def test_the_pfpk2_cell_is_recognised_as_a_truncated_octahedron():
    cell = UnitCell(lengths=PFPK2_BOX[:3], angles=PFPK2_BOX[3:])
    assert cell.is_truncated_octahedron
    assert not cell.is_orthorhombic
    assert cell.shape_name == "truncated octahedron"


def test_cell_vectors_are_lower_triangular():
    """The other setting differs by a rotation and would tilt every structure."""
    cell = UnitCell(lengths=PFPK2_BOX[:3], angles=PFPK2_BOX[3:])
    vectors = cell.vectors
    assert vectors[0][1] == 0 and vectors[0][2] == 0
    assert vectors[1][2] == 0
    assert np.linalg.norm(vectors[0]) == pytest.approx(PFPK2_BOX[0], rel=1e-9)
    assert np.linalg.norm(vectors[1]) == pytest.approx(PFPK2_BOX[1], rel=1e-9)
    assert np.linalg.norm(vectors[2]) == pytest.approx(PFPK2_BOX[2], rel=1e-9)


def test_a_missing_or_degenerate_box_is_not_a_cell():
    assert UnitCell.from_box(None) is None
    assert UnitCell.from_box([0.0, 0.0, 0.0, 90.0, 90.0, 90.0]) is None


# ------------------------------------------- the finding that drove the code


def test_fractional_rounding_alone_is_wrong_in_a_truncated_octahedron():
    """The naive implementation, shown failing on the cell PfPK2 actually uses.

    This test exists to stop someone "simplifying" `minimum_image` back to a
    single `round`. It asserts the naive answer is wrong, so the day it becomes
    right this test fails loudly and the extra work can be removed on evidence.
    """
    cell = UnitCell(lengths=(40.2848151,) * 3, angles=(109.471219,) * 3)
    vectors = cell.vectors
    inverse = np.linalg.inv(vectors)
    rng = np.random.default_rng(0)

    wrong = 0
    worst = 0.0
    for _ in range(2000):
        d = rng.uniform(-2.0, 2.0, 3) @ vectors
        naive = d - np.round(d @ inverse) @ vectors
        truth = brute_force_minimum_image(cell, d)
        if not np.allclose(naive, truth, atol=1e-6):
            wrong += 1
            worst = max(worst, np.linalg.norm(naive) - np.linalg.norm(truth))

    assert wrong > 400, "the naive method is supposed to fail here"
    assert worst > 10.0, f"worst overestimate only {worst:.2f} A"


def test_the_27_neighbour_search_is_exact():
    """Both cell shapes, against brute force. This is the claim being made."""
    for lengths, angles in (
        ((40.2848151,) * 3, (109.471219,) * 3),
        (ORTHORHOMBIC[:3], ORTHORHOMBIC[3:]),
        ((30.0, 41.0, 55.0), (88.0, 97.0, 103.0)),
    ):
        cell = UnitCell(lengths=lengths, angles=angles)
        rng = np.random.default_rng(11)
        for _ in range(600):
            d = rng.uniform(-2.0, 2.0, 3) @ cell.vectors
            assert np.allclose(
                cell.minimum_image(d), brute_force_minimum_image(cell, d), atol=1e-8
            ), f"{cell.shape_name} disagreed with brute force"


def test_minimum_image_handles_arrays_and_single_vectors():
    cell = UnitCell(lengths=ORTHORHOMBIC[:3], angles=ORTHORHOMBIC[3:])
    single = cell.minimum_image(np.array([35.0, 0.0, 0.0]))
    assert single.shape == (3,)
    assert single[0] == pytest.approx(1.0, abs=1e-9)

    many = cell.minimum_image(np.array([[35.0, 0.0, 0.0], [0.0, 39.0, 0.0]]))
    assert many.shape == (2, 3)


# ------------------------------ case 5: crossing a periodic boundary


def test_case_5_a_boundary_crossing_does_not_become_a_jump():
    """An atom leaving one face and entering the opposite one moved 1 A, not 33."""
    cell = UnitCell(lengths=ORTHORHOMBIC[:3], angles=ORTHORHOMBIC[3:])
    # The anchor is the alignment selection's centroid. Here it sits beside the
    # atom being followed, which is the situation the mode is for.
    anchor = np.array([33.0, 19.4, 13.3])

    before = np.array([[33.5, 19.4, 13.3]])
    after = np.array([[0.5, 19.4, 13.3]])   # 1 A further, across the face

    raw_step = float(np.linalg.norm(after[0] - before[0]))
    imaged_step = float(
        np.linalg.norm(
            cell.image_towards(after, anchor)[0] - cell.image_towards(before, anchor)[0]
        )
    )

    assert raw_step == pytest.approx(33.0, abs=1e-6), "the raw file shows a jump"
    assert imaged_step == pytest.approx(1.0, abs=1e-6), "imaging removes it"


def test_stateless_imaging_cannot_remove_every_jump():
    """The limitation of choosing an image per frame, stated rather than hidden.

    `nearest_image_to_alignment` answers "which image is closest to the anchor?"
    independently for each frame. That is deliberate: the slider seeks, so frame
    900 must not depend on having drawn frame 899. The cost is that a target
    sitting near the half-box locus can be closest to one image in one frame and
    to a different one in the next, and the display steps by nearly a box.

    A time-continuous unwrap would fix this and would make every frame depend on
    its predecessor. That trade is recorded in ADR 0012; this test is here so
    the limitation cannot be forgotten or mistaken for a bug.
    """
    cell = UnitCell(lengths=ORTHORHOMBIC[:3], angles=ORTHORHOMBIC[3:])
    anchor = np.array([17.0, 19.4, 13.3])       # the box centre: equidistant

    before = np.array([[33.5, 19.4, 13.3]])
    after = np.array([[0.5, 19.4, 13.3]])

    step = float(
        np.linalg.norm(
            cell.image_towards(after, anchor)[0] - cell.image_towards(before, anchor)[0]
        )
    )
    assert step == pytest.approx(33.0, abs=1e-6), (
        "both positions are already the nearest image to this anchor, so neither "
        "is moved and the apparent jump survives"
    )


def test_case_5_the_target_mode_moves_only_the_target():
    cell = UnitCell(lengths=ORTHORHOMBIC[:3], angles=ORTHORHOMBIC[3:])
    coordinates = np.array(
        [[17.0, 19.4, 13.3], [17.5, 19.4, 13.3], [50.9, 19.4, 13.3]]
    )

    result = apply_imaging(
        coordinates,
        mode="nearest_image_to_alignment",
        cell=cell,
        anchor_atoms=[0, 1],
        target_atoms=[2],
    )

    assert result.applied
    assert result.moved_atoms == 1
    out = np.asarray(result.coordinates)
    assert np.allclose(out[0], coordinates[0]), "the anchor must not move"
    assert np.allclose(out[1], coordinates[1])
    assert out[2][0] == pytest.approx(50.9 - ORTHORHOMBIC[0], abs=1e-6)


def test_autoimage_moves_whole_molecules_never_half_of_one():
    """Imaging atom by atom tears a residue across the box."""
    cell = UnitCell(lengths=ORTHORHOMBIC[:3], angles=ORTHORHOMBIC[3:])
    # A two-atom molecule straddling the far face, 1.5 A apart.
    coordinates = np.array(
        [[17.0, 19.4, 13.3], [33.8, 19.4, 13.3], [35.3, 19.4, 13.3]]
    )
    molecules = [[0], [1, 2]]

    result = apply_imaging(
        coordinates,
        mode="autoimage_solute",
        cell=cell,
        molecules=molecules,
        anchor_atoms=[0],
    )

    out = np.asarray(result.coordinates)
    bond_before = np.linalg.norm(coordinates[2] - coordinates[1])
    bond_after = np.linalg.norm(out[2] - out[1])
    assert bond_after == pytest.approx(bond_before, abs=1e-9), "the molecule was split"


# ---------------------------------------- case 6: a trajectory with no box


def test_case_6_pbc_modes_refuse_to_run_without_a_box():
    for mode in PBC_DEPENDENT:
        result = apply_imaging(
            np.zeros((3, 3)), mode=mode, cell=None, anchor_atoms=[0], target_atoms=[1]
        )
        assert not result.applied
        finding = next(
            d for d in result.diagnostics if d.code == "TRAJECTORY.NO_BOX_FOR_IMAGING"
        )
        assert finding.blocking
        assert finding.hint


def test_case_6_the_no_periodicity_mode_still_works_without_a_box():
    """A vacuum simulation is a legitimate thing to watch."""
    coordinates = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    result = apply_imaging(coordinates, mode="none", cell=None)

    assert not result.blocking
    assert not result.applied
    assert np.allclose(np.asarray(result.coordinates), coordinates)


def test_imaging_never_mutates_the_input():
    coordinates = np.array([[17.0, 19.4, 13.3], [50.9, 19.4, 13.3]])
    original = coordinates.copy()
    cell = UnitCell(lengths=ORTHORHOMBIC[:3], angles=ORTHORHOMBIC[3:])

    apply_imaging(
        coordinates,
        mode="nearest_image_to_alignment",
        cell=cell,
        anchor_atoms=[0],
        target_atoms=[1],
    )

    assert np.allclose(coordinates, original), "the raw frame was modified in place"


def test_every_declared_mode_is_handled():
    """A mode added to the literal and forgotten in the code fails here."""
    cell = UnitCell(lengths=ORTHORHOMBIC[:3], angles=ORTHORHOMBIC[3:])
    for mode in PERIODICITY_MODES:
        result = apply_imaging(
            np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
            mode=mode,
            cell=cell,
            molecules=[[0], [1]],
            anchor_atoms=[0],
            target_atoms=[1],
        )
        assert not result.blocking, f"{mode}: {[d.title for d in result.diagnostics]}"
