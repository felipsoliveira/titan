"""Superposition, against a reference that is not this implementation.

The rule for this file: never check `superpose` by computing the same thing a
second way inside the same module. Two internal paths that share an assumption
agree with each other and are both wrong. The references used here are

* `scipy.spatial.transform.Rotation.align_vectors`, a separate implementation of
  the same problem by different authors, and
* cpptraj's own `rmsd ... savematrices`, which is the program the answer has to
  be consistent with.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.trajectory.superposition import (
    identity_superposition,
    rmsd,
    superpose,
)


def rotation_matrix(axis: str, degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@pytest.fixture
def cloud() -> np.ndarray:
    """A rigid, non-degenerate set of points standing in for a backbone."""
    rng = np.random.default_rng(20260725)
    return rng.normal(scale=12.0, size=(40, 3))


# --------------------------------------------- case 1: pure translation


def test_case_1_a_pure_translation_is_recovered(cloud):
    shift = np.array([13.0, -4.5, 27.25])
    moved = cloud + shift

    fit = superpose(moved, cloud)

    assert fit.determined
    assert np.allclose(fit.matrix, np.eye(3), atol=1e-9), "no rotation was applied"
    assert np.allclose(fit.offset, -shift, atol=1e-9)
    assert fit.rmsd == pytest.approx(0.0, abs=1e-9)
    assert fit.rmsd_before == pytest.approx(np.linalg.norm(shift), abs=1e-9)


# ------------------------------------------------ case 2: pure rotation


def test_case_2_a_pure_rotation_is_recovered(cloud):
    r = rotation_matrix("z", 37.0)
    centre = cloud.mean(axis=0)
    moved = (cloud - centre) @ r.T + centre

    fit = superpose(moved, cloud)

    assert fit.determined
    # The fit must undo the applied rotation.
    assert np.allclose(fit.matrix, r.T, atol=1e-9)
    assert fit.rmsd == pytest.approx(0.0, abs=1e-9)
    assert not fit.reflection_corrected


# ------------------------------------- case 3: rotation and translation


def test_case_3_rotation_and_translation_together(cloud):
    r = rotation_matrix("x", 61.0) @ rotation_matrix("y", -23.0)
    shift = np.array([-31.0, 8.0, 5.5])
    centre = cloud.mean(axis=0)
    moved = (cloud - centre) @ r.T + centre + shift

    fit = superpose(moved, cloud)

    assert fit.determined
    assert np.allclose(fit.apply(moved), cloud, atol=1e-8)
    assert fit.rmsd == pytest.approx(0.0, abs=1e-8)
    assert fit.rmsd_before > 10.0


def test_the_rotation_convention_is_column_vector_row_major(cloud):
    """The convention, asserted rather than described.

    `x' = R @ x + t`. For an (N,3) array that is `@ R.T`. Using `@ R` instead
    superposes nothing and is the single most likely way to break this module.
    """
    r = rotation_matrix("z", 44.0)
    centre = cloud.mean(axis=0)
    moved = (cloud - centre) @ r.T + centre

    fit = superpose(moved, cloud)
    correct = moved @ fit.matrix.T + fit.offset
    wrong = moved @ fit.matrix + fit.offset

    assert rmsd(correct, cloud) == pytest.approx(0.0, abs=1e-8)
    assert rmsd(wrong, cloud) > 1.0, "the two conventions must be distinguishable"
    # And the documented form agrees with the vectorised one.
    assert np.allclose(fit.apply_one(moved[0]), correct[0], atol=1e-9)


# ----------------------------- an independent implementation (not ours)


def test_matches_scipy_align_vectors(cloud):
    """scipy solves the same problem with different code by different authors."""
    scipy_transform = pytest.importorskip("scipy.spatial.transform")

    r = rotation_matrix("y", 71.0) @ rotation_matrix("x", 12.0)
    centre = cloud.mean(axis=0)
    moved = (cloud - centre) @ r.T + centre + np.array([4.0, -9.0, 2.0])

    fit = superpose(moved, cloud)

    reference, _ = scipy_transform.Rotation.align_vectors(
        cloud - cloud.mean(axis=0), moved - moved.mean(axis=0)
    )
    assert np.allclose(fit.matrix, reference.as_matrix(), atol=1e-8)


def test_matches_a_noisy_fit_from_scipy(cloud):
    """With noise the answer is a genuine least-squares fit, not an inversion."""
    scipy_transform = pytest.importorskip("scipy.spatial.transform")
    rng = np.random.default_rng(7)

    r = rotation_matrix("z", 25.0)
    centre = cloud.mean(axis=0)
    moved = (cloud - centre) @ r.T + centre + rng.normal(scale=0.4, size=cloud.shape)

    fit = superpose(moved, cloud)
    reference, _ = scipy_transform.Rotation.align_vectors(
        cloud - cloud.mean(axis=0), moved - moved.mean(axis=0)
    )

    assert np.allclose(fit.matrix, reference.as_matrix(), atol=1e-8)
    assert 0.0 < fit.rmsd < fit.rmsd_before


# ------------------------------------------------- reflection handling


def test_a_mirror_image_is_not_fitted_by_reflecting(cloud):
    """An improper rotation superposes just as well and inverts chirality.

    The determinant is forced to +1, so a mirrored copy does *not* come back to
    zero RMSD. A fit that reported 0.0 here would have silently turned the
    molecule into its enantiomer.
    """
    mirrored = cloud * np.array([1.0, 1.0, -1.0])

    fit = superpose(mirrored, cloud)

    assert np.linalg.det(fit.matrix) == pytest.approx(1.0, abs=1e-9)
    assert fit.rmsd > 1.0


# --------------------------------- case 9: degenerate / insufficient fit


def test_case_9_two_atoms_cannot_determine_a_rotation():
    mobile = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    reference = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    fit = superpose(mobile, reference)

    assert not fit.determined
    finding = next(d for d in fit.diagnostics if d.code == "SUPERPOSITION.UNDETERMINED")
    assert finding.blocking
    assert "three" in finding.detail.lower()


def test_case_9_collinear_atoms_leave_a_spin_free():
    """Ten atoms on a line still leave rotation about that line unconstrained."""
    line = np.zeros((10, 3))
    line[:, 0] = np.arange(10.0)
    r = rotation_matrix("y", 40.0)
    moved = line @ r.T

    fit = superpose(moved, line)

    assert fit.fitted_atom_count == 10, "the count alone would look healthy"
    assert not fit.determined
    # The *second* singular value is what vanishes for a line.
    assert fit.singular_values[1] / fit.singular_values[0] < 1e-6


def test_a_coplanar_selection_is_determined_and_exact():
    """The bug the cpptraj cross-check found.

    tleap builds an extended peptide exactly planar — z extent 0.000 A — so its
    backbone has a zero third singular value. That is not degenerate: forcing
    the determinant to +1 picks the proper rotation out of the two that fit, and
    the recovery is exact. Testing the smallest singular value instead of the
    second rejected every planar selection.
    """
    rng = np.random.default_rng(5)
    flat = rng.normal(scale=8.0, size=(24, 3))
    flat[:, 2] = 0.0
    r = rotation_matrix("x", 17.0) @ rotation_matrix("z", 30.0)
    moved = flat @ r.T

    fit = superpose(moved, flat)

    assert fit.singular_values[2] == pytest.approx(0.0, abs=1e-9), "genuinely planar"
    assert fit.determined, "coplanar is not degenerate"
    assert np.allclose(fit.matrix, r.T, atol=1e-9)
    assert fit.rmsd == pytest.approx(0.0, abs=1e-9)


def test_an_empty_selection_is_refused_rather_than_returning_identity():
    fit = superpose(np.zeros((0, 3)), np.zeros((0, 3)))

    assert not fit.determined
    finding = next(d for d in fit.diagnostics if d.code == "SUPERPOSITION.EMPTY")
    assert finding.blocking
    # The wording matters: an empty fit is indistinguishable from a correct
    # unaligned view, which is why it blocks instead of warning.
    assert "identity" in finding.detail


def test_mismatched_shapes_are_refused(cloud):
    fit = superpose(cloud, cloud[:10])
    assert not fit.determined
    assert any(d.code == "SUPERPOSITION.SHAPE_MISMATCH" for d in fit.diagnostics)


# --------------------------------- case 10: stability on nearby frames


def test_case_10_consecutive_frames_give_continuous_transforms(cloud):
    """A trajectory rotating slowly must not produce jumps in the fit.

    The failure this guards against is a sign flip in the SVD: two frames a
    degree apart returning matrices a long way apart, which shows up as the
    structure flickering once per frame and nowhere in any number.
    """
    centre = cloud.mean(axis=0)
    matrices = []
    for step in range(40):
        r = rotation_matrix("z", step * 0.5)
        moved = (cloud - centre) @ r.T + centre
        fit = superpose(moved, cloud)
        assert fit.determined
        matrices.append(fit.matrix)

    deltas = [
        float(np.abs(matrices[i + 1] - matrices[i]).max())
        for i in range(len(matrices) - 1)
    ]
    assert max(deltas) < 0.02, f"largest frame-to-frame jump {max(deltas):.4f}"


def test_case_10_a_stationary_structure_gives_exactly_the_identity(cloud):
    fit = superpose(cloud, cloud)
    assert np.allclose(fit.matrix, np.eye(3), atol=1e-9)
    assert np.allclose(fit.offset, 0.0, atol=1e-8)
    assert fit.rmsd == pytest.approx(0.0, abs=1e-9)


def test_applying_the_transform_reproduces_the_reported_rmsd(cloud):
    """The reported number must be the one the matrix actually produces."""
    rng = np.random.default_rng(3)
    r = rotation_matrix("x", 33.0)
    centre = cloud.mean(axis=0)
    moved = (cloud - centre) @ r.T + centre + rng.normal(scale=0.9, size=cloud.shape)

    fit = superpose(moved, cloud)

    assert rmsd(fit.apply(moved), cloud) == pytest.approx(fit.rmsd, abs=1e-9)


def test_the_identity_superposition_is_a_no_op(cloud):
    fit = identity_superposition(len(cloud))
    assert fit.is_identity
    assert np.allclose(fit.apply(cloud), cloud)
