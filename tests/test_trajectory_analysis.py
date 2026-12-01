"""Trajectory metrics (RMSD, RMSF, radius of gyration, group distance) on geometry whose answer is known.

Nothing here reads a file: the module takes frames as arrays, so every number below is a statement about
the code, derived by hand from how the coordinates were built.
"""
from __future__ import annotations

import numpy as np
import pytest

from titan.trajectory.analysis import (
    distance_series,
    radius_of_gyration,
    rmsd_series,
    rmsf,
)

rng = np.random.default_rng(7)


def rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rigid(coords: np.ndarray, angle: float, shift) -> np.ndarray:
    return coords @ rotation_z(angle).T + np.asarray(shift, dtype=float)


def frames_of(arrays, box=None):
    return [(i, a, box) for i, a in enumerate(arrays)]


# ------------------------------------------------------------------------------------ RMSD


def test_a_rigidly_moved_copy_has_zero_rmsd_once_fitted():
    base = rng.normal(size=(30, 3)) * 5
    moved = [rigid(base, a, (a * 3, -a, 2 * a)) for a in (0.0, 0.4, 1.1, 2.5)]
    series = rmsd_series(frames_of(moved), fit_atoms=range(30), measure_atoms=range(30))
    assert series.values == pytest.approx([0.0] * 4, abs=1e-6)
    assert series.frames == [0, 1, 2, 3]


def test_without_fitting_the_same_motion_is_a_large_rmsd():
    base = rng.normal(size=(30, 3)) * 5
    moved = [rigid(base, a, (a * 3, -a, 2 * a)) for a in (0.0, 1.1)]
    series = rmsd_series(frames_of(moved), fit_atoms=range(30), measure_atoms=range(30), fit=False)
    assert series.values[0] == pytest.approx(0.0, abs=1e-9)
    assert series.values[1] > 3.0


def test_measured_atoms_that_move_relative_to_the_fitted_ones_give_the_known_rmsd():
    # 12 atoms define the frame and move rigidly; 4 "loop" atoms are displaced by exactly 2 A along x.
    core = rng.normal(size=(12, 3)) * 6
    loop = rng.normal(size=(4, 3)) * 6
    f0 = np.vstack([core, loop])
    loop_moved = loop + np.array([2.0, 0.0, 0.0])
    f1 = rigid(np.vstack([core, loop_moved]), 0.9, (5.0, 1.0, -3.0))
    series = rmsd_series(frames_of([f0, f1]), fit_atoms=range(12), measure_atoms=range(12, 16))
    assert series.values[0] == pytest.approx(0.0, abs=1e-9)
    assert series.values[1] == pytest.approx(2.0, abs=1e-6)       # every loop atom is 2 A away -> RMSD 2


def test_rmsd_is_against_the_first_sampled_frame_unless_a_reference_is_given():
    base = rng.normal(size=(20, 3)) * 4
    shifted = base.copy(); shifted[:, 0] += 1.0                     # a pure translation, removed by the fit
    bent = base.copy(); bent[5:, 1] += 3.0                          # a real change
    series = rmsd_series(frames_of([base, shifted, bent]), fit_atoms=range(20), measure_atoms=range(20))
    assert series.values[1] == pytest.approx(0.0, abs=1e-6)
    assert series.values[2] > 0.5
    against_bent = rmsd_series(frames_of([base, bent]), fit_atoms=range(20), measure_atoms=range(20),
                               reference=bent)
    assert against_bent.values[1] == pytest.approx(0.0, abs=1e-9)
    assert against_bent.values[0] == pytest.approx(series.values[2], abs=1e-6)


def test_series_statistics_describe_the_values():
    base = rng.normal(size=(10, 3)) * 3
    arrays = [base, base + np.array([[0.0, 0.0, 0.0]] * 9 + [[1.0, 0.0, 0.0]]),
              base + np.array([[0.0, 0.0, 0.0]] * 9 + [[2.0, 0.0, 0.0]])]
    series = rmsd_series(frames_of(arrays), fit_atoms=range(10), measure_atoms=range(10), fit=False)
    # one atom of ten displaced by 0, 1, 2 A: RMSD = d / sqrt(10)
    assert series.values == pytest.approx([0.0, 1 / np.sqrt(10), 2 / np.sqrt(10)], abs=1e-9)
    assert series.minimum == pytest.approx(0.0, abs=1e-9)
    assert series.maximum == pytest.approx(2 / np.sqrt(10), abs=1e-9)
    assert series.mean == pytest.approx(np.mean(series.values), abs=1e-3)
    assert "first" in series.method and "Å" in series.unit


def test_rmsd_refuses_what_it_cannot_do_honestly():
    base = rng.normal(size=(10, 3))
    with pytest.raises(ValueError, match="no atoms"):
        rmsd_series(frames_of([base]), fit_atoms=[], measure_atoms=range(10))
    with pytest.raises(ValueError, match="no frames"):
        rmsd_series([], fit_atoms=range(10), measure_atoms=range(10))
    with pytest.raises(ValueError, match="disagree"):
        rmsd_series(frames_of([base]), fit_atoms=range(10), measure_atoms=[3, 99])
    line = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])   # collinear: the rotation is undetermined
    with pytest.raises(ValueError, match="rotation"):
        rmsd_series(frames_of([line, line]), fit_atoms=range(4), measure_atoms=range(4))


# ------------------------------------------------------------------------------------ RMSF


def test_rmsf_of_a_two_state_atom_is_its_amplitude_and_a_still_atom_is_zero():
    base = rng.normal(size=(15, 3)) * 5
    left, right = base.copy(), base.copy()
    left[7, 0] -= 1.5
    right[7, 0] += 1.5                                              # atom 7 swings +-1.5 A about its mean
    arrays = [left, right, left, right, left, right]
    result = rmsf(frames_of(arrays), atoms=range(15), fit_atoms=[i for i in range(15) if i != 7])
    assert result.values[7] == pytest.approx(1.5, abs=1e-6)
    still = [v for i, v in enumerate(result.values) if i != 7]
    assert still == pytest.approx([0.0] * 14, abs=1e-6)
    assert result.atoms == list(range(15))
    assert result.maximum == pytest.approx(1.5, abs=1e-6)


def test_rmsf_ignores_rigid_body_motion_of_the_whole_molecule():
    base = rng.normal(size=(15, 3)) * 5
    arrays = [rigid(base, a, (a, 2 * a, 0.0)) for a in (0.0, 0.7, 1.9, 3.0)]
    result = rmsf(frames_of(arrays), atoms=range(15), fit_atoms=range(15))
    assert max(result.values) == pytest.approx(0.0, abs=1e-6)


# --------------------------------------------------------------------------- radius of gyration


def test_radius_of_gyration_of_two_points_is_half_their_separation():
    arrays = [np.array([[-2.0, 0, 0], [2.0, 0, 0]]), np.array([[-3.0, 0, 0], [3.0, 0, 0]])]
    series = radius_of_gyration(frames_of(arrays), atoms=[0, 1])
    assert series.values == pytest.approx([2.0, 3.0])


def test_mass_weighting_moves_the_centre_and_changes_the_radius():
    arrays = [np.array([[0.0, 0, 0], [3.0, 0, 0]])]
    plain = radius_of_gyration(frames_of(arrays), atoms=[0, 1])
    heavy_end = radius_of_gyration(frames_of(arrays), atoms=[0, 1], masses=[3.0, 1.0])
    assert plain.values[0] == pytest.approx(1.5)
    # centre of mass at x = 0.75; Rg^2 = (3*0.75^2 + 1*2.25^2) / 4 = 1.6875
    assert heavy_end.values[0] == pytest.approx(np.sqrt(1.6875))
    assert "mass" in heavy_end.method and "mass" not in plain.method.replace("geometric", "")


def test_rg_is_unchanged_by_rotation_and_translation():
    base = rng.normal(size=(25, 3)) * 4
    arrays = [rigid(base, a, (a * 9, 4, -a)) for a in (0.0, 1.0, 2.0)]
    series = radius_of_gyration(frames_of(arrays), atoms=range(25))
    assert series.values == pytest.approx([series.values[0]] * 3, abs=1e-9)


# ------------------------------------------------------------------------------ group distance


def test_distance_between_group_centres_follows_a_known_approach():
    a = np.array([[0.0, 0, 0], [2.0, 0, 0]])                         # centre at x = 1
    arrays = [np.vstack([a, [[11.0, 0, 0]]]), np.vstack([a, [[6.0, 0, 0]]]), np.vstack([a, [[3.0, 0, 0]]])]
    series = distance_series(frames_of(arrays), group_a=[0, 1], group_b=[2])
    assert series.values == pytest.approx([10.0, 5.0, 2.0])
    assert series.values[0] > series.values[-1]


def test_the_periodic_box_makes_the_short_way_round_the_distance():
    box = [10.0, 10.0, 10.0, 90.0, 90.0, 90.0]
    arrays = [np.array([[0.5, 5.0, 5.0], [9.5, 5.0, 5.0]])]          # 9 A apart in the box, 1 A through the wall
    wrapped = distance_series(frames_of(arrays, box), group_a=[0], group_b=[1])
    raw = distance_series(frames_of(arrays, None), group_a=[0], group_b=[1])
    assert wrapped.values[0] == pytest.approx(1.0, abs=1e-6)
    assert raw.values[0] == pytest.approx(9.0, abs=1e-6)
    assert "minimum-image" in wrapped.method and "no periodic box" in raw.method


def test_every_series_names_its_definition_and_limits():
    base = rng.normal(size=(10, 3))
    for series in (
        rmsd_series(frames_of([base, base + 0.1]), fit_atoms=range(10), measure_atoms=range(10)),
        radius_of_gyration(frames_of([base]), atoms=range(10)),
        distance_series(frames_of([base]), group_a=[0], group_b=[1]),
    ):
        assert series.method and series.limitations and series.unit
        assert series.sampled == len(series.values) == len(series.frames)
