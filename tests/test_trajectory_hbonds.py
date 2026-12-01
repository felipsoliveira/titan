"""Hydrogen bonds between two groups, frame by frame, on geometry whose answer is known by construction.

Same contract as the other trajectory metrics: arrays in, a `Series` out that says which criterion it used.
"""
from __future__ import annotations

import numpy as np
import pytest

from titan.trajectory.analysis import hbond_series


def frames_of(arrays, box=None):
    return [(i, np.asarray(a, dtype=float), box) for i, a in enumerate(arrays)]


def pair(distance):
    """Atom 0 (O) at the origin, atom 1 (N) `distance` away along x."""
    return [[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]


def test_a_pair_in_range_counts_and_one_out_of_range_does_not():
    series = hbond_series(frames_of([pair(2.9), pair(3.4), pair(3.6), pair(5.0)]),
                          group_a=[0], group_b=[1], polar=[0, 1])
    assert series.values == [1.0, 1.0, 0.0, 0.0]
    assert series.frames == [0, 1, 2, 3]
    assert series.unit == "bonds"
    assert "heavy-atom" in series.method and "no hydrogens" in series.method


def test_only_polar_atoms_take_part():
    series = hbond_series(frames_of([pair(2.9)]), group_a=[0], group_b=[1], polar=[0])
    assert series.values == [0.0]


def test_a_group_against_itself_counts_each_pair_once():
    three = [[0.0, 0.0, 0.0], [2.9, 0.0, 0.0], [0.0, 2.9, 0.0]]
    series = hbond_series(frames_of([three]), group_a=[0, 1, 2], group_b=[0, 1, 2], polar=[0, 1, 2])
    assert series.values == [2.0]          # 0-1 and 0-2; 1-2 is 4.1 A apart


def test_atoms_a_few_bonds_apart_are_not_hydrogen_bonded_whatever_the_distance():
    series = hbond_series(frames_of([pair(2.8)]), group_a=[0], group_b=[1], polar=[0, 1], bonds=[(0, 1)])
    assert series.values == [0.0]
    path = [(0, 5), (5, 6), (6, 1)]          # three bonds apart: still intramolecular geometry
    assert hbond_series(frames_of([pair(2.8)]), group_a=[0], group_b=[1], polar=[0, 1], bonds=path).values == [0.0]
    longer = [(0, 5), (5, 6), (6, 7), (7, 1)]  # four bonds apart: a real interaction
    assert hbond_series(frames_of([pair(2.8)]), group_a=[0], group_b=[1], polar=[0, 1], bonds=longer).values == [1.0]


def test_the_periodic_image_counts():
    box = [20.0, 20.0, 20.0, 90.0, 90.0, 90.0]
    across = [[0.5, 0.0, 0.0], [19.0, 0.0, 0.0]]          # 1.5 A apart through the boundary
    with_box = hbond_series(frames_of([across], box), group_a=[0], group_b=[1], polar=[0, 1])
    without = hbond_series(frames_of([across]), group_a=[0], group_b=[1], polar=[0, 1])
    assert with_box.values == [1.0] and without.values == [0.0]
    assert "minimum-image" in with_box.method


def test_with_hydrogens_the_angle_decides():
    # donor N at the origin with H 1.0 A along +x; acceptor O 2.9 A along +x: a straight D-H...A, 180 degrees.
    straight = [[0.0, 0.0, 0.0], [2.9, 0.0, 0.0], [1.0, 0.0, 0.0]]
    # the same heavy atoms, the H turned away: D-H...A is 0 degrees, not a bond
    away = [[0.0, 0.0, 0.0], [2.9, 0.0, 0.0], [-1.0, 0.0, 0.0]]
    series = hbond_series(frames_of([straight, away]), group_a=[0], group_b=[1], polar=[0, 1], hydrogens={0: [2]})
    assert series.values == [1.0, 0.0]
    assert "D–H···A" in series.method


def test_the_donor_may_be_in_either_group():
    straight = [[0.0, 0.0, 0.0], [2.9, 0.0, 0.0], [1.0, 0.0, 0.0]]
    series = hbond_series(frames_of([straight]), group_a=[1], group_b=[0], polar=[0, 1], hydrogens={0: [2]})
    assert series.values == [1.0]


def test_the_statistics_and_the_limits_are_reported():
    series = hbond_series(frames_of([pair(2.9), pair(2.9), pair(5.0), pair(5.0)]), group_a=[0], group_b=[1], polar=[0, 1])
    assert series.mean == pytest.approx(0.5) and series.maximum == 1.0 and series.minimum == 0.0
    assert any("geometric" in text for text in series.limitations)


def test_no_frames_or_no_atoms_is_refused():
    with pytest.raises(ValueError):
        hbond_series([], group_a=[0], group_b=[1], polar=[0, 1])
    with pytest.raises(ValueError):
        hbond_series(frames_of([pair(2.9)]), group_a=[], group_b=[1], polar=[0, 1])
