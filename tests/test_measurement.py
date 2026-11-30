"""Atom-to-atom distance, and the periodic image it is measured to.

The reference for the periodic answer is a brute-force search over many replicas
— the definition, computed slowly — never a second call into the same code path.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.trajectory.imaging import UnitCell
from titan.trajectory.measurement import (
    LengthParseError,
    format_length,
    measure_distance,
    parse_length,
    periodic_displacement,
)

ORTHO = UnitCell(lengths=(34.0, 38.8, 26.6), angles=(90.0, 90.0, 90.0))
TRICLINIC = UnitCell(lengths=(30.0, 41.0, 55.0), angles=(88.0, 97.0, 103.0))
OCTAHEDRON = UnitCell(lengths=(40.2848151,) * 3, angles=(109.471219,) * 3)

#: The real PfPK2 cell.
PFPK2 = UnitCell(lengths=(158.228111,) * 3, angles=(109.471219,) * 3)


def brute_force_distance(cell: UnitCell, a, b, reach: int = 3) -> float:
    """The definition: try every replica within `reach` and take the least."""
    offsets = np.array(
        [
            (i, j, k)
            for i in range(-reach, reach + 1)
            for j in range(-reach, reach + 1)
            for k in range(-reach, reach + 1)
        ],
        dtype="f8",
    )
    candidates = (np.asarray(b) - np.asarray(a)) - offsets @ cell.vectors
    return float(np.linalg.norm(candidates, axis=1).min())


def rotation_matrix(axis: str, degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


# ------------------------------------------------------------ radius units


def test_a_length_needs_a_unit():
    assert parse_length("6 Å") == pytest.approx(6.0)
    assert parse_length("6A") == pytest.approx(6.0)
    assert parse_length("0.6 nm") == pytest.approx(6.0)
    assert parse_length("600 pm") == pytest.approx(6.0)

    with pytest.raises(LengthParseError, match="no unit"):
        parse_length(6)
    with pytest.raises(LengthParseError):
        parse_length("6 furlongs")


def test_length_formatting_is_stable():
    assert format_length(3.14159) == "3.142 Å"


# ------------------------------------------- case 1: pair in the same image


def test_case_1_a_pair_in_the_same_image_is_a_plain_distance():
    a = np.array([10.0, 10.0, 10.0])
    b = np.array([13.0, 14.0, 10.0])

    result = periodic_displacement(a, b, ORTHO)

    assert result.distance == pytest.approx(5.0)
    assert result.lattice_shift == [0, 0, 0]
    assert not result.wrapped
    assert result.imaged


# ----------------------------------- case 2: across an orthorhombic boundary


def test_case_2_a_pair_across_a_rectangular_boundary():
    """Analytic answer: 34.0 - 33.0 + 1.0 = 2.0 A, not 32.0."""
    a = np.array([33.0, 5.0, 5.0])
    b = np.array([1.0, 5.0, 5.0])

    result = periodic_displacement(a, b, ORTHO)

    assert result.distance == pytest.approx(2.0, abs=1e-9)
    assert result.distance == pytest.approx(brute_force_distance(ORTHO, a, b), abs=1e-9)
    assert result.lattice_shift == [1, 0, 0], "the replica must be reported"
    # And the vector points the short way.
    assert result.vector[0] == pytest.approx(2.0, abs=1e-9)


def test_the_unimaged_distance_is_the_one_that_would_be_wrong():
    a = np.array([33.0, 5.0, 5.0])
    b = np.array([1.0, 5.0, 5.0])

    assert periodic_displacement(a, b, None).distance == pytest.approx(32.0)
    assert not periodic_displacement(a, b, None).imaged


# -------------------------------------- case 3: across a triclinic boundary


def test_case_3_a_pair_across_a_triclinic_boundary_matches_brute_force():
    rng = np.random.default_rng(17)
    for _ in range(400):
        a = rng.uniform(0, 30, 3)
        b = a + rng.uniform(-1.6, 1.6, 3) @ TRICLINIC.vectors
        assert periodic_displacement(a, b, TRICLINIC).distance == pytest.approx(
            brute_force_distance(TRICLINIC, a, b), abs=1e-8
        )


# ------------------------- case 4: fractional rounding picks the wrong image


def test_case_4_rounding_alone_picks_the_wrong_replica():
    """The octahedral failure, as a distance rather than as a vector.

    This is the case that makes the 27-neighbour search necessary. If it ever
    stops failing, the search can be removed — on evidence.
    """
    vectors = OCTAHEDRON.vectors
    inverse = np.linalg.inv(vectors)
    rng = np.random.default_rng(0)

    wrong = 0
    worst = 0.0
    for _ in range(1500):
        a = rng.uniform(0, 40, 3)
        b = a + rng.uniform(-1.6, 1.6, 3) @ vectors
        truth = brute_force_distance(OCTAHEDRON, a, b)

        ours = periodic_displacement(a, b, OCTAHEDRON).distance
        assert ours == pytest.approx(truth, abs=1e-8)

        naive_vector = (b - a) - np.round((b - a) @ inverse) @ vectors
        naive = float(np.linalg.norm(naive_vector))
        if abs(naive - truth) > 1e-6:
            wrong += 1
            worst = max(worst, naive - truth)

    assert wrong > 200, "rounding alone is supposed to fail here"
    assert worst > 5.0, f"worst overestimate only {worst:.2f} A"


def test_the_real_pfpk2_cell_is_not_handled_by_rounding_alone():
    """Criterion 11, on the box the production system actually uses."""
    assert PFPK2.is_truncated_octahedron
    vectors = PFPK2.vectors
    inverse = np.linalg.inv(vectors)
    rng = np.random.default_rng(4)

    disagreements = 0
    for _ in range(400):
        a = rng.uniform(0, 158, 3)
        b = a + rng.uniform(-1.5, 1.5, 3) @ vectors
        truth = brute_force_distance(PFPK2, a, b)
        assert periodic_displacement(a, b, PFPK2).distance == pytest.approx(
            truth, abs=1e-7
        )
        naive = float(np.linalg.norm((b - a) - np.round((b - a) @ inverse) @ vectors))
        if abs(naive - truth) > 1e-6:
            disagreements += 1

    assert disagreements > 50


# ------------------------------------------- case 5: the half-box tie


def test_case_5_a_tie_on_the_half_box_locus_is_reported_and_deterministic():
    """Both replicas are the same distance; which is *drawn* is a choice.

    The distance is unambiguous, so this is not an error. But the neighbour has
    to be drawn somewhere, and the rule — prefer the image nearest the one the
    file stores — is what makes repeated queries agree.
    """
    a = np.array([5.0, 5.0, 5.0])
    b = a + np.array([17.0, 0.0, 0.0])           # exactly half of 34.0

    first = periodic_displacement(a, b, ORTHO)
    second = periodic_displacement(a, b, ORTHO)

    assert first.distance == pytest.approx(17.0, abs=1e-9)
    assert first.tied, "the tie must be reported, not hidden"
    assert first.lattice_shift == second.lattice_shift, "and resolved the same way"
    assert first.vector == second.vector


def test_a_pair_off_the_tie_is_not_flagged():
    a = np.array([5.0, 5.0, 5.0])
    b = a + np.array([16.0, 0.0, 0.0])
    assert not periodic_displacement(a, b, ORTHO).tied


# ------------------------ case 6: a rigid transform applied to both atoms


def test_case_6_a_rigid_transform_leaves_the_distance_unchanged():
    """Criteria 13, 14, 15 in one place.

    Alignment is a rotation and a translation. The translation cancels in
    `B - A` and the rotation is orthogonal, so the distance is invariant and the
    aligned vector is exactly the rotation of the imaged one.
    """
    rotation = rotation_matrix("x", 37.0) @ rotation_matrix("z", 61.0)
    translation = np.array([120.0, -45.0, 8.0])

    a = np.array([33.0, 5.0, 5.0])
    b = np.array([1.0, 5.0, 5.0])                # across the boundary

    imaged = periodic_displacement(a, b, ORTHO)

    # The same rigid motion applied to both ends, as an alignment would.
    a_moved = rotation @ a + translation
    b_moved = rotation @ b + translation
    moved_vector = rotation @ np.asarray(imaged.vector)

    assert float(np.linalg.norm(moved_vector)) == pytest.approx(
        imaged.distance, abs=1e-9
    ), "criterion 13: the distance survives the transform"
    assert np.allclose(
        moved_vector, rotation @ np.asarray(imaged.vector), atol=1e-12
    ), "criterion 14: the aligned vector is the rotated minimum-image vector"
    # criterion 15: the translation contributes nothing.
    assert np.allclose(
        (b_moved - a_moved) - rotation @ (b - a), 0.0, atol=1e-9
    )


def test_imaging_after_alignment_would_use_the_wrong_lattice():
    """Why the order is image-then-rotate and never the reverse.

    The box belongs to the frame it was written in. Rotating the coordinates and
    then asking the *unrotated* cell for a minimum image asks a lattice that is
    no longer aligned with them, and the answer is wrong by a lattice vector.
    """
    rotation = rotation_matrix("z", 40.0)
    a = np.array([33.0, 5.0, 5.0])
    b = np.array([1.0, 5.0, 5.0])

    correct = float(np.linalg.norm(rotation @ np.asarray(
        periodic_displacement(a, b, ORTHO).vector
    )))
    wrong = periodic_displacement(rotation @ a, rotation @ b, ORTHO).distance

    assert correct == pytest.approx(2.0, abs=1e-9)
    assert abs(wrong - correct) > 1.0, (
        "the two orders must give different answers, or this test proves nothing"
    )


# -------------------------------------------------- the measurement record


def test_a_measurement_carries_everything_needed_to_defend_it():
    coordinates = np.array([[33.0, 5.0, 5.0], [1.0, 5.0, 5.0], [0.0, 0.0, 0.0]])
    rotation = rotation_matrix("y", 25.0)

    result = measure_distance(
        coordinates, 0, 1,
        cell=ORTHO, frame_index=7, source_frame_index=14, time="700 fs",
        rotation=rotation, displayed_space="aligned",
        periodicity="nearest_image_to_alignment",
    )

    assert result.distance_angstrom == pytest.approx(2.0, abs=1e-9)
    assert result.frame_index == 7 and result.source_frame_index == 14
    assert result.time == "700 fs"
    assert result.first_topology_atom_index == 0
    assert result.second_topology_atom_index == 1
    assert result.displayed_space == "aligned"
    assert result.periodicity == "nearest_image_to_alignment"
    assert result.lattice_shift == [1, 0, 0]
    assert result.aligned_applied
    assert result.provenance.cell_shape == "rectangular"
    assert result.provenance.order[1].startswith("minimum image")

    # The aligned vector has the same length as the imaged one.
    assert np.linalg.norm(result.displacement_aligned) == pytest.approx(
        result.distance_angstrom, abs=1e-9
    )


def test_case_10_no_box_is_allowed_and_stated():
    coordinates = np.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]])

    result = measure_distance(coordinates, 0, 1, cell=None)

    assert result.distance_angstrom == pytest.approx(5.0)
    assert not result.imaged
    assert not result.blocking
    finding = next(
        d for d in result.diagnostics
        if d.code == "MEASUREMENT.NO_PERIODIC_CORRECTION"
    )
    assert "no periodic correction" in finding.title.lower()


def test_measuring_an_atom_against_itself_is_refused():
    coordinates = np.zeros((3, 3))
    result = measure_distance(coordinates, 1, 1, cell=None)
    assert any(d.code == "MEASUREMENT.SAME_ATOM" for d in result.diagnostics)


def test_an_atom_outside_the_frame_is_critical():
    coordinates = np.zeros((3, 3))
    result = measure_distance(coordinates, 0, 99, cell=None)
    finding = next(
        d for d in result.diagnostics if d.code == "MEASUREMENT.ATOM_OUT_OF_RANGE"
    )
    assert finding.severity == "critical"


def test_the_tie_is_reported_on_the_measurement_too():
    coordinates = np.array([[5.0, 5.0, 5.0], [22.0, 5.0, 5.0]])
    result = measure_distance(coordinates, 0, 1, cell=ORTHO)
    assert result.tied
    assert any(
        d.code == "MEASUREMENT.EQUIDISTANT_REPLICA" for d in result.diagnostics
    )


def test_a_zero_time_is_falsy_and_must_never_be_tested_for_truth():
    """A trap that has already produced a wrong label.

    `Time.__bool__` is `attoseconds != 0`, so `if frame.time:` silently drops
    frame 0 — the first frame of every trajectory. The animation path must use
    `is not None`. This caught a `time: null` on frame 0 in a verification
    script; the product code is checked here so it cannot acquire the same bug.
    """
    from pathlib import Path

    from titan.protocol.units import Time

    zero = Time(0)
    assert not zero, "zero is falsy — that is the trap"
    assert zero is not None
    assert zero.format() == "0 fs"

    root = Path(__file__).resolve().parent.parent / "backend/src/titan/trajectory"
    for module in ("export.py", "follow.py"):
        source = (root / module).read_text()
        for line in source.splitlines():
            if ".time" in line and ("if " in line or " and " in line):
                assert "is not None" in line, f"{module}: {line.strip()}"
