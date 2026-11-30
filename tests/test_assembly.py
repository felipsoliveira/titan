"""Recovering how the copies of a subunit were placed.

Every synthetic case here is built by applying a known transform to a known set
of points, so the recovered answer can be compared against the one that was
applied rather than against a previous run.

`test_the_real_assembly` runs it on PfPK2, where the finding is that the
operators are *correct* — an exact D2 — and the clashes come from the subunit
lying across the axes rather than from a bad rotation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import parmed
import pytest

from titan.structure.assembly import (
    assembly_diagnostics,
    axis_and_angle,
    axis_line_point,
    kabsch,
    read_declared_operators,
    recover_assembly,
)

_PF = Path("/home/girias/Documents/Pfpk2")
_ROOT = next(iter(sorted(_PF.glob("*tetra"))), _PF / "not-here")    # the tetramer project, found by its suffix
PFPK2 = _ROOT / "estruturas_iniciais"


def rotation_about(axis, degrees):
    """Rodrigues, so the expected matrix is built independently of the module."""
    axis = np.asarray(axis, dtype="f8")
    axis = axis / np.linalg.norm(axis)
    theta = math.radians(degrees)
    cross = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0],
    ])
    return (
        np.eye(3) * math.cos(theta)
        + math.sin(theta) * cross
        + (1 - math.cos(theta)) * np.outer(axis, axis)
    )


def chain_structure(chains: dict[str, np.ndarray]):
    """One CA per residue, in the named chains."""
    structure = parmed.Structure()
    for chain, positions in chains.items():
        for number, position in enumerate(positions, start=1):
            atom = parmed.Atom(name="CA", atomic_number=6)
            atom.xx, atom.xy, atom.xz = position
            structure.add_atom(atom, "ALA", number, chain=chain)
    return structure


BLOB = np.array([
    [10.0, 1.0, 2.0], [12.0, 3.0, -1.0], [9.0, -2.0, 4.0],
    [14.0, 0.5, 1.5], [11.0, 5.0, 0.0], [13.0, -3.0, 2.5],
])


# ------------------------------------------------------------------- kabsch


def test_kabsch_recovers_a_known_rotation_and_translation():
    rotation = rotation_about([0, 0, 1], 47.0)
    shift = np.array([3.0, -4.0, 5.0])
    moved = BLOB @ rotation.T + shift

    recovered_r, recovered_t = kabsch(BLOB, moved)
    assert np.allclose(recovered_r, rotation, atol=1e-9)
    assert np.allclose(recovered_t, shift, atol=1e-9)


def test_kabsch_never_returns_a_reflection():
    """A mirror image is not a rotation, and fitting one silently is a wrong
    subunit rather than a large rmsd."""
    mirrored = BLOB * np.array([1.0, 1.0, -1.0])
    rotation, _ = kabsch(BLOB, mirrored)
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=1e-9)


# --------------------------------------------------------------- axis/angle


@pytest.mark.parametrize("degrees", [0.0, 30.0, 90.0, 120.0, 179.0, 180.0])
def test_the_angle_is_recovered(degrees):
    rotation = rotation_about([1, 2, 3], degrees)
    _, recovered = axis_and_angle(rotation)
    assert recovered == pytest.approx(degrees, abs=1e-6)


def test_the_axis_is_recovered_including_at_180_degrees():
    """At 180 degrees the antisymmetric part vanishes; the axis must still come
    out, because a two-fold is the commonest operator there is."""
    for degrees in (37.0, 180.0):
        axis = np.array([1.0, -2.0, 0.5])
        axis /= np.linalg.norm(axis)
        recovered, _ = axis_and_angle(rotation_about(axis, degrees))
        assert abs(abs(float(np.dot(recovered, axis))) - 1.0) < 1e-6


def test_a_pure_rotation_about_a_line_has_no_screw():
    axis = np.array([0.0, 0.0, 1.0])
    point = np.array([7.0, -3.0, 0.0])
    rotation = rotation_about(axis, 180.0)
    translation = point - rotation @ point   # rotation about the line through `point`

    recovered_axis, angle = axis_and_angle(rotation)
    recovered_point, screw = axis_line_point(rotation, translation, recovered_axis)

    assert angle == pytest.approx(180.0)
    assert screw == pytest.approx(0.0, abs=1e-9)
    # The point is only determined up to a slide along the axis.
    assert recovered_point[0] == pytest.approx(point[0], abs=1e-9)
    assert recovered_point[1] == pytest.approx(point[1], abs=1e-9)


def test_a_screw_operation_reports_its_translation():
    """A closed point group forbids this; a helix is made of it."""
    axis = np.array([0.0, 0.0, 1.0])
    rotation = rotation_about(axis, 180.0)
    translation = np.array([0.0, 0.0, 4.5])
    _, screw = axis_line_point(rotation, translation, axis)
    assert screw == pytest.approx(4.5)


# ------------------------------------------------------------------ recover


def test_a_built_d2_assembly_is_recovered_exactly():
    """Three perpendicular two-folds, applied and then recovered."""
    subunit = BLOB + np.array([20.0, 20.0, 20.0])
    chains = {"A": subunit}
    for name, axis in (("B", [0, 0, 1]), ("C", [1, 0, 0]), ("D", [0, 1, 0])):
        rotation = rotation_about(axis, 180.0)
        chains[name] = subunit @ rotation.T

    report = recover_assembly(chain_structure(chains))
    assert report.reference_chain == "A"
    assert [t.target_chain for t in report.transforms] == ["B", "C", "D"]

    for transform in report.transforms:
        assert transform.nearest_fold() == 2
        assert transform.angle_degrees == pytest.approx(180.0, abs=1e-4)
        assert transform.determinant == pytest.approx(1.0, abs=1e-9)
        assert transform.orthogonality_error < 1e-9
        assert transform.rmsd_angstrom < 1e-6
        assert abs(transform.screw_translation_angstrom) < 1e-6
        assert transform.proper

    axes = [np.array(t.axis) for t in report.transforms]
    for i in range(3):
        for j in range(i + 1, 3):
            angle = math.degrees(math.acos(abs(float(np.dot(axes[i], axes[j])))))
            assert angle == pytest.approx(90.0, abs=1e-4)


def test_a_three_fold_is_named_as_one():
    subunit = BLOB + np.array([25.0, 0.0, 0.0])
    chains = {"A": subunit}
    for name, degrees in (("B", 120.0), ("C", 240.0)):
        chains[name] = subunit @ rotation_about([0, 0, 1], degrees).T
    report = recover_assembly(chain_structure(chains))
    assert {t.nearest_fold() for t in report.transforms} == {3}


def test_a_screw_placement_is_reported_as_a_finding():
    subunit = BLOB + np.array([25.0, 0.0, 0.0])
    rotation = rotation_about([0, 0, 1], 180.0)
    chains = {"A": subunit, "B": subunit @ rotation.T + np.array([0.0, 0.0, 6.0])}

    report = recover_assembly(chain_structure(chains))
    assert report.transforms[0].screw_translation_angstrom == pytest.approx(6.0, abs=1e-6)

    codes = {d.code for d in assembly_diagnostics(report)}
    assert "ASSEMBLY.SCREW_COMPONENT" in codes


def test_chains_that_are_not_copies_show_it_in_the_fit():
    """A poor rmsd means the transform is an approximation, not the operator."""
    chains = {"A": BLOB, "B": BLOB + np.random.default_rng(0).normal(0, 1.5, BLOB.shape)}
    report = recover_assembly(chain_structure(chains))
    assert report.transforms[0].rmsd_angstrom > 0.5


def test_a_file_with_no_declared_operators_says_so(tmp_path):
    target = tmp_path / "plain.pdb"
    target.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000\nEND\n")
    assert read_declared_operators(target) == []

    report = recover_assembly(chain_structure({"A": BLOB, "B": BLOB + 30.0}))
    codes = {d.code for d in assembly_diagnostics(report)}
    assert "ASSEMBLY.NO_DECLARED_OPERATORS" in codes


def test_declared_biomt_operators_are_read(tmp_path):
    target = tmp_path / "biomt.pdb"
    target.write_text(
        "REMARK 350   BIOMT1   1  1.000000  0.000000  0.000000        0.00000\n"
        "REMARK 350   BIOMT2   1  0.000000  1.000000  0.000000        0.00000\n"
        "REMARK 350   BIOMT3   1  0.000000  0.000000  1.000000        0.00000\n"
        "REMARK 350   BIOMT1   2 -1.000000  0.000000  0.000000        0.00000\n"
        "REMARK 350   BIOMT2   2  0.000000 -1.000000  0.000000        0.00000\n"
        "REMARK 350   BIOMT3   2  0.000000  0.000000  1.000000       12.50000\n"
        "END\n"
    )
    operators = read_declared_operators(target)
    assert len(operators) == 2
    assert np.allclose(operators[0][:, :3], np.eye(3))
    assert operators[1][2, 3] == pytest.approx(12.5)


# ------------------------------------------------------------ the real system


@pytest.mark.skipif(
    not (PFPK2 / "tetraholo_noconect.pdb").is_file(), reason="PfPK2 not present"
)
def test_the_real_assembly():
    """PfPK2's tetramer: the operators are right and the placement is not.

    Three exact two-folds on mutually perpendicular axes — a textbook D2 — with
    determinants of +1 to nine decimals and no screw component. The clashes are
    therefore not caused by a bad rotation. They are caused by the subunit lying
    across the axes: ARG 496 CZ is 0.30 A from one of them, so its own symmetry
    image is 0.60 A away, and no operator can separate an atom from itself.
    """
    structure = parmed.load_file(str(PFPK2 / "tetraholo_noconect.pdb"))
    report = recover_assembly(structure)

    assert report.reference_chain == "A"
    assert len(report.transforms) == 3

    for transform in report.transforms:
        assert transform.nearest_fold() == 2, transform.describe()
        assert transform.determinant == pytest.approx(1.0, abs=1e-6)
        assert transform.orthogonality_error < 1e-9
        assert transform.rmsd_angstrom < 0.01          # exact copies
        assert abs(transform.screw_translation_angstrom) < 0.1

    axes = [np.array(t.axis) for t in report.transforms]
    for i in range(3):
        for j in range(i + 1, 3):
            angle = math.degrees(math.acos(abs(float(np.dot(axes[i], axes[j])))))
            assert angle == pytest.approx(90.0, abs=0.1)

    # No operator is at fault, so nothing about the operators is an error.
    severities = {d.severity for d in assembly_diagnostics(report)}
    assert "error" not in severities

    # The subunit lies across its own symmetry axes. That, and not the
    # rotation, is what generates the interpenetration.
    positions = np.array([
        structure.coordinates[atom.idx]
        for residue in structure.residues
        if (residue.chain or "").strip() == "A"
        for atom in residue.atoms
    ])
    closest = []
    for transform in report.transforms:
        axis = np.array(transform.axis)
        point = np.array(transform.axis_point)
        closest.append(
            float(np.linalg.norm(np.cross(positions - point, axis), axis=1).min())
        )
    assert min(closest) < 0.5    # an atom essentially on the axis
    assert 2 * min(closest) < 1.0  # so its own image is under an angstrom away
