"""The superposition, checked against cpptraj itself.

scipy is an independent implementation of the Kabsch problem. cpptraj is the
independent implementation that *matters*: it is the program whose output the
user will compare this against, it is written in another language by other
people, and it is where the rotation-matrix convention comes from.

`rmsd ... savematrices` writes the fit matrix per frame. This file asserts that
TITAN produces the same nine numbers, and that they are applied the same
way. The convention was established by exactly this measurement — a frame
rotated by a known matrix, cpptraj asked for its fit, and the two candidate
readings compared: 1e-6 A one way, 5.9 A the other.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.trajectory.superposition import superpose

pytestmark = [pytest.mark.toolkit, pytest.mark.slow]


def rotation_matrix(axis: str, degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


#: A rotation with no symmetry, so a transposed reading cannot pass by accident.
APPLIED_ROTATION = rotation_matrix("x", 17.0) @ rotation_matrix("z", 30.0)
APPLIED_SHIFT = np.array([3.0, -5.0, 11.0])


@pytest.fixture(scope="module")
def cpptraj_case(installation, tmp_path_factory):
    """A peptide, and a trajectory whose second frame is a known rigid motion."""
    import numpy as np
    from parmed.amber import NetCDFTraj

    from titan.adapters.execution.runner import ToolRunner

    if "cpptraj" not in installation.tools:
        pytest.skip("cpptraj is not available in this installation")

    workdir = tmp_path_factory.mktemp("cpptraj_fit")
    (workdir / "mk.in").write_text(
        "source leaprc.protein.ff19SB\n"
        "pep = sequence { ACE ALA GLY ALA VAL ALA NME }\n"
        "saveamberparm pep sys.prmtop sys.inpcrd\n"
        "quit\n"
    )
    runner = ToolRunner(installation=installation)
    runner.run_sync("tleap", ["-f", "mk.in"], cwd=workdir, timeout=300)
    assert (workdir / "sys.prmtop").is_file(), "tleap produced no topology"

    import parmed

    structure = parmed.load_file(
        str(workdir / "sys.prmtop"), xyz=str(workdir / "sys.inpcrd")
    )
    reference = np.asarray(structure.coordinates, dtype="f8")
    centre = reference.mean(axis=0)
    moved = (reference - centre) @ APPLIED_ROTATION.T + centre + APPLIED_SHIFT

    handle = NetCDFTraj.open_new(
        str(workdir / "fit.nc"), len(reference), False, title="fit"
    )
    handle.add_coordinates(reference)
    handle.add_coordinates(moved)
    handle.close()

    (workdir / "fit.in").write_text(
        "parm sys.prmtop\n"
        "trajin fit.nc\n"
        "reference fit.nc 1 [ref]\n"
        "rmsd R1 @CA,C,N,O ref [ref] out rms.dat savematrices matricesout mat.dat\n"
        "go\nquit\n"
    )
    runner.run_sync("cpptraj", ["-i", "fit.in"], cwd=workdir, timeout=300)
    assert (workdir / "mat.dat").is_file(), "cpptraj wrote no matrices"

    matrices = np.loadtxt(workdir / "mat.dat", skiprows=1)
    rms = np.loadtxt(workdir / "rms.dat", skiprows=1)

    backbone = [
        atom.idx for atom in structure.atoms if atom.name in ("CA", "C", "N", "O")
    ]
    return {
        "reference": reference,
        "moved": moved,
        "backbone": backbone,
        "cpptraj_matrix": matrices[1][1:].reshape(3, 3),
        "cpptraj_rmsd": float(rms[1][1]),
    }


def test_the_matrix_matches_cpptraj(cpptraj_case):
    """Nine numbers, from two unrelated implementations."""
    backbone = cpptraj_case["backbone"]
    fit = superpose(
        cpptraj_case["moved"][backbone], cpptraj_case["reference"][backbone]
    )

    assert fit.determined
    assert np.allclose(fit.matrix, cpptraj_case["cpptraj_matrix"], atol=1e-6), (
        f"\nours:\n{fit.matrix}\ncpptraj:\n{cpptraj_case['cpptraj_matrix']}"
    )


def test_cpptraj_stores_the_matrix_row_major_for_column_vectors(cpptraj_case):
    """The measurement the convention rests on, kept as a test.

    cpptraj's saved matrix is the transpose of the rotation that was *applied*,
    because it is the rotation that undoes it. Read row-major and applied to
    column vectors it reproduces the reference; applied to row vectors it does
    not, and the difference is metres apart in angstrom terms.
    """
    matrix = cpptraj_case["cpptraj_matrix"]
    backbone = cpptraj_case["backbone"]
    reference = cpptraj_case["reference"][backbone]
    moved = cpptraj_case["moved"][backbone]

    assert np.allclose(matrix, APPLIED_ROTATION.T, atol=1e-6)

    centre_moved = moved.mean(axis=0)
    centre_reference = reference.mean(axis=0)
    column = (moved - centre_moved) @ matrix.T + centre_reference
    row = (moved - centre_moved) @ matrix + centre_reference

    column_error = np.sqrt(((column - reference) ** 2).sum(axis=1).mean())
    row_error = np.sqrt(((row - reference) ** 2).sum(axis=1).mean())

    assert column_error < 1e-4
    assert row_error > 1.0, "the two readings must be distinguishable"


def test_the_rmsd_matches_cpptraj(cpptraj_case):
    backbone = cpptraj_case["backbone"]
    fit = superpose(
        cpptraj_case["moved"][backbone], cpptraj_case["reference"][backbone]
    )
    assert fit.rmsd == pytest.approx(cpptraj_case["cpptraj_rmsd"], abs=1e-4)


def test_applying_our_transform_reproduces_the_reference(cpptraj_case):
    """The end-to-end claim: a rigid motion is undone exactly."""
    backbone = cpptraj_case["backbone"]
    fit = superpose(
        cpptraj_case["moved"][backbone], cpptraj_case["reference"][backbone]
    )
    restored = fit.apply(cpptraj_case["moved"])

    assert np.allclose(restored, cpptraj_case["reference"], atol=1e-4)
