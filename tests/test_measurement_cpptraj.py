"""Periodic distances, checked against cpptraj's own `distance`.

cpptraj images by default — `noimage` is the opt-out — so its `distance` is the
reference this implementation has to agree with. It is a separate program in
another language, which is the point: two internal code paths agreeing proves
nothing about either.

The cases are chosen so that the naive implementation fails: separations spread
over more than one cell, in both a rectangular box and a truncated octahedron.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.trajectory.imaging import UnitCell
from titan.trajectory.measurement import periodic_displacement

pytestmark = [pytest.mark.toolkit, pytest.mark.slow]


def build_case(installation, workdir, leap_input: str, box_kind: str):
    """Build a solvated box, write pairs at awkward separations, run cpptraj."""
    import parmed
    from parmed.amber import NetCDFTraj

    from titan.adapters.execution.runner import ToolRunner

    if "cpptraj" not in installation.tools:
        pytest.skip("cpptraj is not available in this installation")

    (workdir / "mk.in").write_text(leap_input)
    runner = ToolRunner(installation=installation)
    runner.run_sync("tleap", ["-f", "mk.in"], cwd=workdir, timeout=900)
    assert (workdir / "sys.prmtop").is_file(), f"tleap built no {box_kind} system"

    structure = parmed.load_file(
        str(workdir / "sys.prmtop"), xyz=str(workdir / "sys.inpcrd")
    )
    xyz = np.asarray(structure.coordinates, dtype="f8")
    cell = UnitCell(
        lengths=tuple(float(v) for v in structure.box[:3]),
        angles=tuple(float(v) for v in structure.box[3:]),
    )

    rng = np.random.default_rng(7)
    separations = []
    handle = NetCDFTraj.open_new(str(workdir / "pairs.nc"), len(xyz), True, title="p")
    for _ in range(40):
        frame = xyz.copy()
        frame[0] = np.array([5.0, 5.0, 5.0])
        offset = rng.uniform(-1.4, 1.4, 3) @ cell.vectors
        frame[1] = frame[0] + offset
        separations.append(offset)
        handle.add_coordinates(frame)
        handle.add_box(list(structure.box))
    handle.close()

    (workdir / "dist.in").write_text(
        "parm sys.prmtop\ntrajin pairs.nc\n"
        "distance d1 @1 @2 out dist.dat\ngo\nquit\n"
    )
    runner.run_sync("cpptraj", ["-i", "dist.in"], cwd=workdir, timeout=900)
    assert (workdir / "dist.dat").is_file(), "cpptraj wrote no distances"

    return {
        "cell": cell,
        "separations": np.asarray(separations),
        "cpptraj": np.loadtxt(workdir / "dist.dat", skiprows=1)[:, 1],
    }


@pytest.fixture(scope="module")
def rectangular(installation, tmp_path_factory):
    return build_case(
        installation,
        tmp_path_factory.mktemp("dist_box"),
        "source leaprc.protein.ff19SB\nsource leaprc.water.opc\n"
        "pep = sequence { ACE ALA ALA ALA NME }\n"
        "solvatebox pep OPCBOX 8.0\n"
        "saveamberparm pep sys.prmtop sys.inpcrd\nquit\n",
        "rectangular",
    )


@pytest.fixture(scope="module")
def octahedral(installation, tmp_path_factory):
    return build_case(
        installation,
        tmp_path_factory.mktemp("dist_oct"),
        "source leaprc.protein.ff19SB\nsource leaprc.water.opc\n"
        "pep = sequence { ACE ALA ALA ALA NME }\n"
        "solvateoct pep OPCBOX 10.0\n"
        "saveamberparm pep sys.prmtop sys.inpcrd\nquit\n",
        "truncated octahedron",
    )


def ours(case) -> np.ndarray:
    cell = case["cell"]
    origin = np.zeros(3)
    return np.asarray(
        [
            periodic_displacement(origin, separation, cell).distance
            for separation in case["separations"]
        ]
    )


def naive(case) -> np.ndarray:
    """Fractional rounding alone — the implementation this project rejected."""
    cell = case["cell"]
    vectors = cell.vectors
    inverse = np.linalg.inv(vectors)
    d = case["separations"]
    return np.linalg.norm(d - np.round(d @ inverse) @ vectors, axis=1)


# --------------------------------------------------------------- rectangular


def test_rectangular_distances_match_cpptraj(rectangular):
    """Criterion 9."""
    difference = np.abs(ours(rectangular) - rectangular["cpptraj"]).max()
    assert difference < 1e-3, f"largest disagreement {difference:.2e} A"


def test_the_rectangular_box_is_actually_rectangular(rectangular):
    assert rectangular["cell"].is_orthorhombic


# ---------------------------------------------------------- truncated octahedron


def test_octahedral_distances_match_cpptraj(octahedral):
    """Criteria 10 and 11, against the program the user will compare with."""
    difference = np.abs(ours(octahedral) - octahedral["cpptraj"]).max()
    assert difference < 1e-3, f"largest disagreement {difference:.2e} A"


def test_the_octahedral_box_is_actually_a_truncated_octahedron(octahedral):
    assert octahedral["cell"].is_truncated_octahedron
    assert not octahedral["cell"].is_orthorhombic


def test_fractional_rounding_alone_disagrees_with_cpptraj(octahedral):
    """The case for the 27-neighbour search, stated against an external tool.

    If this ever stops failing, the extra work can be removed — on evidence
    from cpptraj rather than from a comment.
    """
    disagreement = np.abs(naive(octahedral) - octahedral["cpptraj"])
    assert (disagreement > 1e-3).sum() >= 3, "rounding is supposed to fail here"
    assert disagreement.max() > 2.0, (
        f"largest rounding error only {disagreement.max():.3f} A"
    )


def test_not_imaging_at_all_is_wildly_wrong(octahedral):
    plain = np.linalg.norm(octahedral["separations"], axis=1)
    assert np.abs(plain - octahedral["cpptraj"]).max() > 20.0
