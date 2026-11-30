"""The continuous placement, checked against `cpptraj unwrap bymol`.

cpptraj is the independent implementation, in another language by other authors,
and it is what a user will compare against. Where the two answer the same
question they must agree; where they do not, the difference is stated rather
than papered over.

**Where equivalence is claimed**

`unwrap bymol` and continuous entity placement answer the same question for a
well-sampled trajectory of whole molecules: which periodic replica of each
molecule continues the previous frame. Those results are asserted equal here.

**Where it is not**

* cpptraj's default is `byatom`, which unwraps every atom independently and
  tears molecules. That is the thing this module forbids, and the difference is
  asserted rather than avoided.
* cpptraj has **no make-whole**. Measured: a molecule that is already split
  stays split through `unwrap byatom`, `unwrap bymol`, `unwrap byres`,
  `image bymol` and `autoimage` alike. TITAN reassembles it first, so on
  such input the two deliberately differ.
* `unwrap bymol` anchors on the molecule's **first atom** by default; the anchor
  here is per category, and for a ligand it is the geometric centre. On a rigid
  molecule the two give the same replica, which is why they agree below.
* `scheme tor` refuses triclinic cells outright — cpptraj itself reports
  "currently only works for X-aligned orthogonal cells" — so only `scheme frac`
  is comparable in the octahedron.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.trajectory.continuity import bond_map, reconstruct
from titan.trajectory.entities import build_entity_partition
from titan.trajectory.imaging import UnitCell

pytestmark = [pytest.mark.toolkit, pytest.mark.slow]


@pytest.fixture(scope="module")
def unwrap_case(installation, tmp_path_factory):
    """A solvated octahedron with one ion walking steadily across the cell."""
    import parmed
    from parmed.amber import NetCDFTraj

    from titan.adapters.execution.runner import ToolRunner

    if "cpptraj" not in installation.tools:
        pytest.skip("cpptraj is not available in this installation")

    workdir = tmp_path_factory.mktemp("unwrap")
    (workdir / "mk.in").write_text(
        "source leaprc.protein.ff19SB\n"
        "source leaprc.water.opc\n"
        "pep = sequence { ACE ALA ALA ALA NME }\n"
        "solvateoct pep OPCBOX 9.0\n"
        "addions pep K+ 2\n"
        "addions pep Cl- 2\n"
        "saveamberparm pep sys.prmtop sys.inpcrd\n"
        "savepdb pep sys.pdb\n"
        "quit\n"
    )
    runner = ToolRunner(installation=installation)
    runner.run_sync("tleap", ["-f", "mk.in"], cwd=workdir, timeout=900)
    assert (workdir / "sys.prmtop").is_file()

    structure = parmed.load_file(
        str(workdir / "sys.prmtop"), xyz=str(workdir / "sys.inpcrd")
    )
    coordinates = np.asarray(structure.coordinates, dtype="f8")
    cell = UnitCell(
        lengths=tuple(float(v) for v in structure.box[:3]),
        angles=tuple(float(v) for v in structure.box[3:]),
    )
    inverse = np.linalg.inv(cell.vectors)
    ion = next(
        a.idx for a in structure.atoms if a.residue.name.strip() in ("K+", "Cl-")
    )

    # 3 A per frame along the a axis: well below the 16 A resolvable limit.
    a_hat = cell.vectors[0] / np.linalg.norm(cell.vectors[0])
    truth, frames = [], []
    for step in range(30):
        moved = coordinates.copy()
        position = coordinates[ion] + a_hat * 3.0 * step
        truth.append(position.copy())
        moved[ion] = position - np.floor(position @ inverse) @ cell.vectors
        frames.append(moved)

    path = workdir / "walk.nc"
    handle = NetCDFTraj.open_new(str(path), len(coordinates), True, title="walk")
    for frame in frames:
        handle.add_coordinates(frame)
        handle.add_box(list(structure.box))
    handle.close()

    (workdir / "uw.in").write_text(
        "parm sys.prmtop\ntrajin walk.nc\nunwrap bymol scheme frac\n"
        "trajout unwrapped.nc netcdf\ngo\nquit\n"
    )
    runner.run_sync("cpptraj", ["-i", "uw.in"], cwd=workdir, timeout=900)
    assert (workdir / "unwrapped.nc").is_file(), "cpptraj wrote no unwrapped trajectory"

    unwrapped = NetCDFTraj.open_old(str(workdir / "unwrapped.nc"))
    cpptraj_path = np.asarray(
        [np.asarray(unwrapped.coordinates[k])[ion] for k in range(unwrapped.frame)]
    )

    return {
        "workdir": workdir,
        "topology": workdir / "sys.prmtop",
        "structure_pdb": workdir / "sys.pdb",
        "trajectory": path,
        "structure": structure,
        "ion": ion,
        "truth": np.asarray(truth),
        "cpptraj": cpptraj_path,
    }


def our_path(unwrap_case):
    from titan.structure import build_lineage, identity_mapping, read_snapshot
    from titan.trajectory import TrajectoryReader

    snapshot = read_snapshot(unwrap_case["structure_pdb"])
    lineage = build_lineage(
        identity_mapping(snapshot), topology=unwrap_case["topology"]
    )
    structure = unwrap_case["structure"]
    partition = build_entity_partition(structure, lineage)

    with TrajectoryReader(unwrap_case["trajectory"]) as reader:
        result = reconstruct(
            reader, partition, bond_map(structure),
            start_frame=0, end_frame=29, keep_frames=True,
        )
    assert result.ok, [d.title for d in result.blocking]
    return np.asarray(
        [np.asarray(f.coordinates)[unwrap_case["ion"]] for f in result.frames]
    )


def test_cpptraj_recovers_the_walk(unwrap_case):
    """The reference is trustworthy for this case before anything is compared."""
    truth = unwrap_case["truth"]
    got = unwrap_case["cpptraj"]
    assert np.allclose(got - got[0], truth - truth[0], atol=1e-3)


def test_our_continuous_placement_matches_cpptraj_unwrap_bymol(unwrap_case):
    """The equivalence claim, on a truncated octahedron."""
    ours = our_path(unwrap_case)
    theirs = unwrap_case["cpptraj"]

    difference = np.abs((ours - ours[0]) - (theirs - theirs[0])).max()
    assert difference < 1e-3, f"largest disagreement {difference:.2e} A"


def test_our_continuous_placement_matches_the_truth(unwrap_case):
    ours = our_path(unwrap_case)
    truth = unwrap_case["truth"]
    assert np.allclose(ours - ours[0], truth - truth[0], atol=1e-3)


def test_the_wrapped_input_really_did_jump(unwrap_case):
    """Otherwise both implementations would agree on doing nothing."""
    from titan.trajectory import TrajectoryReader

    with TrajectoryReader(unwrap_case["trajectory"]) as reader:
        stored = np.asarray(
            [
                np.asarray(reader.frame(k).coordinates)[unwrap_case["ion"]]
                for k in range(reader.metadata.frame_count)
            ]
        )
    assert np.linalg.norm(np.diff(stored, axis=0), axis=1).max() > 20.0


def test_cpptraj_byatom_is_the_behaviour_this_module_forbids(unwrap_case):
    """The difference that is *not* equivalence, asserted rather than avoided.

    `byatom` is cpptraj's default. It unwraps each atom against its own history,
    so a molecule split in one frame stays split in every later one.
    """
    from parmed.amber import NetCDFTraj

    from titan.adapters.execution.runner import ToolRunner
    from titan.environment import discover

    workdir = unwrap_case["workdir"]
    structure = unwrap_case["structure"]

    # Split every molecule by folding atoms individually, as a foreign writer
    # might, then ask cpptraj to unwrap by molecule.
    cell = UnitCell(
        lengths=tuple(float(v) for v in structure.box[:3]),
        angles=tuple(float(v) for v in structure.box[3:]),
    )
    inverse = np.linalg.inv(cell.vectors)
    coordinates = np.asarray(structure.coordinates, dtype="f8")
    split = coordinates - np.floor(coordinates @ inverse) @ cell.vectors

    path = workdir / "split.nc"
    handle = NetCDFTraj.open_new(str(path), len(split), True, title="split")
    for _ in range(3):
        handle.add_coordinates(split)
        handle.add_box(list(structure.box))
    handle.close()

    pairs = np.array([[b.atom1.idx, b.atom2.idx] for b in structure.bonds])

    def longest_bond(points):
        return float(np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1).max())

    assert longest_bond(split) > 20.0, "the input is supposed to be torn"

    (workdir / "fix.in").write_text(
        "parm sys.prmtop\ntrajin split.nc\nunwrap bymol\n"
        "trajout fixed.nc netcdf\ngo\nquit\n"
    )
    installation = [i for i in discover() if i.usable][0]
    ToolRunner(installation=installation).run_sync(
        "cpptraj", ["-i", "fix.in"], cwd=workdir, timeout=900
    )
    fixed = NetCDFTraj.open_old(str(workdir / "fixed.nc"))
    after = np.asarray(fixed.coordinates[0], dtype="f8")

    assert longest_bond(after) > 20.0, (
        "cpptraj is not expected to reassemble a split molecule — if it now "
        "does, the make-whole step here can be reconsidered"
    )

    # TITAN's make-whole does repair it.
    from titan.structure import build_lineage, identity_mapping, read_snapshot
    from titan.trajectory.continuity import make_whole

    snapshot = read_snapshot(unwrap_case["structure_pdb"])
    lineage = build_lineage(
        identity_mapping(snapshot), topology=unwrap_case["topology"]
    )
    partition = build_entity_partition(structure, lineage)
    bonds = bond_map(structure)

    repaired = split.copy()
    for entity in partition.entities:
        repaired, _, _ = make_whole(repaired, entity, bonds, cell)

    assert longest_bond(repaired) < 2.5, "make-whole did not reassemble the system"
