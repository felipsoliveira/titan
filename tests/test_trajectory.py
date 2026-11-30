"""Trajectory reading, compatibility and the binary frame contract."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from titan.presentation import build_structure_view
from titan.protocol.units import Time
from titan.structure import build_lineage, identity_mapping, read_snapshot
from titan.trajectory import (
    TrajectoryReader,
    build_permutation,
    check_compatibility,
    export_trajectory,
    read_frame_from_buffer,
)

pytestmark = [pytest.mark.toolkit, pytest.mark.slow]


@pytest.fixture(scope="module")
def simulated(installation, tmp_path_factory):
    """Build a small system and run a few steps, so there is a real trajectory."""
    import asyncio

    from titan.adapters.execution.runner import ToolRunner
    from titan.application import BuildSystemService
    from titan.domain.system import (
        ForceFieldSelection,
        IonizationSpec,
        SolvationSpec,
        SystemRecipe,
    )
    from titan.protocol import (
        MinimizationSpec,
        OutputSpec,
        ProtocolCompiler,
        ProtocolSpec,
        SelectionResolver,
        StageSpec,
        TemperatureSpec,
        validate_protocol,
    )
    from titan.tleap import BuildInputs

    if "sander" not in installation.engines:
        pytest.skip("no MD engine available")

    root = tmp_path_factory.mktemp("trajectory")
    (root / "inputs").mkdir()
    shutil.copy2(
        Path(__file__).parent / "fixtures" / "charged_peptide.pdb",
        root / "inputs" / "p.pdb",
    )

    build = asyncio.run(
        BuildSystemService(installation, root).build(
            SystemRecipe(
                structure_revision_id="s",
                force_fields=ForceFieldSelection(
                    protein="leaprc.protein.ff19SB",
                    water="leaprc.water.opc",
                    small_molecule=None,
                ),
                solvation=SolvationSpec(clearance_angstrom=6.0),
                ionization=IonizationSpec(),
            ),
            BuildInputs(structure_pdb="inputs/p.pdb"),
            build_id="b",
        )
    )
    assert build.succeeded, [d.title for d in build.errors]
    workdir = root / "builds" / "b"

    snapshot = read_snapshot(workdir / "system.pdb")
    resolver = SelectionResolver(
        identity_mapping(snapshot), topology=workdir / "system.prmtop"
    )
    protocol = validate_protocol(
        ProtocolSpec(
            name="smoke",
            stages=[
                StageSpec(
                    id="stage-min", type="minimization", continues_previous=False,
                    minimization=MinimizationSpec(
                        max_cycles=20, steepest_descent_cycles=10,
                        energy_interval_cycles=10,
                    ),
                ),
                StageSpec(
                    id="stage-heat", type="heating",
                    duration=Time.parse("0.1 ps"), timestep=Time.parse("2 fs"),
                    ensemble="NVT",
                    temperature=TemperatureSpec(start_kelvin=0.0, end_kelvin=100.0),
                    output=OutputSpec(trajectory_interval=Time.parse("20 fs")),
                ),
            ],
        ),
        resolver=resolver,
    )
    assert protocol.ok, [d.title for d in protocol.blocking]
    ProtocolCompiler(protocol).compile(workdir)

    runner = ToolRunner(installation=installation)
    runner.run_sync(
        "sander",
        ["-O", "-i", "01_min.in", "-p", "system.prmtop", "-c", "system.inpcrd",
         "-o", "01_min.out", "-r", "01_min.rst7"],
        cwd=workdir, timeout=900,
    )
    runner.run_sync(
        "sander",
        ["-O", "-i", "02_heat.in", "-p", "system.prmtop", "-c", "01_min.rst7",
         "-o", "02_heat.out", "-r", "02_heat.rst7", "-x", "02_heat.nc"],
        cwd=workdir, timeout=900,
    )

    trajectory = workdir / "02_heat.nc"
    assert trajectory.is_file(), "sander wrote no trajectory"
    # The protocol asked for a frame every 20 fs; that is the physical interval.
    return {
        "topology": workdir / "system.prmtop",
        "trajectory": trajectory,
        "structure": workdir / "system.pdb",
        "interval": Time.parse("20 fs"),
    }


@pytest.fixture
def reader(simulated):
    with TrajectoryReader(
        simulated["trajectory"], frame_interval=simulated["interval"]
    ) as handle:
        yield handle


# ---------------------------------------------------------- criterion 1


def test_an_incompatible_topology_is_blocked(simulated, reader, tmp_path):
    """Atom counts that differ mean every coordinate lands on the wrong atom."""
    import parmed

    # A stripped topology is the realistic case: a solvent-free trajectory
    # played against the solvated topology it was written from.
    stripped = parmed.load_file(str(simulated["topology"]))
    stripped.strip(":WAT")
    other = tmp_path / "stripped.prmtop"
    stripped.save(str(other), overwrite=True)
    assert len(stripped.atoms) != reader.metadata.atom_count

    report = check_compatibility(other, reader.metadata)
    assert not report.compatible
    finding = next(
        d for d in report.diagnostics if d.code == "TRAJECTORY.ATOM_COUNT_MISMATCH"
    )
    assert finding.severity == "critical"
    assert finding.hint


def test_a_matching_topology_is_accepted(simulated, reader):
    report = check_compatibility(
        simulated["topology"], reader.metadata, expect_box=True
    )
    assert report.compatible
    assert report.topology_atom_count == reader.metadata.atom_count


# ---------------------------------------------------------- criterion 2


def test_each_frame_reports_its_physical_time(reader, simulated):
    interval = simulated["interval"]
    assert reader.metadata.frame_count >= 2

    assert reader.frame(0).time == Time(0)
    assert reader.frame(1).time == interval
    last = reader.metadata.frame_count - 1
    assert reader.frame(last).time == interval * last
    assert reader.metadata.total_time == interval * last


def test_without_an_interval_no_time_is_invented(simulated):
    with TrajectoryReader(simulated["trajectory"]) as handle:
        assert handle.metadata.frame_interval is None
        assert handle.frame(0).time is None
        assert handle.metadata.total_time is None


def test_frames_are_addressed_not_streamed(reader):
    """Out-of-order access must work: a slider is not sequential."""
    last = reader.metadata.frame_count - 1
    first_pass = reader.frame(last).coordinates.copy()
    reader.frame(0)
    assert np.array_equal(reader.frame(last).coordinates, first_pass)


def test_an_out_of_range_frame_is_refused(reader):
    with pytest.raises(IndexError):
        reader.frame(reader.metadata.frame_count)
    with pytest.raises(IndexError):
        reader.frame(-1)


# ------------------------------------------------------- criteria 4, 5, 6


def test_an_atom_keeps_its_identity_across_frames(reader):
    """The anchor is the topology index; the coordinate is what changes."""
    path = reader.track(0)
    assert path.shape == (reader.metadata.frame_count, 3)
    assert not np.array_equal(path[0], path[-1]), "nothing moved"


def test_tracking_refuses_an_atom_outside_the_topology(reader):
    with pytest.raises(IndexError):
        reader.track(reader.metadata.atom_count)


# ------------------------------------------------- the binary frame contract


@pytest.fixture
def exported(simulated, reader, tmp_path):
    snapshot = read_snapshot(simulated["structure"])
    view = build_structure_view(snapshot, detail="full")
    lineage = build_lineage(
        identity_mapping(snapshot), topology=simulated["topology"], scene=view
    )
    manifest = export_trajectory(reader, lineage, len(view.atoms), tmp_path)
    return manifest, tmp_path, view, reader


def test_export_produces_a_binary_of_the_stated_size(exported):
    manifest, directory, view, _ = exported
    assert not manifest.blocking, [d.title for d in manifest.blocking]

    payload = (directory / manifest.binary).read_bytes()
    assert manifest.atom_count == len(view.atoms)
    assert manifest.bytes_per_frame == manifest.atom_count * 12
    assert len(payload) == manifest.frame_count * manifest.bytes_per_frame


def test_criterion_11_frames_are_not_json(exported):
    """The manifest carries metadata; coordinates never become text."""
    manifest, directory, _, _ = exported
    text = manifest.model_dump_json()
    assert "coordinates" not in text
    assert (directory / manifest.binary).suffix == ".bin"


def test_coordinates_round_trip_through_the_buffer(exported):
    manifest, directory, _, reader = exported
    payload = (directory / manifest.binary).read_bytes()

    for frame_index in (0, manifest.frame_count - 1):
        drawn = read_frame_from_buffer(payload, frame_index, manifest.atom_count)
        source = reader.frame(manifest.source_frame_indices[frame_index]).coordinates
        for scene_index in (0, 10, manifest.atom_count - 1):
            topology_index = manifest.scene_to_topology[scene_index]
            assert np.allclose(drawn[scene_index], source[topology_index], atol=1e-3)


def test_coordinates_are_written_in_scene_order(exported):
    """So the renderer can drop the buffer in without reindexing."""
    manifest, _, view, _ = exported
    assert len(manifest.scene_to_topology) == len(view.atoms)
    assert all(index >= 0 for index in manifest.scene_to_topology)


def test_a_scene_atom_with_no_source_blocks_the_export(exported, tmp_path):
    """It would sit frozen while everything around it moved."""
    from titan.structure.lineage import LineageIndex

    manifest, _, view, reader = exported
    permutation, unmapped = build_permutation(LineageIndex(), len(view.atoms))
    assert len(unmapped) == len(view.atoms)

    empty = export_trajectory(reader, LineageIndex(), len(view.atoms), tmp_path / "x")
    assert any(
        d.code == "TRAJECTORY.UNMAPPED_SCENE_ATOMS" and d.severity == "critical"
        for d in empty.diagnostics
    )
    assert empty.frame_count == 0


def test_a_stride_records_which_source_frames_it_took(simulated, reader, tmp_path):
    snapshot = read_snapshot(simulated["structure"])
    view = build_structure_view(snapshot, detail="full")
    lineage = build_lineage(
        identity_mapping(snapshot), topology=simulated["topology"], scene=view
    )
    manifest = export_trajectory(
        reader, lineage, len(view.atoms), tmp_path, stride=2
    )
    assert manifest.stride == 2
    assert manifest.source_frame_indices == list(
        range(0, reader.metadata.frame_count, 2)
    )
    # The physical interval doubles with the stride; the times stay true.
    assert manifest.frame_interval == (simulated["interval"] * 2).format()


def test_the_export_is_reproducible(simulated, reader, tmp_path):
    snapshot = read_snapshot(simulated["structure"])
    view = build_structure_view(snapshot, detail="full")
    lineage = build_lineage(
        identity_mapping(snapshot), topology=simulated["topology"], scene=view
    )
    first = export_trajectory(reader, lineage, len(view.atoms), tmp_path / "a")
    second = export_trajectory(reader, lineage, len(view.atoms), tmp_path / "b")
    assert first.sha256 == second.sha256
