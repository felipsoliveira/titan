"""Hydrogen bonds over a trajectory, through the same door as RMSD and the rest: an atom spec in, a series and its definition out.

The generated system of `test_trajectory_tools.py`, but with chain B walked into and out of contact with chain A, so the count
changes from frame to frame. The expected counts are computed here, straight from the coordinates, by brute force.
"""
from __future__ import annotations

import numpy as np
import pytest

from titan.copilot.tools import Context, TrajectorySource, build_tools, execute
from titan.workspace.textcommands import parse_command, run_text

from test_copilot import build_pdb, make_service, memory  # noqa: F401  (fixture)

POLAR = (7, 8, 16, 34)


@pytest.fixture
def system(tmp_path, memory):
    parmed = pytest.importorskip("parmed")
    from parmed.amber import NetCDFTraj

    topology = tmp_path / "site.pdb"
    topology.write_text(build_pdb())
    service = make_service(topology)
    structure = parmed.load_file(str(topology))
    n = len(structure.atoms)
    base = np.array(structure.coordinates, dtype="f8")
    in_a = np.array([a.residue.chain == "A" for a in structure.atoms])
    in_b = np.array([a.residue.chain == "B" for a in structure.atoms])
    polar = np.array([a.atomic_number in POLAR for a in structure.atoms])
    a_polar, b_polar = np.nonzero(in_a & polar)[0], np.nonzero(in_b & polar)[0]

    # walk chain B so that its nearest polar atom sits `gap` Å from chain A's nearest one: in contact, just out, far away
    distances = np.linalg.norm(base[a_polar][:, None] - base[b_polar][None], axis=2)
    i, j = np.unravel_index(distances.argmin(), distances.shape)
    toward = base[a_polar[i]] - base[b_polar[j]]
    unit = toward / np.linalg.norm(toward)
    gaps = [2.9, 3.3, 4.5, 2.9]
    frames = []
    for gap in gaps:
        xyz = base.copy()
        xyz[in_b] += toward - unit * gap
        frames.append(xyz)

    nc = tmp_path / "md.nc"
    writer = NetCDFTraj.open_new(str(nc), n, box=True, title="t")
    for xyz in frames:
        writer.add_coordinates(xyz)
        writer.add_box([200.0, 200.0, 200.0, 90.0, 90.0, 90.0])
    writer.close()
    manifest = {"frame_count": len(frames), "times": [f"{k} ps" for k in range(len(frames))], "periodicity": "box",
                "source": str(nc), "topology": str(topology), "scene_to_topology": list(range(n))}
    ctx = Context(get_service=lambda: service, memory=memory,
                  get_trajectory=lambda: TrajectorySource(tmp_path, manifest))
    expected = [int((np.linalg.norm(x[a_polar][:, None] - x[b_polar][None], axis=2) <= 3.5).sum()) for x in frames]
    return ctx, build_tools(ctx), {"expected": expected}


def run(ctx, tools, **arguments):
    return execute(ctx, tools, "trajectory_metric", arguments)


def test_the_count_per_frame_is_what_the_coordinates_say(system):
    ctx, tools, truth = system
    assert max(truth["expected"]) >= 1 and min(truth["expected"]) == 0, truth       # a test that varies
    result = run(ctx, tools, metric="hbonds", spec="/A", spec_b="/B")
    assert result["status"] == "success", result
    assert result["values"] == [float(v) for v in truth["expected"]]
    assert result["unit"] == "bonds" and result["frames_sampled"] == 4
    assert "heavy-atom" in result["method"] and result["limitations"] and result["provenance"].startswith("calculated")


def test_two_groups_are_needed(system):
    ctx, tools, _ = system
    assert run(ctx, tools, metric="hbonds", spec="/A")["status"] == "failed"
    assert run(ctx, tools, metric="hbonds", spec_b="/B")["status"] == "failed"


def test_the_chart_gets_the_series_and_the_observation_is_remembered(system):
    ctx, tools, _ = system
    run(ctx, tools, metric="hbonds", spec="/A", spec_b="/B")
    assert ctx.ui["series"]["metric"] == "hbonds" and ctx.ui["series"]["title"] == "Hydrogen bonds of /A to /B"
    notes = ctx.memory.for_protein(ctx.protein_key(), kinds=("observation",))
    assert len(notes) == 1 and "Hydrogen bonds" in notes[0]["text"]


def test_the_command_line_tells_the_two_meanings_of_hbonds_apart(system):
    assert [(c.tool, c.args) for c in parse_command("hbonds /A to /B")] == [
        ("trajectory_metric", {"metric": "hbonds", "spec": "/A", "spec_b": "/B"})]
    assert [c.tool for c in parse_command("hbonds")] == ["analysis_run"]
    assert [c.tool for c in parse_command("hbonds :ASP")][-1] == "analysis_run"


def test_it_runs_from_the_command_line(system):
    ctx, tools, truth = system
    outcome = run_text(ctx, tools, "hbonds /A to /B")
    assert outcome["ok"], outcome
    assert any(f"max {float(max(truth['expected'])):.2f} bonds" in line for line in outcome["lines"]), outcome["lines"]
