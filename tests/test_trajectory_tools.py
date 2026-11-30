"""RMSD, RMSF, radius of gyration and a group distance, over a trajectory, through the same door as everything else.

The numbers themselves are tested in `test_trajectory_analysis.py` against geometry whose answer is known. This file tests the
*door*: that a selection typed as an atom spec reaches the right topology atoms, that the answer comes back with the definition it
was computed under, that what cannot be defined is refused rather than approximated, and that the command line and Knot get the
same result from the same tool.

The system is the generated one from `test_copilot.py` written to a real NetCDF with ParmEd: chain A (the fit group) never moves;
chain B (the measured group) is shifted by an exact amount in each frame, so every expected value below is a statement about
the code, not about a protein.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from titan.copilot.tools import Context, TrajectorySource, build_tools, execute
from titan.workspace.textcommands import CommandError, parse_command, run_text

from test_copilot import build_pdb, make_service, memory  # noqa: F401  (fixture)

#: How far chain B is shifted from where it was built, per frame, and whether the whole system also moves rigidly.
B_SHIFT = [0.0, 3.0, 4.0]
RIGID = [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (10.0, -5.0, 2.0)]


@pytest.fixture
def system(tmp_path, memory):
    parmed = pytest.importorskip("parmed")
    from parmed.amber import NetCDFTraj

    topology = tmp_path / "site.pdb"
    topology.write_text(build_pdb())
    service = make_service(topology)
    structure = parmed.load_file(str(topology))
    n = len(structure.atoms)
    assert n == service.payload.atom_count
    base = np.array(structure.coordinates, dtype="f8")
    in_b = np.array([a.residue.chain == "B" for a in structure.atoms])
    mg = next(a.idx for a in structure.atoms if a.residue.name == "MG")

    frames = []
    for shift, rigid in zip(B_SHIFT, RIGID):
        xyz = base.copy()
        xyz[in_b] += [shift, 0.0, 0.0]
        xyz += rigid                                  # the whole system moves: only a fit can see through that
        frames.append(xyz)

    nc = tmp_path / "md.nc"
    writer = NetCDFTraj.open_new(str(nc), n, box=True, title="t")
    for xyz in frames:
        writer.add_coordinates(xyz)
        writer.add_box([80.0, 80.0, 80.0, 90.0, 90.0, 90.0])
    writer.close()

    manifest = {
        "frame_count": 3, "times": ["0 ps", "1 ps", "2 ps"], "periodicity": "box",
        "source": str(nc), "topology": str(topology), "scene_to_topology": list(range(n)),
    }
    ctx = Context(get_service=lambda: service, memory=memory,
                  get_trajectory=lambda: TrajectorySource(tmp_path, manifest))
    return ctx, build_tools(ctx), {"frames": frames, "in_b": in_b, "mg": mg, "structure": structure, "manifest": manifest,
                                   "service": service}


def run(ctx, tools, **arguments):
    return execute(ctx, tools, "trajectory_metric", arguments)


# --------------------------------------------------------------------------- RMSD


def test_rmsd_of_a_group_after_fitting_another_is_the_shift_it_was_given(system):
    ctx, tools, _ = system
    result = run(ctx, tools, metric="rmsd", spec="/B", fit_spec="/A")
    assert result["status"] == "success", result
    # frame 0 is the reference; chain B is then 3 and 4 Å away, and the rigid motion of everything is fitted out
    assert result["values"] == pytest.approx([0.0, 3.0, 4.0], abs=1e-6)
    assert result["unit"] == "Å" and result["frames_sampled"] == 3
    assert result["frame_range"] == [0, 2] and result["time_range"] == ["0 ps", "2 ps"]
    assert result["mean"] == pytest.approx(7 / 3, abs=1e-6) and result["maximum"] == pytest.approx(4.0, abs=1e-6)


def test_the_result_says_what_was_fitted_and_what_was_measured(system):
    ctx, tools, _ = system
    result = run(ctx, tools, metric="rmsd", spec="/B", fit_spec="/A")
    assert result["method"] and result["limitations"] and result["provenance"].startswith("calculated")
    assert result["measured_atoms"] == 25 and result["fit_atoms"] == 24      # chain A: 6 residues x (N, CA, C, O), no water
    assert result["fit"] == "fitted on the backbone (N, CA, C, O) of /A"


def test_without_a_fit_the_rigid_motion_is_counted_as_motion(system):
    ctx, tools, _ = system
    fitted = run(ctx, tools, metric="rmsd", spec="/A", fit_spec="/A")
    assert fitted["values"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    unfitted = run(ctx, tools, metric="rmsd", spec="/A", fit=False)
    assert unfitted["values"][2] == pytest.approx(math.sqrt(10 ** 2 + 5 ** 2 + 2 ** 2), abs=1e-6)
    assert unfitted["fit"] == "none" and unfitted["fit_atoms"] == 0


def test_the_measured_atoms_can_be_narrowed_to_the_backbone_or_the_alpha_carbons(system):
    ctx, tools, _ = system
    assert run(ctx, tools, metric="rmsd", spec="/B", fit_spec="/A", atoms="ca")["measured_atoms"] == 5
    assert run(ctx, tools, metric="rmsd", spec="/B", fit_spec="/A", atoms="backbone")["measured_atoms"] == 20
    assert run(ctx, tools, metric="rmsd", spec="/B", fit_spec="/A")["measured_atoms"] == 25


def test_with_no_spec_the_current_selection_is_what_is_measured(system):
    ctx, tools, _ = system
    execute(ctx, tools, "selection_select_spec", {"spec": "/B", "mode": "replace"})
    result = run(ctx, tools, metric="rmsd", fit_spec="/A")
    assert result["values"] == pytest.approx([0.0, 3.0, 4.0], abs=1e-6)


# --------------------------------------------------------------------------- RMSF


def test_rmsf_is_per_atom_and_matches_the_two_state_answer(system):
    ctx, tools, _ = system
    result = run(ctx, tools, metric="rmsf", spec="/B", fit_spec="/A")
    assert result["status"] == "success", result
    # chain B sits at +0, +3, +4 from where it was built: mean +7/3, so the spread of one atom is known exactly
    expected = math.sqrt(((0 - 7 / 3) ** 2 + (3 - 7 / 3) ** 2 + (4 - 7 / 3) ** 2) / 3)
    assert result["values"] == pytest.approx([expected] * 5, abs=1e-6)       # alpha carbons by default: five residues
    assert len(result["labels"]) == 5 and result["labels"][0].startswith("ALA")
    assert result["unit"] == "Å" and result["x_axis"] == "atom"


# ------------------------------------------------------------------------- Rg & distance


def test_radius_of_gyration_matches_an_independent_calculation(system):
    ctx, tools, data = system
    result = run(ctx, tools, metric="rg", spec="/B")
    assert result["status"] == "success", result
    structure, in_b = data["structure"], data["in_b"]
    masses = np.array([a.mass for a in structure.atoms])[in_b]
    for frame, value in zip(data["frames"], result["values"]):
        xyz = frame[in_b]
        centre = (xyz * masses[:, None]).sum(0) / masses.sum()
        expected = math.sqrt((masses * ((xyz - centre) ** 2).sum(1)).sum() / masses.sum())
        assert value == pytest.approx(expected, abs=1e-6)
    assert "mass" in result["method"].lower()
    assert result["values"] == pytest.approx([result["values"][0]] * 3, abs=1e-6), "a rigid shift does not change Rg"


def test_distance_between_two_groups_is_centre_to_centre(system):
    ctx, tools, data = system
    result = run(ctx, tools, metric="distance", spec="/B", spec_b="ions")
    assert result["status"] == "success", result
    in_b, mg = data["in_b"], data["mg"]
    expected = [float(np.linalg.norm(f[in_b].mean(0) - f[mg])) for f in data["frames"]]
    assert result["values"] == pytest.approx(expected, abs=1e-6)
    assert result["unit"] == "Å"


def test_a_distance_needs_both_groups(system):
    ctx, tools, _ = system
    assert run(ctx, tools, metric="distance", spec="/B")["status"] == "failed"


# --------------------------------------------------------------------- what is refused


@pytest.mark.parametrize("arguments,code", [
    ({"metric": "rmsd", "spec": "/Z", "fit_spec": "/A"}, "EMPTY_TARGET"),
    ({"metric": "rmsd", "spec": "/B", "fit_spec": "water"}, "FIT_UNDEFINED"),          # no backbone atoms in water
    ({"metric": "rmsd", "spec": "/B", "fit_spec": "/A", "atoms": "ca", "start_frame": 5}, "NO_FRAMES"),
    ({"metric": "rmsd", "spec": "nothing-like-this"}, "BAD_SPEC"),
])
def test_what_cannot_be_defined_is_refused_with_a_reason(system, arguments, code):
    ctx, tools, _ = system
    result = run(ctx, tools, **arguments)
    assert result["status"] in ("failed", "unsupported"), result
    assert result["error"]["code"] == code, result


def test_there_must_be_a_trajectory(system):
    ctx, tools, _ = system
    ctx.get_trajectory = lambda: None
    assert run(ctx, tools, metric="rg", spec="/B")["error"]["code"] == "NO_TRAJECTORY"


def test_a_scene_that_is_not_the_one_the_trajectory_came_from_is_refused(system):
    ctx, tools, data = system
    data["manifest"]["scene_to_topology"] = list(range(3))
    result = run(ctx, tools, metric="rg", spec="/B")
    assert result["error"]["code"] == "SCENE_MISMATCH"


def test_a_topology_that_disagrees_with_the_trajectory_is_refused(system, tmp_path):
    ctx, tools, data = system
    short = tmp_path / "short.pdb"
    short.write_text(build_pdb(waters=(2.1,)))
    data["manifest"]["topology"] = str(short)
    result = run(ctx, tools, metric="rg", spec="/B")
    assert result["error"]["code"] == "TOPOLOGY_MISMATCH", result


def test_the_arguments_are_held_to_the_schema(system):
    ctx, tools, _ = system
    for bad in ({"metric": "rmsd", "stride": 0}, {"metric": "volume"}, {"spec": "/B"}, {"metric": "rg", "extra": 1}):
        assert run(ctx, tools, **bad)["status"] == "failed", bad


def test_it_is_a_heavy_tool_that_changes_nothing_in_the_scene(system):
    ctx, tools, _ = system
    tool = tools["trajectory_metric"]
    assert tool.heavy is True
    before = list(ctx.service.selection.atom_indices)
    run(ctx, tools, metric="rg", spec="/B")
    assert ctx.service.selection.atom_indices == before


# ------------------------------------------------------------- what the interface is given


def test_the_full_series_goes_to_the_interface_and_only_a_head_goes_to_the_model(system):
    ctx, tools, _ = system
    result = run(ctx, tools, metric="rmsd", spec="/B", fit_spec="/A")
    series = ctx.ui["series"]
    assert series["metric"] == "rmsd" and series["values"] == result["values"] and series["frames"] == [0, 1, 2]
    assert series["times"] == ["0 ps", "1 ps", "2 ps"] and series["x_axis"] == "frame"
    assert series["mean"] == pytest.approx(result["mean"]) and series["method"] == result["method"]
    assert len(result["values"]) <= 200 and "values_truncated" in result


def test_a_long_series_is_cut_for_the_model_but_not_for_the_chart(system, monkeypatch):
    ctx, tools, _ = system
    monkeypatch.setattr("titan.copilot.tools.MODEL_SERIES_HEAD", 2)
    result = run(ctx, tools, metric="rmsd", spec="/B", fit_spec="/A")
    assert len(result["values"]) == 2 and result["values_truncated"] is True
    assert len(ctx.ui["series"]["values"]) == 3


def test_the_observation_is_remembered_like_the_water_analysis_is(system):
    ctx, tools, _ = system
    run(ctx, tools, metric="rmsd", spec="/B", fit_spec="/A")
    notes = ctx.memory.for_protein(ctx.protein_key(), kinds=("observation",))
    assert len(notes) == 1 and "RMSD" in notes[0]["text"] and "3 frames" in notes[0]["text"]
    assert notes[0]["text"].count("\n") == 0, "a one-line fact, not a data dump"


# ---------------------------------------------------------------------- the command line


def test_the_command_line_has_a_verb_for_each(system):
    assert [(c.tool, c.args) for c in parse_command("rmsd /B fit /A")] == [
        ("trajectory_metric", {"metric": "rmsd", "spec": "/B", "fit_spec": "/A"})]
    assert [(c.tool, c.args) for c in parse_command("rmsd")] == [("trajectory_metric", {"metric": "rmsd"})]
    assert [(c.tool, c.args) for c in parse_command("rmsf :ASP")] == [
        ("trajectory_metric", {"metric": "rmsf", "spec": ":ASP"})]
    assert [(c.tool, c.args) for c in parse_command("rg /B")] == [("trajectory_metric", {"metric": "rg", "spec": "/B"})]
    assert [(c.tool, c.args) for c in parse_command("distance /B to ions")] == [
        ("trajectory_metric", {"metric": "distance", "spec": "/B", "spec_b": "ions"})]
    assert parse_command("rmsd /B nofit")[0].args == {"metric": "rmsd", "spec": "/B", "fit": False}


@pytest.mark.parametrize("text,fragment", [
    ("distance /B", " to "),
    ("distance", "distance"),
    ("rmsd /B fit", "fit what"),
    ("rg /Z:", "spec"),
])
def test_a_wrong_metric_command_explains_itself(text, fragment):
    with pytest.raises(CommandError) as caught:
        parse_command(text)
    assert fragment.lower() in str(caught.value).lower()


def test_running_the_command_reports_the_numbers_and_hands_the_chart_to_the_interface(system):
    ctx, tools, _ = system
    result = run_text(ctx, tools, "rmsd /B fit /A")
    assert result["ok"], result
    assert "RMSD" in result["lines"][0] and "3 frames" in result["lines"][0] and "4.00" in result["lines"][0]
    assert result["ui"][0]["series"]["metric"] == "rmsd"


def test_a_script_can_mix_viewer_commands_and_a_metric(system):
    ctx, tools, _ = system
    result = execute(ctx, tools, "command_script", {"lines": ["select /B", "color red sel", "rmsd sel fit /A"]})
    assert result["status"] == "success", result
    assert ctx.ui["series"]["metric"] == "rmsd"
    assert [a["command_id"] for a in ctx.ui["viewer_actions"]] == ["color.custom"]


def test_the_help_lists_the_metrics():
    from titan.workspace.textcommands import _help

    text = " ".join(_help("rmsd")) + " ".join(_help("distance"))
    assert "fit" in text and " to " in text


# ------------------------------------------------------------------ the chart is wired end to end

from pathlib import Path as _Path

_DESKTOP = _Path(__file__).resolve().parents[1] / "desktop" / "src"


def test_the_interface_draws_a_series_when_a_tool_returns_one():
    """Backend -> `effect.series` -> workspace state -> the chart under the viewport, closable, seeking by frame."""
    protocol = (_DESKTOP / "lib" / "copilot.ts").read_text(encoding="utf-8")
    assert "series?: SeriesResult;" in protocol
    for key in ("metric", "title", "unit", "method", "fit", "values", "mean", "maximum", "x_axis", "frames", "times", "labels"):
        assert f"  {key}:" in protocol[protocol.index("export interface SeriesResult"):protocol.index("export interface CopilotEffect")], key

    workspace = (_DESKTOP / "lib" / "useWorkspace.ts").read_text(encoding="utf-8")
    assert "if (effect.series) patch({ series: effect.series });" in workspace and "clearSeries" in workspace

    app = (_DESKTOP / "App.tsx").read_text(encoding="utf-8")
    assert "<SeriesChart" in app and "onClose={ws.clearSeries}" in app
    assert 'orbit.send("set_frame", { frame })' in app[app.index("<SeriesChart"):app.index("<SeriesChart") + 400]

    chart = (_DESKTOP / "components" / "SeriesChart.tsx").read_text(encoding="utf-8")
    assert "series.method" in chart and "series.fit" in chart, "the definition is shown with the number"
    assert "onSeek" in chart


def test_every_key_the_chart_reads_is_one_the_backend_sends(system):
    ctx, tools, _ = system
    run(ctx, tools, metric="rmsd", spec="/B", fit_spec="/A")
    wanted = {"metric", "title", "unit", "method", "fit", "values", "mean", "maximum", "x_axis", "frames", "times", "labels"}
    assert wanted <= set(ctx.ui["series"])
    run(ctx, tools, metric="rmsf", spec="/B", fit_spec="/A")
    assert wanted <= set(ctx.ui["series"]) and ctx.ui["series"]["x_axis"] == "atom"
