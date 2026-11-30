"""The section plane as a command, several commands in one step, and undo for what the viewport shows.

Three things the user asked for, each with the same rule as everything else on the command line: it goes through the
copilot's tools, so text can do nothing Knot cannot and Knot is held to the same checks.

* `clip 40` / `clip off` / `fog on|off` — the wheel's section plane and the depth fog, reachable without a mouse.
* `show sticks :ASP; color red :ASP; view :ASP` — one line, several commands, run in order, stopped at the first one that
  fails. Knot gets the same thing as one tool (`command_script`) instead of ten round trips.
* `undo` — until now only the *selection* could be taken back. Colour, representation and visibility are drawn by the
  viewport, which keeps what it needs to restore them; the backend only has to say which kind of change came last.
"""
from __future__ import annotations

import pytest

from titan.copilot.tools import VIEWER_COMMANDS, build_tools, execute
from titan.workspace.commands import CATALOGUE
from titan.workspace.textcommands import CommandError, parse_command, run_text

from test_copilot import ctx, memory, pdb  # noqa: F401  (fixtures)


def calls(text):
    return [(c.tool, c.args) for c in parse_command(text)]


# ------------------------------------------------------------------- the catalogue


@pytest.mark.parametrize("command_id", ["view.slab", "view.fog", "view.undo"])
def test_the_new_scene_commands_are_in_the_catalogue_and_need_no_selection(command_id, ctx):
    entry = next(c for c in CATALOGUE if c.command_id == command_id)
    assert entry.scene and entry.mutability == "renderer_only"
    assert command_id in VIEWER_COMMANDS
    assert ctx.service.selection.atom_indices == []
    assert ctx.service.command(command_id).availability.available, "nothing is selected and it must still work"


# ------------------------------------------------------------------ clip and fog


def test_clip_takes_a_percentage_of_the_depth_and_off():
    expected = [("viewer_apply", {"command_id": "view.slab", "parameters": {"amount": 0.4}})]
    assert calls("clip 40") == expected
    assert calls("slab 40%") == expected
    # off clears both planes: the viewer leaves a plane alone when it is not mentioned, so off has to mention both
    assert calls("clip off") == [("viewer_apply", {"command_id": "view.slab", "parameters": {"amount": 0.0, "back": 0.0}})]
    assert calls("clip 0")[0][1]["parameters"]["amount"] == 0.0
    assert calls("clip 96")[0][1]["parameters"]["amount"] == 0.96


def test_clip_has_a_rear_plane_too():
    """`clip back 30` is the far end; `clip 20 back 30` sets both and leaves a slice."""
    assert calls("clip back 30")[0][1]["parameters"] == {"back": 0.3}
    assert calls("clip 20 back 30")[0][1]["parameters"] == {"amount": 0.2, "back": 0.3}
    assert calls("clip 20")[0][1]["parameters"] == {"amount": 0.2}, "no back given: the rear plane is left where it is"


def test_the_two_planes_cannot_add_up_to_the_whole_structure():
    with pytest.raises(CommandError) as caught:
        parse_command("clip 60 back 50")
    assert "96" in str(caught.value) and "together" in str(caught.value)


def test_the_catalogue_describes_the_rear_plane_and_fog_can_be_a_button():
    slab = next(c for c in CATALOGUE if c.command_id == "view.slab")
    assert set(slab.parameters) == {"amount", "back"}
    fog = next(c for c in CATALOGUE if c.command_id == "view.fog")
    assert fog.parameters == {}, "no parameter: the scene panel offers it as a switch"


def test_the_section_command_names_no_spec_because_it_acts_on_the_scene():
    assert "spec" not in calls("clip 25")[0][1]


@pytest.mark.parametrize("text,fragment", [
    ("clip", "clip what"),
    ("clip lots", "percent"),
    ("clip 120", "96"),
    ("clip -5", "percent"),
    ("fog", "fog on"),
    ("fog maybe", "fog on"),
])
def test_a_wrong_clip_or_fog_explains_itself(text, fragment):
    with pytest.raises(CommandError) as caught:
        parse_command(text)
    assert fragment.lower() in str(caught.value).lower()


def test_fog_is_switched_on_and_off():
    assert calls("fog on") == [("viewer_apply", {"command_id": "view.fog", "parameters": {"enabled": True}})]
    assert calls("fog off") == [("viewer_apply", {"command_id": "view.fog", "parameters": {"enabled": False}})]


def test_clip_reaches_the_viewport_as_a_dispatched_action(ctx):
    tools = build_tools(ctx)
    result = run_text(ctx, tools, "clip 30")
    assert result["ok"], result
    action = result["ui"][0]["viewer_actions"][0]
    assert action["command_id"] == "view.slab" and action["parameters"] == {"amount": 0.3}
    assert action["atoms"] == []


# ------------------------------------------------------------- several commands in one line


def test_a_line_can_hold_several_commands():
    assert calls("show sticks :ASP; color red :ASP; view :ASP") == [
        ("viewer_apply", {"command_id": "representation.sticks", "spec": ":ASP"}),
        ("viewer_apply", {"command_id": "color.custom", "spec": ":ASP", "parameters": {"color": "#e03131"}}),
        ("viewer_apply", {"command_id": "view.focus", "spec": ":ASP"}),
    ]
    assert calls("select /A;;  clip 20 ;") == [
        ("selection_select_spec", {"spec": "/A", "mode": "replace"}),
        ("viewer_apply", {"command_id": "view.slab", "parameters": {"amount": 0.2}}),
    ]


def test_a_typo_anywhere_in_a_line_touches_nothing(ctx):
    """The whole line is parsed before anything runs: a mistake in the third statement must not leave two applied."""
    tools = build_tools(ctx)
    before = list(ctx.service.selection.atom_indices)
    result = run_text(ctx, tools, "select /A:10-12; color red :ASP; shw sticks")
    assert not result["ok"] and "unknown command" in result["lines"][0].lower()
    assert ctx.service.selection.atom_indices == before and result["ui"] == []


def test_a_line_stops_at_the_first_statement_that_fails(ctx):
    tools = build_tools(ctx)
    result = run_text(ctx, tools, "select /A:10-12; select /Z; color red :ASP")
    assert not result["ok"]
    assert len(ctx.service.selection.residue_ids) == 4, "the first statement ran and the third did not"
    assert any("statement 2 of 3" in line for line in result["lines"]), result["lines"]
    assert not any(a["tool"] == "viewer_apply" for a in result["ui"])


def test_every_statement_reports_what_it_did_and_the_effects_come_in_order(ctx):
    tools = build_tools(ctx)
    result = run_text(ctx, tools, "select /A:10-12; show sticks sel; clip 10")
    assert result["ok"], result
    assert [entry["tool"] for entry in result["ui"]] == ["selection_select_spec", "viewer_apply", "viewer_apply"]
    assert len(result["lines"]) == 3


# --------------------------------------------------------------------- Knot's version


def test_knot_can_run_a_script_in_one_step(ctx):
    tools = build_tools(ctx)
    result = execute(ctx, tools, "command_script", {"lines": ["select /A:10-12", "show sticks sel", "color red sel", "clip 25"]})
    assert result["status"] == "success", result
    assert [step["ok"] for step in result["steps"]] == [True] * 4
    assert result["ran"] == 4
    ids = [a["command_id"] for a in ctx.ui["viewer_actions"]]
    assert ids == ["representation.sticks", "color.custom", "view.slab"]          # in order, none lost
    assert ctx.ui["selection"]["residue_ids"] == ctx.service.selection.residue_ids


def test_a_script_stops_where_it_fails_and_says_how_far_it_got(ctx):
    tools = build_tools(ctx)
    result = execute(ctx, tools, "command_script", {"lines": ["select /A:10", "select /Z", "clip 25"]})
    assert result["status"] == "partial" and result["ran"] == 1
    assert [step["ok"] for step in result["steps"]] == [True, False]
    assert "no chain Z" in result["steps"][1]["lines"][0]
    assert not any(a["command_id"] == "view.slab" for a in ctx.ui.get("viewer_actions", []))


def test_a_script_is_held_to_the_tool_contract(ctx):
    tools = build_tools(ctx)
    for bad in ({"lines": []}, {"lines": ["x"] * 41}, {"lines": [""]}, {"lines": ["a" * 300]}, {"lines": "select /A"}, {}):
        assert execute(ctx, tools, "command_script", bad)["status"] == "failed", bad
    # and it cannot smuggle a second script in: scripts do not nest
    nested = execute(ctx, tools, "command_script", {"lines": ["command_script select /A"]})
    assert nested["status"] in ("partial", "failed")


def test_a_script_is_a_side_effecting_tool_and_says_so(ctx):
    tool = build_tools(ctx)["command_script"]
    assert tool.read_only is False and not tool.heavy


# ------------------------------------------------------------------------------ undo


def _applied(result):
    return [a["command_id"] for entry in result["ui"] for a in entry.get("viewer_actions", [])]


def test_undo_takes_back_whatever_came_last(ctx):
    tools = build_tools(ctx)
    run_text(ctx, tools, "select /B")
    run_text(ctx, tools, "select add /A:10")
    run_text(ctx, tools, "color red :ASP")                       # an appearance change, last
    undone = run_text(ctx, tools, "undo")
    assert undone["ok"] and _applied(undone) == ["view.undo"], undone
    assert len(ctx.service.selection.residue_ids) == 6, "the selection was not what came last"
    undone = run_text(ctx, tools, "undo")                          # now the selection is what came last
    assert undone["ok"] and _applied(undone) == []
    assert len(ctx.service.selection.residue_ids) == 5


def test_undo_can_be_told_which_kind_to_take_back(ctx):
    tools = build_tools(ctx)
    run_text(ctx, tools, "select /B")
    run_text(ctx, tools, "select add /A:10")
    run_text(ctx, tools, "color red :ASP")
    assert _applied(run_text(ctx, tools, "undo selection")) == []
    assert len(ctx.service.selection.residue_ids) == 5, "selection undone although a colour came after it"
    assert _applied(run_text(ctx, tools, "undo view")) == ["view.undo"]


def test_only_what_changes_the_picture_counts_as_a_change_to_undo(ctx):
    tools = build_tools(ctx)
    run_text(ctx, tools, "select /B")
    run_text(ctx, tools, "view /B")                              # the camera is not an appearance change
    run_text(ctx, tools, "clip 20")                              # nor is the section plane
    run_text(ctx, tools, "fog on")
    assert _applied(run_text(ctx, tools, "undo")) == []
    assert ctx.service.selection.atom_indices == []


@pytest.mark.parametrize("line", ["show sticks :ASP", "color red :ASP", "hide water", "isolate protein", "label :ASP"])
def test_the_appearance_commands_are_recorded(ctx, line):
    tools = build_tools(ctx)
    run_text(ctx, tools, "select /A:10")
    run_text(ctx, tools, line)
    assert _applied(run_text(ctx, tools, "undo")) == ["view.undo"], line


def test_undo_with_nothing_recorded_still_reaches_the_viewport(ctx):
    """A change made from the menu is not known to the backend, but the viewport remembers it."""
    tools = build_tools(ctx)
    result = run_text(ctx, tools, "undo")
    assert result["ok"] and _applied(result) == ["view.undo"]


def test_undo_help_names_both_kinds():
    from titan.workspace.textcommands import _help

    text = " ".join(_help("undo"))
    assert "selection" in text and "view" in text
    assert "clip" in " ".join(_help("clip")) and "fog" in " ".join(_help("fog"))
    assert "; " in " ".join(_help("script")) or ";" in " ".join(_help("script"))


# ----------------------------------------------------------------- the pieces that keep it true

import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "index.html"
PROBE = ROOT / "tools" / "probe_viewer_commands.mjs"


def test_the_viewport_and_the_backend_agree_on_which_commands_can_be_undone():
    """Two lists, one fact. If they drift, `undo` takes back the wrong kind of change."""
    from titan.copilot.tools import APPEARANCE_COMMANDS

    text = VIEWER.read_text(encoding="utf-8")
    block = text[text.index("const APPEARANCE_COMMAND_IDS = new Set(["):]
    block = block[:block.index("]);")]
    assert set(re.findall(r"'([a-z_.]+)'", block)) == set(APPEARANCE_COMMANDS)


def test_the_viewport_handles_the_three_new_scene_commands_and_forgets_history_with_the_structure():
    text = VIEWER.read_text(encoding="utf-8")
    assert "if (id === 'view.undo') return undoAppearance();" in text
    assert "if (id === 'view.slab') {" in text and "if (id === 'view.fog') {" in text
    for loader in ("function loadScene(scene) {", "function loadGeometry(payload) {"):
        assert "forgetAppearanceHistory();" in text[text.index(loader):text.index(loader) + 400]
    assert (ROOT / "desktop" / "public" / "orbit.html").read_bytes() == VIEWER.read_bytes()


def test_knot_is_told_about_scripts_and_undo():
    from titan.copilot.agent import SYSTEM_PROMPT

    assert "command_script" in SYSTEM_PROMPT and "undo_last" in SYSTEM_PROMPT and "clip" in SYSTEM_PROMPT.lower()


def test_a_new_conversation_forgets_what_could_be_undone(ctx):
    tools = build_tools(ctx)
    run_text(ctx, tools, "select /A:10")
    run_text(ctx, tools, "color red :ASP")
    ctx.reset_history()
    assert ctx._undo == [] and ctx._timeline == []


def test_a_scene_command_that_needs_a_value_is_not_offered_as_a_button():
    app = (ROOT / "desktop" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "c.scene && Object.keys(c.parameters).length === 0" in app
    parameterised = [c.command_id for c in CATALOGUE if c.scene and c.parameters]
    assert sorted(parameterised) == ["view.slab"]


CHROME = shutil.which("google-chrome") or shutil.which("chromium")
NODE = shutil.which("node")


@pytest.mark.skipif(not (CHROME and NODE), reason="needs Chrome and Node to drive a real renderer")
@pytest.mark.slow
def test_the_viewport_runs_clip_fog_and_undo_in_a_real_webgl_renderer(tmp_path):
    from titan.structure.snapshot import read_snapshot
    from titan.workspace.geometry import build_geometry

    payload = build_geometry(read_snapshot(ROOT / "tests" / "fixtures" / "inspector" / "beta_protein_g.pdb"))
    geometry = tmp_path / "geometry.json"
    geometry.write_text(payload.model_dump_json())
    result = subprocess.run(
        [NODE, str(PROBE), "--geometry", str(geometry), "--url", f"file://{VIEWER}?titan-test-api=1"],
        capture_output=True, text=True, timeout=300, cwd=ROOT,
    )
    assert result.stdout.strip(), f"the probe produced nothing: {result.stderr[-1500:]}"
    report = json.loads(result.stdout)
    failures = [f"{step['name']}: {step['detail']}" for step in report["steps"] if not step["ok"]]
    assert not failures, "\n".join(failures)
