"""Atom specs and the text command line (ChimeraX-flavoured, residue-level).

    select /A:10-15            select add :ASP         color red protein        show sticks ligand
    hide water                 view /B                 contacts /A              select ions | water

The structure used here is generated (tests/test_copilot.py): chain A has ALA 10, 11, ASP 12, ALA 13, 14 and
ALA 12A (an insertion code), chain B reuses 10-14, and chain A also holds MG 801 and five waters 901-905.
Every count below is therefore a statement about the code, not about a protein.
"""
from __future__ import annotations

import pytest

from titan.copilot.tools import build_tools, execute
from titan.workspace import atomspec
from titan.workspace.atomspec import SpecError, resolve

from test_copilot import ctx, memory, pdb  # noqa: F401  (fixtures)

ATOMS_PER_AA = 5


def residues(ctx, text):
    out = resolve(text, ctx.service)
    by_id = {e.id: e for e in ctx.service.payload.residues}
    return sorted((by_id[r].chain, by_id[r].resseq, by_id[r].icode, by_id[r].name) for r in out.residue_ids)


def count(ctx, text):
    return len(resolve(text, ctx.service).residue_ids)


# ------------------------------------------------------------------ the spec language


def test_a_chain_is_every_residue_in_it_hetero_groups_included(ctx):
    assert count(ctx, "/A") == 6 + 1 + 5        # six amino acids, the Mg, five waters
    assert count(ctx, "/B") == 5
    assert count(ctx, "/A,B") == 17
    assert len(resolve("/B", ctx.service).atoms) == 5 * ATOMS_PER_AA


def test_a_residue_range_is_inclusive_and_takes_the_insertion_codes_inside_it(ctx):
    got = residues(ctx, "/A:10-12")
    assert [(r[1], r[2]) for r in got] == [(10, ""), (11, ""), (12, ""), (12, "A")]
    assert residues(ctx, "/A:12")[0][1:3] == (12, "") and count(ctx, "/A:12") == 1     # a bare number: no insertion code
    assert residues(ctx, "/A:12A") == [("A", 12, "A", "ALA")]
    assert count(ctx, "/A:10-11,13,14") == 4


def test_without_a_chain_every_chain_is_meant(ctx):
    assert count(ctx, ":10-11") == 4            # A10 A11 B10 B11
    assert count(ctx, ":12") == 2               # A12 and B12 (no insertion code)


def test_a_residue_name_is_case_insensitive_and_can_be_a_list(ctx):
    assert residues(ctx, ":asp") == [("A", 12, "", "ASP")]
    assert count(ctx, ":ALA") == 10
    assert count(ctx, ":ASP,HOH") == 1 + 5
    assert count(ctx, "/B:ALA") == 5


def test_what_kind_of_thing_it_is(ctx):
    assert count(ctx, "protein") == 11
    assert count(ctx, "water") == 5 and count(ctx, "solvent") == 5
    assert count(ctx, "ions") == 1 and residues(ctx, "ion")[0][3] == "MG"
    assert count(ctx, "ligand") == 0
    assert count(ctx, "all") == 17 + 0
    assert count(ctx, "nucleic") == 0


def test_combining_with_and_or_not(ctx):
    assert count(ctx, "/A & protein") == 6
    assert count(ctx, "/A & ~protein") == 6                       # the Mg and the waters
    assert count(ctx, "ions | water") == 6
    assert count(ctx, "/A:10-11 | /B:10-11") == 4
    assert count(ctx, "~/A") == 5
    assert count(ctx, "protein & :ALA & ~/B") == 5
    assert count(ctx, "(/A | /B) & water") == 5


def test_precedence_is_not_before_and_before_or(ctx):
    assert count(ctx, "ions | water & /B") == 1                   # Mg, plus (water & chain B = nothing)
    assert count(ctx, "(ions | water) & /B") == 0


def test_the_current_selection_can_be_named(ctx, tools=None):
    tools = build_tools(ctx)
    execute(ctx, tools, "selection_select_residues", {"chain": "A", "residues": [10, 11]})
    assert count(ctx, "sel") == 2 and count(ctx, "selected") == 2
    assert count(ctx, "sel | /B") == 7


def test_none_is_the_empty_spec_and_is_not_an_error(ctx):
    out = resolve("none", ctx.service)
    assert out.atoms == [] and out.residue_ids == [] and out.warnings == []


@pytest.mark.parametrize("bad", ["", "   ", "/", ":", "/A:", "/A:10-", ":-", "/A /B", "&", "/A &", "(/A", "/A)", "protein protein", "/A:10-5x", "@CA"])
def test_malformed_specs_say_what_is_wrong(ctx, bad):
    with pytest.raises(SpecError) as caught:
        resolve(bad, ctx.service)
    assert str(caught.value)                                      # always a sentence, never a bare exception


def test_a_chain_that_does_not_exist_says_which_do(ctx):
    out = resolve("/Z", ctx.service)
    assert out.atoms == []
    assert any("no chain Z" in w and "A, B" in w for w in out.warnings)


def test_a_residue_name_that_does_not_exist_is_reported(ctx):
    out = resolve(":XYZ", ctx.service)
    assert out.atoms == [] and any("XYZ" in w for w in out.warnings)


def test_a_missing_number_is_reported_but_the_rest_still_resolves(ctx):
    out = resolve("/A:10-11,500", ctx.service)
    assert len(out.residue_ids) == 2 and any("500" in w for w in out.warnings)


def test_a_huge_range_is_fine_and_does_not_enumerate_numbers(ctx):
    assert count(ctx, "/A:1-999999999") == 12          # all of chain A: 6 amino acids, the Mg, five waters


def test_parse_is_pure_it_needs_no_structure():
    node = atomspec.parse("/A:10-12 & protein")
    assert node is not None
    assert atomspec.parse(" /a:10 ") is not None                  # chain ids are case-sensitive, not the syntax
    with pytest.raises(SpecError):
        atomspec.parse("/A:10 | | /B")


def test_chain_ids_are_case_sensitive(ctx):
    assert count(ctx, "/a") == 0 and any("no chain a" in w for w in resolve("/a", ctx.service).warnings)


# ------------------------------------------------------------------ the commands


from titan.workspace.textcommands import CommandError, parse_command, run_text  # noqa: E402


def calls(text):
    return [(c.tool, c.args) for c in parse_command(text)]


def test_select_replaces_by_default_and_has_add_and_subtract():
    assert calls("select /A:10-15") == [("selection_select_spec", {"spec": "/A:10-15", "mode": "replace"})]
    assert calls("select add :ASP") == [("selection_select_spec", {"spec": ":ASP", "mode": "add"})]
    assert calls("select subtract water") == [("selection_select_spec", {"spec": "water", "mode": "remove"})]
    assert calls("select remove water") == [("selection_select_spec", {"spec": "water", "mode": "remove"})]
    assert calls("SELECT /A") == calls("select /A")                # verbs are not case-sensitive


@pytest.mark.parametrize("text", ["select clear", "select none", "clear", "~select"])
def test_clearing_the_selection_has_several_names(text):
    assert calls(text) == [("selection_select_spec", {"spec": "none", "mode": "replace"})]


def test_show_and_hide_a_representation_on_a_spec():
    assert calls("show sticks /A:10-15") == [("viewer_apply", {"command_id": "representation.sticks", "spec": "/A:10-15"})]
    # no target means everything, as in ChimeraX (the tools alone mean "the selection")
    assert calls("show cartoon") == [("viewer_apply", {"command_id": "representation.cartoon", "spec": "all"})]
    assert calls("show spheres ions") == [("viewer_apply", {"command_id": "representation.spheres", "spec": "ions"})]
    assert calls("show ball ligand")[0][1]["command_id"] == "representation.ball_and_stick"
    assert calls("hide sticks :ASP") == [("viewer_apply", {"command_id": "representation.hide_sticks", "spec": ":ASP"})]
    assert calls("hide water") == [("viewer_apply", {"command_id": "view.hide", "spec": "water"})]      # no rep: hide the atoms
    assert calls("isolate ligand") == [("viewer_apply", {"command_id": "view.isolate", "spec": "ligand"})]


def test_a_representation_word_is_a_verb_too():
    assert calls("cartoon /A") == calls("show cartoon /A")
    assert calls("sticks :ASP") == calls("show sticks :ASP")
    assert calls("spheres ions") == calls("show spheres ions")


def test_colour_by_scheme_by_name_and_by_hex():
    assert calls("color bfactor") == [("viewer_apply", {"command_id": "color.bfactor", "spec": "all"})]
    assert calls("color chain /A") == [("viewer_apply", {"command_id": "color.chain", "spec": "/A"})]
    assert calls("colour plddt")[0][1] == {"command_id": "color.plddt", "spec": "all"}
    assert calls("color confidence")[0][1]["command_id"] == "color.plddt"
    assert calls("color reset")[0][1]["command_id"] == "color.reset"
    assert calls("color red :ASP") == [("viewer_apply", {"command_id": "color.custom", "spec": ":ASP", "parameters": {"color": "#e03131"}})]
    assert calls("color #2f6fed /B") == [("viewer_apply", {"command_id": "color.custom", "spec": "/B", "parameters": {"color": "#2f6fed"}})]
    assert calls("color #fff")[0][1]["parameters"] == {"color": "#ffffff"}
    assert calls("color blue")[0][1]["spec"] == "all"


def test_view_focus_zoom_and_reset():
    assert calls("view") == [("viewer_apply", {"command_id": "view.reset"})]
    assert calls("view /B") == [("viewer_apply", {"command_id": "view.focus", "spec": "/B"})]
    assert calls("focus :ASP")[0][1]["command_id"] == "view.focus"
    assert calls("zoom /A")[0][1]["command_id"] == "view.zoom_to"
    assert calls("label :ASP")[0][1] == {"command_id": "representation.label", "spec": ":ASP"}


def test_analyses_select_first_when_they_are_given_a_target():
    assert calls("contacts") == [("analysis_run", {"kind": "contacts"})]
    assert calls("hbonds /A") == [("selection_select_spec", {"spec": "/A", "mode": "replace"}),
                                  ("analysis_run", {"kind": "hydrogen_bonds", "restrict_to_selection": True})]
    assert calls("clashes")[0][1]["kind"] == "clashes"


def test_undo_and_help():
    assert calls("undo") == [("undo_last", {})]
    assert calls("undo selection") == [("selection_undo", {})]
    assert calls("help") == []                                     # help is answered, it calls no tool


@pytest.mark.parametrize("text,fragment", [
    ("", "type a command"),
    ("frobnicate /A", "unknown command"),
    ("shw sticks", "did you mean"),
    ("show", "what to show"),
    ("show water", "not a representation"),
    ("select", "select what"),
    ("show bananas /A", "bananas"),
    ("color", "which colour"),
    ("color notacolour /A", "notacolour"),
    ("color #12 /A", "colour"),
    ("select /A:10-", "residue"),
    ("hbonds &", "spec"),
])
def test_a_wrong_command_explains_itself(text, fragment):
    with pytest.raises(CommandError) as caught:
        parse_command(text)
    assert fragment.lower() in str(caught.value).lower()


# --------------------------------------------------------------- running them


def test_select_runs_through_the_tools_and_reports_what_the_backend_holds(ctx):
    tools = build_tools(ctx)
    result = run_text(ctx, tools, "select /A:10-12")
    assert result["ok"], result
    assert len(ctx.service.selection.residue_ids) == 4 and len(ctx.service.selection.atom_indices) == 4 * ATOMS_PER_AA
    assert "4 residues" in result["lines"][0] and "20 atoms" in result["lines"][0]
    assert result["ui"][0]["selection"]["residue_ids"] == ctx.service.selection.residue_ids   # the shell is told what is held


def test_add_subtract_and_undo(ctx):
    tools = build_tools(ctx)
    run_text(ctx, tools, "select /B")
    run_text(ctx, tools, "select add /A:10")
    assert len(ctx.service.selection.residue_ids) == 6
    run_text(ctx, tools, "select subtract /B:10-11")
    assert len(ctx.service.selection.residue_ids) == 4
    assert run_text(ctx, tools, "undo")["ok"]
    assert len(ctx.service.selection.residue_ids) == 6
    run_text(ctx, tools, "select clear")
    assert ctx.service.selection.atom_indices == []


def test_selecting_nothing_by_mistake_is_a_failure_that_changes_nothing(ctx):
    tools = build_tools(ctx)
    run_text(ctx, tools, "select /B")
    held = list(ctx.service.selection.atom_indices)
    result = run_text(ctx, tools, "select /Z")
    assert not result["ok"] and "no chain Z" in result["lines"][0]
    assert ctx.service.selection.atom_indices == held             # a typo does not wipe the selection


def test_a_spec_targets_a_viewer_action_without_changing_the_selection(ctx):
    tools = build_tools(ctx)
    run_text(ctx, tools, "select /B")
    held = list(ctx.service.selection.atom_indices)
    result = run_text(ctx, tools, "color red :ASP")
    assert result["ok"], result
    action = result["ui"][0]["viewer_actions"][0]
    assert action["command_id"] == "color.custom" and action["parameters"] == {"color": "#e03131"}
    assert len(action["atoms"]) == ATOMS_PER_AA                   # the ASP's atoms, not the selection's
    assert ctx.service.selection.atom_indices == held


def test_a_scene_command_carries_no_atoms(ctx):
    result = run_text(ctx, build_tools(ctx), "view")
    assert result["ok"] and result["ui"][0]["viewer_actions"][0]["atoms"] == []


def test_everything_is_sent_as_the_whole_scene_not_as_a_list_of_every_atom(ctx):
    """`show cartoon` on a 95,000-atom capsid must not put 95,000 indices on the wire."""
    result = run_text(ctx, build_tools(ctx), "color red")
    assert result["ok"] and result["ui"][0]["viewer_actions"][0]["atoms"] == []
    assert "all" in result["lines"][0].lower() or "scene" in result["lines"][0].lower()


def test_a_viewer_command_that_is_not_available_for_that_target_says_why(ctx):
    result = run_text(ctx, build_tools(ctx), "show cartoon ions")        # a cartoon needs a polymer
    assert not result["ok"] and "polymer" in result["lines"][0]
    result = run_text(ctx, build_tools(ctx), "color plddt")              # not a predicted model
    assert not result["ok"] and "predicted" in result["lines"][0]


def test_hbonds_on_a_target_selects_it_then_runs_the_analysis(ctx):
    result = run_text(ctx, build_tools(ctx), "hbonds /A")
    assert result["ok"], result
    assert len(ctx.service.selection.residue_ids) == 12
    assert any("analysis" in effect for effect in result["ui"])


def test_help_lists_the_commands_and_runs_no_tool(ctx):
    result = run_text(ctx, build_tools(ctx), "help")
    text = "\n".join(result["lines"])
    assert result["ok"] and "select" in text and "color" in text and "show" in text and result["ui"] == []
    assert "select" in "\n".join(run_text(ctx, build_tools(ctx), "help select")["lines"])


def test_an_error_in_the_text_never_reaches_a_tool(ctx):
    result = run_text(ctx, build_tools(ctx), "frobnicate /A")
    assert not result["ok"] and "unknown command" in result["lines"][0].lower() and result["ui"] == []


# --------------------------------------------------------------- through the sidecar


def test_the_sidecar_runs_a_command_line_and_answers_a_missing_structure_politely(tmp_path, monkeypatch, pdb):  # noqa: F811
    import asyncio

    from titan.session.protocol import Request
    from titan.session.sidecar import Sidecar

    monkeypatch.setenv("TITAN_HOME", str(tmp_path / "home"))
    sidecar = Sidecar(emit=lambda line: None)
    before = asyncio.run(sidecar.handle(Request(id="1", method="command.run", params={"text": "select /A"})))
    assert before.ok and not before.result["ok"] and "structure" in before.result["lines"][0].lower()

    from test_copilot_sidecar import open_structure
    open_structure(sidecar, tmp_path, pdb)
    after = asyncio.run(sidecar.handle(Request(id="3", method="command.run", params={"text": "select /B:10-12"})))
    assert after.ok and after.result["ok"], after.result
    assert sidecar._workspace().selection.residue_ids and len(sidecar._workspace().selection.residue_ids) == 3
    assert after.result["ui"][0]["selection"]["residue_ids"] == sidecar._workspace().selection.residue_ids
    helped = asyncio.run(sidecar.handle(Request(id="4", method="command.run", params={"text": "help"})))
    assert helped.result["ok"] and any("select" in line for line in helped.result["lines"])


def test_knot_can_use_the_same_spec_language(ctx):  # noqa: F811
    tools = build_tools(ctx)
    result = execute(ctx, tools, "selection_select_spec", {"spec": "/A & ~water & ~ions", "mode": "replace"})
    assert result["status"] == "success" and result["residues"] == 6
    assert ctx.ui["selection"]["residue_ids"] == ctx.service.selection.residue_ids
    bad = execute(ctx, tools, "selection_select_spec", {"spec": "@CA"})
    assert bad["status"] == "failed" and "atom-level" in bad["error"]["message"]
    nothing = execute(ctx, tools, "selection_select_spec", {"spec": "/Z"})
    assert nothing["status"] == "failed" and len(ctx.service.selection.residue_ids) == 6      # untouched
    viewer = execute(ctx, tools, "viewer_apply", {"command_id": "color.custom", "spec": ":ASP", "parameters": {"color": "#112233"}})
    assert viewer["status"] == "dispatched" and viewer["atoms"] == ATOMS_PER_AA


def test_a_viewer_reply_names_the_command_without_the_menu_ellipsis(ctx):  # noqa: F811
    line = run_text(ctx, build_tools(ctx), "color red :ASP")["lines"][0]
    assert "…" not in line and line.startswith("Custom colour: sent for ")
