"""The inspector rail must not collapse its own contents.

It was a scrolling flex column whose children could shrink, so the tab block was squeezed to 0 px and
3,800 px of findings printed over the run panel below it. These are source-level guards, in the style of
test_viewer_contract: the layout itself was measured in a browser (tools/web_harness.py), these keep the
three rules that fixed it from being edited away.
"""
from __future__ import annotations

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "desktop" / "src"
CSS = (SRC / "styles.css").read_text()
APP = (SRC / "App.tsx").read_text()
TABS = (SRC / "components" / "InspectorTabs.tsx").read_text()


def rule(selector: str) -> str:
    """The last declaration block for exactly this selector (later rules win)."""
    blocks = re.findall(r"(?m)^" + re.escape(selector) + r"\s*\{([^}]*)\}", CSS)
    assert blocks, f"no CSS rule for {selector}"
    return blocks[-1]


def test_rail_children_do_not_shrink():
    assert "flex: none" in rule(".rail > *")


def test_under_inspect_the_header_stays_and_only_the_tab_body_scrolls():
    assert 'selectedStep === "inspect" ? " rail-inspect"' in APP
    assert "overflow: hidden" in rule(".rail.rail-inspect")
    assert "min-height: 0" in rule(".rail.rail-inspect > .inspector-tabs")
    body = rule(".inspector-tabbody")
    assert "overflow-y: auto" in body and "min-height: 0" in body


def test_the_run_record_is_a_tab_and_the_diagnostics_are_declared_once():
    assert '{ id: "run", label: "Run" }' in TABS
    assert APP.count("<DiagnosticList") == 1 and APP.count("<StepPanel") == 1
    assert "runBody={<>{stepPanel}{diagnosticList}</>}" in APP
    # on every other step they still follow the step's own panel
    assert 'selectedStep !== "inspect" && <>{stepPanel}{diagnosticList}</>' in APP


def test_explore_opens_the_section_that_matches_the_selection_mode():
    assert 'open={selectionLevel === "residue"}' in APP
    assert 'open={selectionLevel !== "residue"}' in APP


def test_toolbar_sequence_tree_and_2d_open_their_tab_instead_of_a_flag_nobody_reads():
    """They toggled `panels.sequence` etc., which nothing consumed once the inspector became tabs: three
    buttons that looked live and did nothing. The open tab is now the shell's state and the buttons' pressed
    state is derived from it."""
    assert "setPanels" not in APP and "panels.sequence" not in APP and "panels.hierarchy" not in APP
    assert 'sequenceOpen: inspectorTab === "sequence"' in APP
    assert 'hierarchyOpen: inspectorTab === "hierarchy"' in APP
    assert 'depictionOpen: inspectorTab === "depiction"' in APP
    assert "active={inspectorTab}" in APP and "onActive={setInspectorTab}" in APP
    assert "useState" not in TABS.split("export function InspectorTabs")[1].split("return (")[0]


def test_the_inspector_rail_starts_compact_and_leaves_room_for_the_viewport():
    assert "window.innerWidth * 0.23" in APP
    assert "initial: 150" in APP
    assert "min: 260, max: 560" in APP


def test_the_toolbar_is_a_single_compact_row():
    toolbar = rule(".toolbar")
    tool = rule(".tool")
    assert "flex-wrap: nowrap" in toolbar
    assert "overflow-x: auto" in toolbar
    assert "min-height: 38px" in toolbar
    assert "min-width: 48px" in tool
    assert "flex-direction: row" in tool


def test_the_workspace_rail_uses_compact_spacing():
    rail = rule(".rail")
    assert "padding: 10px" in rail
    assert "gap: 10px" in rail
