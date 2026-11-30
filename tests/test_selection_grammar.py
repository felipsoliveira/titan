"""The selection grammar, driven in a browser and checked in the source.

**The old grammar hid the meaning of a click inside a held key.** A plain click
took an atom, Ctrl-click took its residue, and nothing on screen said which was
about to happen. It is replaced by a persistent level — Atom or Residue — that
is shown, toggled deliberately, and *read* by clicks rather than set by them.

The behavioural half of this file runs `tools/probe_selection.mjs` in a real
browser. It is headless and it runs by default, unlike the windowed gate: which
key toggles what, what a click resolves to and what survives a geometry rebuild
are all logic, and none of it needs a compositor. A grammar this central should
not be guarded only by a test somebody has to opt into.

The static half guards the shape the behaviour depends on — that no pointer
handler consults Ctrl, that the level is never written by a click, that the
selection is held as stable ids.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from test_viewer_contract import strip_comments

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "index.html"
PROBE = ROOT / "tools" / "probe_selection.mjs"

CHROME = shutil.which("google-chrome") or shutil.which("chromium")
NODE = shutil.which("node")


@pytest.fixture(scope="module")
def source() -> str:
    return strip_comments(VIEWER.read_text())


# ------------------------------------------------------------- behavioural


def geometry_fixture(tmp_path: Path) -> Path:
    from titan.structure.snapshot import read_snapshot
    from titan.workspace.geometry import build_geometry

    payload = build_geometry(
        read_snapshot(ROOT / "tests" / "fixtures" / "inspector" / "small_protein.pdb")
    )
    path = tmp_path / "geometry.json"
    path.write_text(payload.model_dump_json())
    return path


@pytest.mark.skipif(
    not (CHROME and NODE), reason="needs Chrome and Node to drive the grammar"
)
@pytest.mark.slow
def test_the_selection_grammar_holds_in_a_browser(tmp_path):
    """Every rule of the grammar, through the listeners a user reaches.

    Nothing here calls a selection function directly. Keys are dispatched at
    `window` and clicks are `PointerEvent`s on the canvas, so a check that
    Ctrl+C does not toggle the level is a statement about the handler chain
    rather than about a function it happens to call.
    """
    payload = geometry_fixture(tmp_path)
    environment = dict(os.environ)
    environment.setdefault("DISPLAY", ":1")

    result = subprocess.run(
        [
            NODE, str(PROBE), "--json",
            "--url", f"file://{VIEWER}?titan-test-api=1",
            "--geometry", str(payload),
        ],
        capture_output=True, text=True, timeout=300, env=environment,
    )
    assert result.stdout.strip(), (
        f"the selection probe produced nothing: {result.stderr[-2000:]}"
    )
    report = json.loads(result.stdout)

    failed = [c for c in report["checks"] if not c["passed"]]
    assert not failed, "\n".join(
        f"  - {c['name']}: {c['detail']}" for c in failed
    )
    assert report["passed"] + report["failed"] == report["total"]
    assert report["total"] >= 25, "the grammar lost checks; it should only gain them"
    assert result.returncode == 0


ACCEPTANCE = ROOT / "tools" / "probe_selection_script.mjs"


@pytest.mark.skipif(
    not (CHROME and NODE), reason="needs Chrome and Node to drive the grammar"
)
@pytest.mark.slow
def test_the_acceptance_script_a_user_wrote(tmp_path):
    """The exact sequence the grammar was accepted on, step for step.

    Click CA, click O, Shift-click N, Shift-click N again; Ctrl tap; click a
    residue, Shift-click a distant one, Shift-click it again; Ctrl tap back.

    Distinct from the probe above in two ways that matter. It drives
    `Input.dispatchMouseEvent` and `Input.dispatchKeyEvent` — the browser's own
    input pipeline, with its own hit testing and its own modifier state —
    rather than DOM events on an element, because both defects this grammar has
    had were upstream of the listener. And it clicks atoms *by name*, verified
    front-most in the id buffer and under no panel, so "click CA then O then N"
    means those three atoms and not whatever the camera was pointed at.

    It also asserts what the panel *says*. The grammar was correct while the
    panel described only the last-clicked thing, so Shift-clicking a second
    residue read as having replaced the first.
    """
    payload = geometry_fixture(tmp_path)
    environment = dict(os.environ)
    environment.setdefault("DISPLAY", ":1")

    result = subprocess.run(
        [
            NODE, str(ACCEPTANCE), "--headless",
            "--url", f"file://{VIEWER}?titan-test-api=1",
            "--geometry", str(payload),
            "--out", str(tmp_path / "shots"),
        ],
        capture_output=True, text=True, timeout=420, env=environment,
    )
    assert result.stdout.strip(), (
        f"the acceptance script produced nothing: {result.stderr[-2000:]}"
    )
    report = json.loads(result.stdout)
    assert not report.get("error"), report["error"]
    assert report.get("renderer") == "webgl2", (
        "the page fell back to Canvas 2D; nothing below is about the renderer"
    )

    failed = [s for s in report["steps"] if not s["ok"]]
    assert not failed, "\n".join(
        f"  - {s['name']}\n      expected {s['expected']}\n      got {s['actual']}"
        for s in failed
    )
    assert len(report["steps"]) >= 20


# ------------------------------------------------------------------ static


def test_a_multi_selection_says_how_many_things_are_in_it(source: str):
    """The panel described the primary and nothing else.

    Shift-click a second residue and it swapped wholesale to the new one: the
    viewport outlined both, the panel named one, and the only honest reading of
    that is that the first was dropped. The count is the one part of a
    Shift-click the picture cannot give you.
    """
    body = source[source.index("function renderSelection()"):]
    body = body[: body.index("function renderLegend")]
    assert "manyAtoms" in body and "manyResidues" in body, (
        "the panel no longer distinguishes a multi-selection from a single one"
    )
    # The wording is assembled from the count and the unit, so the sentence is
    # not a literal to grep for. What the panel actually renders is asserted by
    # `test_the_acceptance_script_a_user_wrote`, which reads the live DOM.
    assert "${unit}${count === 1 ? '' : 's'} selected" in body
    assert "selectedResidues = state.selectionIds" in body, (
        "the residue count is being derived from the atoms again; two whole "
        "residues and two atoms of one residue are different selections"
    )


def test_no_pointer_handler_consults_ctrl(source: str):
    """The defect, stated as a property of the file.

    `ctrlKey` may still be read for camera or menu purposes, but never inside
    the branch that decides what a click selects. This is the assertion that
    fails if someone reintroduces "hold Ctrl to take the residue".
    """
    body = source[source.index("canvas.addEventListener('pointerup'"):]
    body = body[: body.index("canvas.addEventListener('pointercancel'")]

    assert "ctrlKey" not in body, "a pointer handler decides selection from Ctrl again"
    assert "metaKey" not in body
    assert "promoteToResidue" not in source
    # Shift is the one modifier a click still reads, and only to add or remove.
    assert "mode: e.shiftKey ? 'toggle' : 'replace'" in body


def test_a_click_reads_the_level_and_never_writes_it(source: str):
    """A click resolving at a level is not a click choosing one."""
    body = source[source.index("function selectAtom(atomId, options)"):]
    body = body[: body.index("function commitSelection")]
    assert "state.selectionLevel =" not in body

    # And the default must be the session's mode, not a hardcoded 'atom'. That
    # exact default made Residue mode select one atom while the control said
    # Residue, which is the whole failure the mode exists to prevent.
    assert "options.level," in body
    assert "options.level || 'atom'" not in body

    resolve = source[source.index("function resolveSelection(sceneIndex, level, mode)"):]
    resolve = resolve[: resolve.index("function clearSelection")]
    assert "level || state.selectionLevel" in resolve
    assert "state.selectionLevel =" not in resolve


def test_the_level_survives_clearing(source: str):
    """A mode the user chose is not a property of what was selected."""
    body = source[source.index("function clearSelection()"):]
    body = body[: body.index("function labelPriority")]
    assert "state.selectionLevel" not in body, (
        "clearing the selection resets the mode again"
    )
    assert "state.selectionIds = emptySelectionIds()" in body


def test_only_two_levels_are_offered(source: str):
    assert "const SELECTION_LEVELS = ['atom', 'residue']" in source
    # `set` stays as an internal level for an explicit set handed over by a
    # finding; it must not be reachable through the protocol.
    schema = source[source.index("set_selection_level: {"):]
    schema = schema[: schema.index("set_picking_owner")]
    assert "level: 'selection_level'" in schema


def test_the_ctrl_tap_is_a_tap_and_not_a_modifier(source: str):
    """The cancel rules are the gesture; without them it is a hair trigger."""
    body = source[source.index("let levelTapCandidate = false;"):]
    body = body[: body.index("window.addEventListener('keydown', (e) => {\n    if (e.ctrlKey")]

    assert "if (e.repeat) return;" in body, "auto-repeat is not ignored"
    assert "cancelLevelTap();" in body, "another key does not cancel the candidate"
    assert "state.pickingOwner" in body, "a tool does not suppress the toggle"
    for gesture in ("pointerdown", "pointerup", "wheel", "contextmenu"):
        assert gesture in body, f"{gesture} does not cancel the candidate"
    assert "'blur'" in body


def test_the_selection_is_held_as_stable_identifiers(source: str):
    """Indices belong to the geometry currently uploaded; ids do not.

    A selection keyed on scene indices silently pointed at different atoms
    after a detail-tier switch, a trajectory frame or any rebuild.
    """
    assert "function emptySelectionIds()" in source
    assert "function syncSelectionIndices()" in source

    body = source[source.index("function syncSelectionIndices()"):]
    body = body[: body.index("function entityAtLevel")]
    assert "atomIndexOf(id)" in body
    assert "state.selectionAtoms = members.length ? members : null" in body

    # And it is rebuilt wherever geometry is replaced, or the ids would be
    # correct while the picture showed the old set.
    assert source.count("syncSelectionIndices();") >= 3


def test_the_level_is_visible_in_the_viewport(source: str):
    """A persistent hidden mode would be worse than a held key."""
    assert 'id="levelHud"' in source
    body = source[source.index("function renderSelectionLevel()"):]
    body = body[: body.index("function residueAtomIndices")]
    assert "aria-pressed" in body
    assert "RESIDUE" in body and "ATOM" in body


def test_a_tool_can_own_the_picking_stream(source: str):
    """Measure collects atoms whatever the mode says, without changing it."""
    body = source[source.index("canvas.addEventListener('pointerup'"):]
    body = body[: body.index("canvas.addEventListener('pointercancel'")]
    assert "if (state.pickingOwner)" in body
    assert "orbitEmit('tool_pick'" in body
    # The user's level is not touched by a tool taking over.
    owner = source[source.index("case 'set_picking_owner':"):]
    owner = owner[: owner.index("case 'select_residue':")]
    assert "state.selectionLevel" not in owner


def test_escape_peels_one_layer_at_a_time(source: str):
    body = source[source.index("if (e.key !== 'Escape') return;"):]
    body = body[: body.index("const drop = el('drop');")]
    assert body.index("state.pickingOwner") < body.index("clearSelection()"), (
        "Escape clears the selection before cancelling the active tool"
    )
    assert "state.selectionIds && state.selectionIds.atoms.size" in body


def test_a_scene_index_never_crosses_out_of_the_viewer(source: str):
    """A scene index is meaningless outside the viewer, and resolves silently.

    It addresses whatever the viewer is *currently holding*, and that moves
    with the detail tier. Measured on the 202-atom inspector fixture: at tier
    `all`, payload index 52 is CB of LEU A/7; at tier `backbone` the same index
    is N of GLU A/14, and `topology_index[52]` is 108. The backend indexes the
    file, so a click sent as a scene index named a different atom entirely —
    with no error anywhere, because both numbers are valid indices and neither
    side can tell it was handed the other one's.

    Every event that leaves the renderer for something that indexes the file
    therefore carries `topology_atom_index` beside `scene_atom_index`, and the
    two are never conflated.
    """
    for emitter in ("atom_selected", "context_menu_requested", "tool_pick"):
        block = source[source.index(f"orbitEmit('{emitter}'"):]
        block = block[: block.index("});")]
        assert "scene_atom_index" in block, f"{emitter} lost its scene index"
        assert "topology_atom_index" in block, (
            f"{emitter} crosses the boundary with a scene index alone; it "
            "names a different atom the moment the tier is not `all`"
        )

    # And the atom objects carry it, or the emitters have nothing to send.
    assert "topologyIndex: decodeBuffer(payload.topology_index)" in source
    assert "topology_index: decoded.topologyIndex" in source

    # Both routes, not just the fast one. `loadScene` calls `useStructure`,
    # which *replaces* the atoms `loadGeometry` built — so a scene whose atoms
    # lack the field silently reverts the whole fix the moment Inspect
    # finishes, which is what made this invisible in the app while the
    # renderer, tested alone in a browser, was correct. The backend half is
    # `test_both_routes_agree_about_the_file_index`; this is the alarm for a
    # scene written before it.
    body = source[source.index("function useStructure(which)"):]
    body = body[: body.index("function uploadStructure")]
    assert "topology_index === undefined" in body and "console.warn" in body, (
        "useStructure installs scene atoms without checking they carry the "
        "file's index; a -1 here is indistinguishable from a scene index"
    )



# ------------------------------------------- the right button acts, not selects


def test_the_right_button_does_not_replace_an_existing_selection():
    """A menu about the selection may not first destroy the selection.

    The shell selected whatever was under the cursor and *then* opened the
    menu, so a selection built up over several clicks was replaced by the one
    entity under the pointer before a single command could run on it. The user
    reported it as the right button selecting when its job is to act.

    Neither reference behaves that way. ChimeraX selects with Ctrl-click and
    Shift-Ctrl-click and leaves the right button as a mouse mode; Mol* gives
    the right button to centre-and-zoom; PyMOL's action menus hang off
    `(sele)`. The one case that still selects is the one where refusing to
    would open a menu with nothing to act on: nothing selected *and* the click
    landed on an atom.
    """
    app = (ROOT / "desktop" / "src" / "App.tsx").read_text()
    branch = app[app.index('event.type === "context_menu_requested"'):]
    branch = branch[: branch.index('} else if (event.type ===')]

    assert "selectionAtomsRef.current.size > 0" in branch, (
        "the right button no longer asks whether anything is selected, so it "
        "is free to replace one that exists"
    )
    call = branch[branch.index("ws.select("):]
    guard = branch[: branch.index("ws.select(")]
    assert "if (!hasSelection" in guard, (
        "the right button selects unconditionally again; a menu about the "
        "selection must not begin by replacing it"
    )
    assert "ws.openMenu" in call, "the menu is no longer opened"


def test_the_live_selection_is_readable_from_the_stable_orbit_handler():
    """A ref, for the same reason the level needs one.

    `onOrbitEvent` has an empty dependency list on purpose, so anything it
    reads from the closure is frozen at the first render. "Is anything
    selected" frozen at `false` is exactly the state in which the right button
    starts stealing the selection again, and it would do it silently.
    """
    app = (ROOT / "desktop" / "src" / "App.tsx").read_text()
    assert "const selectionAtomsRef = useRef<Set<number>>(new Set());" in app, (
        "the selection is read from the closure again, where it is frozen at "
        "the first render"
    )
    assert "selectionAtomsRef.current = new Set(ws.ui.selection?.atom_indices ?? []);" in app, (
        "the ref is no longer mirrored from the backend's selection, so the "
        "two disagree about what is selected"
    )


# ------------------------------------------------ the inspector rail is tabbed


def test_the_inspector_shows_one_panel_at_a_time():
    """The rail stacked thirteen sections, five of them always rendered.

    Atom and Residue were *both* present on every selection — the level only
    reordered them — so one click produced two headed sections describing it.
    The 2D drawing was eighth in the column, below the fold on any ordinary
    window, which is why it read as missing with its tool switched on.

    Asserted as "App no longer stacks them itself": the panels are handed to
    `InspectorTabs` as tab bodies, and the component renders one.
    """
    app = (ROOT / "desktop" / "src" / "App.tsx").read_text()
    assert "<InspectorTabs" in app, "the inspector rail is a flat column again"
    for slot in ("about=", "depictionBody=", "measureBody=", "findingsBody=",
                 "sequenceBody=", "hierarchyBody="):
        assert slot in app, f"{slot} is gone; that tab has nothing to show"

    tabs = (ROOT / "desktop" / "src" / "components" / "InspectorTabs.tsx").read_text()
    # One body, chosen by the active tab — not every body rendered and hidden.
    assert "}[active]" in tabs, (
        "every tab body is rendered and the inactive ones merely hidden, which "
        "is the stacked column again with extra steps"
    )


def test_the_identity_card_chooses_one_level_rather_than_showing_both():
    """The header is the one thing that must not contradict the toolbar.

    Leading with "Atom · CB" after the user switched to Residue mode and
    clicked a residue says the mode did not take. The tab *body* still offers
    both — an atom's identity and its residue's are both worth having — but the
    card picks the one the mode asked for.
    """
    tabs = (ROOT / "desktop" / "src" / "components" / "InspectorTabs.tsx").read_text()
    assert 'selectionLevel === "residue" && residue' in tabs, (
        "the identity card no longer reads the selection level"
    )


def test_the_identity_card_carries_both_atom_indices():
    """The instrument for the scene-route bug, where a user can see it.

    A click that names a different atom in the panel than the viewport tagged
    is the standing defect behind "the hitbox is off" and "the wrong residue
    appears". The two indices disagreeing is the reading that says so, and it
    was four sections down inside a panel nobody scrolled to.
    """
    tabs = (ROOT / "desktop" / "src" / "components" / "InspectorTabs.tsx").read_text()
    header = tabs[tabs.index("function Identity("):]
    header = header[: header.index("export function InspectorTabs")]
    assert "scene_index" in header and "topology_index" in header, (
        "the identity card dropped one of the two indices, so a scene-route "
        "mis-target is invisible again"
    )
