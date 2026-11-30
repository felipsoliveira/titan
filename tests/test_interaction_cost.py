"""Guards for the interaction-cost fixes (hover over a molecule used to cost more than rotating it).

Measured in headless Chrome with software GL (tools/hover_cost.py, tools/check_hover_pick.py), pointer drifting
slowly over the molecule, % of one core:  1crn 651 -> 30,  4hhb 1597 -> 126. Those need a browser, so these
tests only keep the three causes from being edited back in; check_hover_pick.py proves hover and click still
agree with the picture, also after the camera moved.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEWER = (ROOT / "viewer" / "index.html").read_text()
HOOK = (ROOT / "desktop" / "src" / "lib" / "useWorkspace.ts").read_text()

#: every engine method that can change what the id pass would draw
MUTATORS = [
    "setGeometry", "rebuildBonds", "setStates", "setDrawState", "setAtomStyles", "syncBondStyles", "setStyleTable",
    "syncBondDraw", "syncBondStates", "updatePositions", "setColours", "setMesh", "setCartoon",
    "updateCartoonPositions", "setCartoonColours", "setCartoonState", "setTube", "setLines", "setQuality", "setFog",
    "setSurface", "setTraceRadius", "draw", "pickSnapshot",
]


def method_body(name: str) -> str:
    match = re.search(r"(?m)^      " + name + r"\([^)]*\) \{\n(.*?)\n      \},?\n", VIEWER, re.S)
    assert match, f"engine method {name} not found"
    return match.group(1)


def test_every_scene_mutator_drops_the_cached_id_pass():
    for name in MUTATORS:
        assert method_body(name).lstrip().startswith("pickFresh = false;"), \
            f"{name} must clear pickFresh first, or hover would answer from a picture that no longer exists"


def test_pick_renders_only_when_the_cache_is_stale_and_a_click_never_reuses_it():
    pick = method_body("pick")
    assert "pick(x, y, width, height, scale, fresh)" in VIEWER
    assert "const reuse = !fresh && pickFresh && pickFreshW === w && pickFreshH === h;" in VIEWER
    assert "if (!reuse) {" in pick and "drawSpheres(true)" in pick
    # clicks and the test interface ask for a pass rendered now; only the hover service does not
    assert VIEWER.count("pick(px, py, true)") == 1
    assert VIEWER.count("pick(e.clientX - rect.left, e.clientY - rect.top, true)") == 1
    assert "const hit = pick(point.x, point.y);" in VIEWER


def test_the_tooltip_is_written_when_the_atom_changes_not_on_every_pointer_move():
    service = VIEWER.split("function serviceHover()")[1].split("function pick(")[0]
    assert "tipId !== tooltipFor" in service and "tooltipFor = tipId" in service
    assert service.count("tip.style.left") == 1 and "if (!shown || tipId !== tooltipFor)" in service
    tooltip_css = re.search(r"\.tooltip \{[^}]*\}", VIEWER)
    assert tooltip_css and "transition" not in tooltip_css.group(0)


def test_the_workspace_state_does_not_rerender_the_app_for_a_hover_the_drawing_cannot_show():
    assert "const changed = (Object.keys(next) as (keyof WorkspaceUi)[]).some" in HOOK
    assert "return changed ? { ...current, ...next } : current;" in HOOK
    note = HOOK.split("const noteHover")[1].split("/** Programmatic camera")[0]
    assert "current.depiction?.atoms.some" in note and "return next === current.hoveredAtom ? current" in note


def test_the_shell_copy_of_the_viewer_is_the_one_that_was_edited():
    assert (ROOT / "desktop" / "public" / "orbit.html").read_text() == VIEWER
