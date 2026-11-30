"""Selecting marks. It does not zoom, re-centre or change the scene.

The viewer already refuses to draw anything for a selection; what moved the camera was the shell: a preference called
"Focus on selection" that was on by default, and a click in the 2D drawing that asked the renderer to focus. Framing is
still there, as something the user asks for (the Focus button, F, double-click on the sequence), never as a side effect.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = (ROOT / "desktop" / "src" / "lib" / "useWorkspace.ts").read_text(encoding="utf-8")
APP = (ROOT / "desktop" / "src" / "App.tsx").read_text(encoding="utf-8")
VIEWER = (ROOT / "viewer" / "index.html").read_text(encoding="utf-8")


def test_the_preference_is_off_until_the_user_turns_it_on():
    assert "const focusPreference = useRef(false);" in WORKSPACE
    assert "focusOnSelection: false, measurements: []" in WORKSPACE, "the initial state must agree with the ref"


def test_a_click_in_the_2d_drawing_selects_without_asking_the_renderer_to_focus():
    body = WORKSPACE[WORKSPACE.index("const selectFromDepiction"):WORKSPACE.index("const selectFromDepiction") + 700]
    assert "focus: options.focus === true," in body and "options.focus !== false" not in body


def test_a_selection_the_shell_sends_does_not_carry_a_focus_command_unless_asked():
    start = WORKSPACE.index("const { selection, menu } = await workspace.select(params);")
    select = WORKSPACE[start:start + 1200]
    assert "focusPreference.current &&" in select and "view.focus" in select, \
        "the one place a selection may frame is behind the preference"
    assert WORKSPACE.count("\"view.focus\"") == 1 + WORKSPACE.count("command_id: \"view.focus\"") - 1


def test_the_explicit_ways_to_frame_are_still_there():
    assert "onFocus={(residueId)" in APP and "ws.focusAtoms" in APP
    assert "'F'" in VIEWER or "KeyF" in VIEWER or "key === 'f'" in VIEWER.lower()


def test_the_renderer_never_frames_on_an_ordinary_click():
    # the three places the viewport selects from a pointer all say focus: false
    assert VIEWER.count("focus: false,") >= 3
    assert "if (options.focus === true) focusSelection(state.selectionAtoms);" in VIEWER
