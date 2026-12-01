"""The mouse wheel is a section through the structure (PyMOL's slab), and nothing fades.

Two complaints produced this. A protein "that was not there" on opening: fog began at 1.4 radii from the camera and the
camera opens at 2.6, so the far half of every structure was drawn 40-80% of the way to the background colour from the
first frame. And "it disappears as I zoom out": the same fog, reached by moving back. Both are gone: fog is off, the
wheel moves a front clipping plane through the atoms, and zoom is Ctrl-wheel or a pinch.

The behaviour is measured in a real WebGL renderer by `tools/probe_slab.mjs` (molecule pixels after each gesture, spheres as
well as the ribbon, because impostor spheres write their own depth and a plain near plane would not cut them). The source
checks below hold the pieces that make it true.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "index.html"
PROBE = ROOT / "tools" / "probe_slab.mjs"
CHROME = shutil.which("google-chrome") or shutil.which("chromium")
NODE = shutil.which("node")


def source() -> str:
    return VIEWER.read_text(encoding="utf-8")


def test_fog_is_off_by_default():
    assert "fogEnabled: false," in source()
    assert "fogEnabled: true," not in source()


def test_the_plain_wheel_moves_the_slab_and_ctrl_wheel_zooms():
    text = source()
    wheel = text[text.index("const onWheel = (e) => {"):text.index("canvas.addEventListener('wheel', onWheel")]
    assert "if (e.ctrlKey)" in wheel and "dollyCamera(" in wheel
    assert "slabCamera(-rolled / 100)" in wheel
    assert "if (e.altKey) slabBackCamera(-rolled / 100);" in wheel         # the rear plane
    # without WebGL there is no depth buffer to cut, so the wheel must not become a no-op there
    assert "if (!glReady) { dollyCamera(" in wheel
    # the chip sits over the canvas and must not swallow the wheel
    assert "getElementById('slabChip')?.addEventListener('wheel', onWheel" in text


def test_impostors_are_cut_in_their_own_shader_and_not_only_by_the_projection():
    text = source()
    assert text.count("uniform float uSlabNear;") == 2        # the sphere pass and the surface depth pass
    assert "float sectionDepth = uHaloPass > 0 ? -vCentreView.z : -surface.z;" in text
    assert "if (uSlabNear > 0.0 && sectionDepth < uSlabNear) discard;" in text
    assert "if (uSlabNear > 0.0 && -surface.z < uSlabNear) discard;" in text
    # and from behind: the same two places, the same way
    assert text.count("uniform float uSlabFar;") == 2
    assert "if (uSlabFar > 0.0 && sectionDepth > uSlabFar) discard;" in text
    assert "if (uSlabFar > 0.0 && -surface.z > uSlabFar) discard;" in text
    # the billboard sits behind the sphere, or a sphere whose centre is cut would vanish with its far half still showing
    assert text.count("centreView.z - quadBack") == 2


def test_a_new_structure_or_a_camera_reset_removes_the_cut():
    text = source()
    assert "function loadScene(scene) {\n    state.slab = 0; state.slabBack = 0;" in text
    assert "function loadGeometry(payload) {\n    state.slab = 0; state.slabBack = 0;" in text
    assert text.count("state.slab = 0; state.slabBack = 0;\n        state.targetZoom = 1;") == 2     # view.reset and reset_camera


def test_the_shipped_copy_matches_the_source():
    assert (ROOT / "desktop" / "public" / "orbit.html").read_bytes() == VIEWER.read_bytes()


def test_the_navigation_hint_says_what_the_wheel_does_now():
    app = (ROOT / "desktop" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "Scroll to zoom" not in app
    assert "Ctrl-wheel or pinch to zoom" in app


@pytest.mark.skipif(not (CHROME and NODE), reason="needs Chrome and Node to drive a real renderer")
@pytest.mark.slow
def test_the_wheel_cuts_in_a_real_webgl_renderer(tmp_path):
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


def test_the_hint_names_the_rear_plane_and_the_right_button():
    app = (ROOT / "desktop" / "src" / "App.tsx").read_text(encoding="utf-8")
    assert "Right-drag to zoom" in app and "Alt-wheel the back" in app
    assert "MODE_ZOOM" in source() and "dollyCamera(-dy / 50, false)" in source()
