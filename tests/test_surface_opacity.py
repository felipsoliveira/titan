"""A translucent surface must still look like one surface.

Three things made moving the opacity slider look wrong, each measured in a real WebGL renderer by the probe:

* the slider sends `set_surface` with `enabled: true` on every move, and that switched the screen-space preview back on
  over the built mesh, so two different surfaces were drawn on top of each other;
* the colour blend also blended the canvas's own alpha, so a pixel painted at 0.55 left the canvas at 0.56 and the page behind
  it showed through (a surface that changed colour against the window instead of fading);
* a translucent mesh was blended in index order, so where a pocket stacks two layers they came out in whatever order the
  triangles happened to have. It now writes depth first and blends only the nearest layer, once.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "index.html"
PROBE = ROOT / "tools" / "probe_surface_opacity.mjs"
CHROME = shutil.which("google-chrome") or shutil.which("chromium")
NODE = shutil.which("node")


def test_the_mesh_owns_the_surface_and_the_blend_leaves_the_canvas_opaque():
    text = VIEWER.read_text(encoding="utf-8")
    assert "const preview = wanted && scene.meshIndexCount === 0;" in text
    assert "gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);" in text
    assert "gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);" not in text[text.index("function beginPass"):][:900]
    assert "colourless: true" in text and "gl.depthFunc(gl.EQUAL);" in text
    assert (ROOT / "desktop" / "public" / "orbit.html").read_bytes() == VIEWER.read_bytes()


@pytest.mark.skipif(not (CHROME and NODE), reason="needs Chrome and Node to drive a real renderer")
@pytest.mark.slow
def test_a_real_renderer_keeps_one_opaque_translucent_surface(tmp_path):
    from titan.structure.snapshot import read_snapshot
    from titan.workspace.geometry import build_geometry
    from titan.workspace.service import WorkspaceService

    payload = build_geometry(read_snapshot(ROOT / "tests" / "fixtures" / "inspector" / "beta_protein_g.pdb"))
    surface = WorkspaceService(payload).surface(selection_only=False, spacing=0.6)
    geometry, mesh = tmp_path / "geometry.json", tmp_path / "surface.json"
    geometry.write_text(payload.model_dump_json())
    mesh.write_text(surface.model_dump_json())
    result = subprocess.run(
        [NODE, str(PROBE), "--geometry", str(geometry), "--surface", str(mesh), "--url", f"file://{VIEWER}?titan-test-api=1"],
        capture_output=True, text=True, timeout=300, cwd=ROOT,
    )
    assert result.stdout.strip(), f"the probe produced nothing: {result.stderr[-1500:]}"
    report = json.loads(result.stdout)
    failures = [f"{step['name']}: {step['detail']}" for step in report["steps"] if not step["ok"]]
    assert not failures, "\n".join(failures)
