"""The surface wears the atoms' colours, and follows them when they change.

A surface painted one pale tint carries no information and ignores `color red`. Here the viewport colours each vertex from
the atom the backend says it belongs to, and rewrites that one buffer whenever the atoms are recoloured or the change is
undone. Measured in a real WebGL renderer, from the pixels.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "index.html"
PROBE = ROOT / "tools" / "probe_surface_colour.mjs"
CHROME = shutil.which("google-chrome") or shutil.which("chromium")
NODE = shutil.which("node")


def test_the_mesh_follows_atom_colours_by_default():
    text = VIEWER.read_text(encoding="utf-8")
    assert "surfaceUniformColour: false," in text, "a uniform tint ignores the atoms' colours"
    assert "recolourMesh(colours)" in text and "this.recolourMesh(colours);" in text
    assert "atoms: payload.atom_index ? decode(payload.atom_index) : null," in text
    assert (ROOT / "desktop" / "public" / "orbit.html").read_bytes() == VIEWER.read_bytes()


@pytest.mark.skipif(not (CHROME and NODE), reason="needs Chrome and Node to drive a real renderer")
@pytest.mark.slow
def test_a_real_renderer_recolours_the_surface_with_the_atoms(tmp_path):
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
