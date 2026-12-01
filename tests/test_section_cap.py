"""A section plane through a ribbon leaves a solid cut, not a hollow tube.

The planes cut triangles in hardware; with back faces culled the ribbon becomes an open shell and the eye looks through
the cut. While a plane is cutting, the cartoon pass keeps its back faces and paints them flat as a cap.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "index.html"
PROBE = ROOT / "tools" / "probe_slab_cap.mjs"
CHROME = shutil.which("google-chrome") or shutil.which("chromium")
NODE = shutil.which("node")


def test_the_cartoon_pass_draws_its_inside_only_while_a_plane_cuts():
    text = VIEWER.read_text(encoding="utf-8")
    assert "uniform int uCapSection;" in text
    assert "if (uCapSection == 1 && !gl_FrontFacing)" in text
    assert "const cutting = style.sectionCaps && (camera.slabNear > 0 || camera.slabFar > 0);" in text
    assert (ROOT / "desktop" / "public" / "orbit.html").read_bytes() == VIEWER.read_bytes()


@pytest.mark.skipif(not (CHROME and NODE), reason="needs Chrome and Node to drive a real renderer")
@pytest.mark.slow
def test_a_real_renderer_fills_the_cut(tmp_path):
    from titan.structure.snapshot import read_snapshot
    from titan.workspace.geometry import build_geometry

    geometry = tmp_path / "geometry.json"
    geometry.write_text(build_geometry(read_snapshot(ROOT / "tests" / "fixtures" / "inspector" / "beta_protein_g.pdb")).model_dump_json())
    result = subprocess.run(
        [NODE, str(PROBE), "--geometry", str(geometry), "--url", f"file://{VIEWER}?titan-test-api=1"],
        capture_output=True, text=True, timeout=300, cwd=ROOT,
    )
    assert result.stdout.strip(), f"the probe produced nothing: {result.stderr[-1500:]}"
    failures = [f"{s['name']}: {s['detail']}" for s in json.loads(result.stdout)["steps"] if not s["ok"]]
    assert not failures, "\n".join(failures)
