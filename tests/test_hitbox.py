"""Where an atom is, against where it can be clicked.

The report was "selection is hard to hit, and worse after Run Inspect". Two
causes were found by reading and fixed before anything was measured again:

- `representationBase` survived a structure swap sized to the **old** atom
  count. Past its end `base[i]` is `undefined`, so `draw[i]` became 1 —
  present, not drawn by the representation — while the pick pass accepts
  anything at or above 0.5. Invisible-but-clickable geometry, sitting in front
  of the atoms a user was aiming at.
- an inspection scene replaced the structure and threw away every bond in it,
  which is a different defect with the same trigger.

This module re-measures with both gone. It is a *measurement* under test as
much as a renderer: the first attempt at it timed out, and the second returned
a clean zero for a reason that had nothing to do with the renderer being right.

**Why the earlier measurement timed out.** It used `locateAtom`, which spirals
out from the projected centre and renders the id pass again at every pixel of
the search — 169 renders for a 13x13 scan of one atom, over every atom in the
structure. `measureHitboxes` renders the id buffer once and reads every atom's
footprint out of it in a single pass, so the whole structure costs one render.

**Why the first metric was wrong.** It measured the distance from an atom's
projected centre to the centroid of its visible pixels. A half-occluded sphere
is a crescent whose centroid is nowhere near its centre, so `spheres` scored a
27-pixel mean error with nothing whatever wrong. Occlusion is now a separate
outcome from error, which is the only way either number means anything.

**Why the control step exists.** Every representation reports zero unreachable
atoms. That is the answer we wanted, which makes it the answer to distrust — an
instrument that always says zero says nothing. So the probe also points the
same instrument at a case whose answer is known: with every atom hidden, every
atom must be unreachable. If that step passes and the measurements are zero,
the zero is a fact about the renderer.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "tools" / "probe_hitbox.mjs"

CHROME = shutil.which("google-chrome") or shutil.which("chromium")
NODE = shutil.which("node")

#: Protein G: 436 atoms, one chain, four strands and a helix. Enough depth for
#: real occlusion — under spheres, 402 of the 436 are behind something — which
#: is what makes the separation of "covered" from "unreachable" load-bearing.
FIXTURE = ROOT / "tests" / "fixtures" / "inspector" / "beta_protein_g.pdb"


def payloads(tmp_path: Path) -> tuple[Path, Path]:
    """The same structure down both routes the application uses.

    `load_geometry` when the structure is opened and `load_scene` when Inspect
    finishes — and the symptoms in the report all began after Run Inspect, so
    measuring only the first route would have measured the wrong one.
    """
    from titan.application.inspector import InspectionPolicy, InspectorService
    from titan.presentation.scene import build_scene
    from titan.structure.snapshot import read_snapshot
    from titan.workspace.geometry import build_geometry

    snapshot = read_snapshot(FIXTURE)
    geometry = tmp_path / "geometry.json"
    geometry.write_text(build_geometry(snapshot).model_dump_json())

    report = InspectorService(cache_enabled=False).inspect_offline(
        FIXTURE, policy=InspectionPolicy(use_pka=False, use_network=False)
    )
    scene = tmp_path / "scene.json"
    scene.write_text(
        build_scene(
            snapshot, report.diagnostics, report.plan, detail="full", source=FIXTURE
        ).model_dump_json()
    )
    return geometry, scene


@pytest.mark.skipif(
    not (CHROME and NODE), reason="needs Chrome and Node to drive a real renderer"
)
@pytest.mark.slow
def test_every_visible_atom_can_be_clicked_in_the_middle(tmp_path):
    """The measurement, on both routes and under four representations.

    Four because a hitbox is a *radius* question and every representation draws
    a different one. The pick pass floors them all — `PICK_RADIUS_SCALE` and
    `PICK_MIN_RADIUS` — precisely so that a thin picture is not a small target,
    and Lines at a 0.08 scale is the case that floor exists for.
    """
    geometry, scene = payloads(tmp_path)
    environment = dict(os.environ)
    environment.setdefault("DISPLAY", ":1")

    result = subprocess.run(
        [NODE, str(PROBE), "--geometry", str(geometry), "--scene", str(scene)],
        capture_output=True, text=True, timeout=600, env=environment,
    )
    assert result.stdout.strip(), f"the probe produced nothing: {result.stderr[-2000:]}"
    report = json.loads(result.stdout)
    assert report["renderer"] == "webgl2", "the page fell back to Canvas 2D"

    # The control first. Everything below is a zero, and a zero is only worth
    # reading from an instrument that has just been shown to produce non-zeros.
    control = report["control"]
    assert control["ok"], (
        "the measurement cannot report a failure, so its clean result means "
        f"nothing: {control['measurement']}"
    )

    for route, representations in report["routes"].items():
        for name, m in representations.items():
            where = f"{route}/{name}"
            assert m["available"], f"{where}: no measurement"
            assert m["onScreen"] > 0, f"{where}: nothing was on screen to measure"

            # The defect, in one number. An atom on screen whose own centre
            # carries no id at all is one a click in the middle of it misses.
            assert m["absent"] == 0, (
                f"{where}: {m['absent']} atoms are drawn and nowhere in the id "
                f"buffer; worst: {m['worstAtoms'][:3]}"
            )
            assert m["empty"] == 0, (
                f"{where}: {m['empty']} atoms cannot be clicked at their centre "
                f"(mean miss {m['meanOffset']:.2f} px, worst "
                f"{m['worstOffset']:.2f} px); worst: {m['worstAtoms'][:3]}"
            )
            # And "covered by another atom" is not counted as a defect, so the
            # two have to add up — this is what catches the measurement
            # silently losing atoms rather than the renderer misplacing them.
            assert m["hit"] + m["behind"] + m["empty"] == m["onScreen"], where

    # The two routes must agree. The whole report was that it got worse after
    # Inspect, and the scene route is a systematically poorer duplicate of the
    # geometry one — three fields have been found missing from it in one day.
    for name, geometry_result in report["routes"]["geometry"].items():
        scene_result = report["routes"]["scene"][name]
        assert scene_result["hit"] == geometry_result["hit"], (
            f"{name}: the scene route resolves {scene_result['hit']} atoms "
            f"against the geometry route's {geometry_result['hit']}"
        )
