"""A selection outranks the representation, and the ribbon is lit on both sides.

Two defects were reported by looking at the screen and then survived several
rounds of being fixed by hypothesis. Both are guarded here, and the guards are
of two kinds on purpose.

**The static checks** read `viewer/index.html`. They are cheap and they catch
the shape of the mistake coming back — a pass gated on the representation
alone, a ribbon wound so its outward face is culled, a light with no fill.

**The live check** drives a real headless Chrome through
`tools/probe_selection_over_cartoon.mjs`. It exists because neither defect is
visible to anything the viewer counts. Under a cartoon the atom and bond passes
returned before issuing a draw call: no error, no warning, `drawCalls` simply
one lower than it should have been, and the selected residue absent from a
picture that otherwise looked correct. And the ribbon rendered the *inside* of
its own tube for as long as the cartoon has existed — 8,800 of 8,816 triangles
wound backwards — without changing the silhouette at all, because the fragment
stage flipped the normals back and hid it.

What the live probe measures is therefore not "did it draw" but "how many
instances survived the vertex shader's own culling", and not "does the ribbon
look right" but "what luminance are the pixels that came back".
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "index.html"
PROBE = ROOT / "tools" / "probe_selection_over_cartoon.mjs"

CHROME = shutil.which("google-chrome") or shutil.which("chromium")
NODE = shutil.which("node")

#: Protein G. Four β strands and one helix, so the ribbon has both classes,
#: and a THR at A/2 whose side chain leaves the ribbon — the residue the two
#: defects were first seen on.
FIXTURE = ROOT / "tests" / "fixtures" / "inspector" / "beta_protein_g.pdb"


@pytest.fixture(scope="module")
def source() -> str:
    from test_viewer_contract import strip_comments

    return strip_comments(VIEWER.read_text())


def slice_between(text: str, start: str, end: str) -> str:
    """The source between two markers, with a readable failure when absent."""
    assert start in text, f"{start!r} is gone; this test needs rewriting"
    body = text[text.index(start) :]
    assert end in body, f"{end!r} no longer follows {start!r}"
    return body[: body.index(end)]


# ------------------------------------------------- the policy, in the source


def test_the_atom_pass_is_not_gated_on_the_representation_alone(source: str):
    """The per-atom mask decides whether the pass runs, not `style.showAtoms`.

    The defect was the pass asking the *scene's* representation and returning
    before `useProgram`: `representation.cartoon` sets `showAtoms: false`, so a
    selected residue had no sticks under the one representation the whole
    feature exists for. It was first fixed with an exception for the selection
    byte, which was the same premise with a patch on it — `showAtoms` is one
    representation's answer, and a representation belongs to a *set* of atoms.
    `hasDrawnAtoms` is the mask's own answer over every atom, and it subsumes
    both the exception and the rule.
    """
    body = slice_between(source, "function drawSpheres(pickPass)", "function drawBonds")
    assert "scene.hasDrawnAtoms" in body, (
        "the atom pass no longer asks the mask whether anything is drawn"
    )
    guard = re.search(r"if \(![^)]*\)\s*\{\s*\n\s*tracePass", body)
    assert guard and "style.showAtoms" not in guard.group(0), (
        "the atom pass is gated on the scene's representation again; a set of "
        "atoms with a representation of its own must outrank it, or a cartoon "
        "hides the residue the user just put in sticks"
    )


def test_the_bond_pass_is_not_gated_on_the_representation_alone(source: str):
    body = slice_between(source, "function drawBonds()", "function drawSurface")
    assert "scene.hasDrawnBonds" in body, (
        "the bond pass no longer asks the mask whether anything is drawn"
    )
    guard = re.search(r"if \(![^)]*\)\s*\{\s*\n\s*tracePass", body)
    assert guard and "style.showBonds" not in guard.group(0), (
        "the bond pass is gated on the scene's representation again"
    )


def test_selecting_a_residue_does_not_switch_the_scene_to_sticks(source: str):
    """The context stays a cartoon; only the selection gets an extra pass.

    Promoting the whole scene would be the easy way to make the residue
    appear, and it would throw away the representation the user asked for.
    """
    body = slice_between(
        source, "function applySelectionRepresentation()", "function resolveSelection"
    )
    assert "engine.setDrawState(draw)" in body
    assert "setQuality" not in body, (
        "the selection path changes the scene's quality/representation; it may "
        "only write draw bytes"
    )
    assert "state.representation =" not in body, (
        "the selection path reassigns the scene's representation"
    )


def test_the_selection_byte_outranks_hidden_only_for_the_selection(source: str):
    """Order matters: hidden is applied, then the selection is laid over it."""
    body = slice_between(
        source, "function applySelectionRepresentation()", "function resolveSelection"
    )
    hidden = body.index("state.hidden")
    selection = body.index("state.selectionAtoms")
    assert hidden < selection, (
        "the selection is written before the hide mask, so hiding a chain "
        "would silently erase the selection's own draw byte"
    )


def test_the_shader_reads_four_draw_states_and_not_two(source: str):
    """0 hidden, 1 present, 2 scene, 3 selection — the pick pass needs 1."""
    assert "const DRAW_HIDDEN = 0, DRAW_PRESENT = 1, DRAW_SCENE = 2, DRAW_SELECTION = 3;" \
        in source
    vert = slice_between(source, "const SPHERE_VERT", "const SPHERE_FRAG")
    assert "float drawFloor = uPickPass == 1 ? 0.5 :" in vert, (
        "the pick pass no longer accepts atoms the representation does not "
        "draw, so clicking a cartoon would select nothing"
    )


# ------------------------------- a representation belongs to a set of atoms


def test_a_representation_command_acts_on_the_selection_when_there_is_one(source: str):
    """The rule the whole mechanism exists for, at its one branch point.

    Six commands sat in a *selection* menu and restyled the entire structure:
    the user asked for the residue they had clicked in sticks and watched the
    protein become sticks around it. PyMOL's `show sticks, sele` and ChimeraX's
    `style sel stick` both take the set; with no set they take everything, and
    that is the only case the old behaviour was right for.
    """
    handler = slice_between(
        source, "case 'representation.lines'", "case 'representation.show_sticks'"
    )
    assert "atoms && atoms.length" in handler, (
        "the representation commands no longer look at the selection at all"
    )
    assert "overrideRepresentation(name, atoms)" in handler, (
        "a representation with a selection does not act on the selection"
    )
    assert "applyRepresentation(name)" in handler, (
        "a representation with nothing selected no longer acts on the scene"
    )


def test_the_scene_and_the_atoms_are_asked_separately(source: str):
    """`representationBase` reads each atom's own slot, not one scene name.

    Answering once for everybody is what made a representation a property of
    the viewport. The scene's name survives as the answer for atoms that carry
    no override — which is what lets a cartoon stay a cartoon around a residue
    in sticks.
    """
    body = slice_between(source, "function representationBase(sceneName)", "\n  }")
    assert "state.atomRepresentation" in body, (
        "the draw mask is computed from the scene's representation alone again"
    )
    assert "REPRESENTATION_BY_SLOT[slot]) || sceneName" in body, (
        "an atom without an override no longer falls back to the scene's "
        "representation, so it is drawn as nothing"
    )


def test_the_ribbon_is_not_cut_by_an_override(source: str):
    """A ribbon with a hole in it says the chain is broken there, and it is not.

    So `ribbonResidues` is the scene's coverage *plus* what was put in cartoon,
    and never minus what was put in something else. Asking for one residue in
    sticks over a cartoon leaves the ribbon whole and draws the side chain out
    of it, which is the picture every viewer makes for that request.
    """
    body = slice_between(source, "function ribbonResidues()", "\n  }")
    assert "sceneIsCartoon && residue.is_polymer" in body
    assert "slots[i] !== cartoonSlot" in body, (
        "a residue put in cartoon explicitly no longer joins the ribbon"
    )
    assert "delete" not in body and "covered.remove" not in body, (
        "an override now takes a residue out of the ribbon, which cuts the "
        "chain in two where it is continuous"
    )


def test_a_partly_covered_fragment_is_split_rather_than_bridged(source: str):
    """Two covered runs in one fragment are two segments, not one with a hole.

    Swept as one, the ribbon runs straight across the residues the user did not
    ask for — a claim about the fold rather than a gap in it. The run index is
    computed in a single forward pass because scanning back from each residue
    for the start of its run is quadratic in the chain length, which is the
    shape of the defect that froze the app at 17k atoms.
    """
    body = slice_between(source, "function cartoonSegments(covered)", "const out = [];")
    assert "for (let r = 0; r < residues.length; r++)" in body
    assert "if (here && !previous) run++;" in body, (
        "the covered residues are no longer split into runs, so the ribbon "
        "bridges the gap between two stretches the user asked for separately"
    )
    assert "while" not in body, (
        "the run index is found by scanning, which is quadratic in the chain"
    )


# ------------------------------------------------ a reveal is a stick model


def test_a_reveal_is_the_sticks_representation_and_not_a_second_one(source: str):
    """One set of stick radii, because there is one stick representation.

    A revealed residue used to be drawn from `SELECTION_STICK_STYLE`, a second
    copy of `REPRESENTATION_SETTINGS.sticks` that had to be kept in step with
    it by hand — and was not: `radiusScale` is a scale on the van der Waals
    radius and not a size, so 0.17 of carbon's 1.7 A came out at 0.29 against a
    0.16 rod and every atom of a revealed residue was a bead. The numbers
    themselves are guarded by `test_sticks_is_a_stick_model`; what is guarded
    here is that there is only one set of them.
    """
    assert "SELECTION_STICK_STYLE" not in source, (
        "a second set of stick radii is back, so the reveal and the sticks "
        "representation can disagree about what a stick is again"
    )
    handler = slice_between(
        source, "case 'representation.show_sticks'", "case 'representation.hide_sticks'"
    )
    assert "overrideRepresentation('sticks', atoms)" in handler, (
        "show sticks has a mechanism of its own again instead of being the "
        "sticks representation applied to a selection"
    )


def test_a_reveal_under_a_cartoon_leaves_the_backbone_to_the_ribbon(source: str):
    """N, C and O are inside the ribbon; drawing them there draws nothing.

    What they do produce is the occluded halo, which rings each of them
    *through* the ribbon — the row of hollow circles lying on the cartoon that
    the whole thing was reported as. CA stays: it is the joint the side chain
    leaves the ribbon at.
    """
    body = slice_between(source, "const CARTOON_SUPPRESSED_NAMES", "function engineAtomPosition")
    assert "BACKBONE_NAMES" in body, (
        "the suppressed set is written out by hand again instead of being "
        "derived from the backbone the ribbon draws"
    )
    assert "name !== 'CA'" in body and "name !== \"C1'\"" in body, (
        "the joint is suppressed too, so the side chain floats free of the "
        "ribbon it comes out of"
    )

    reveal = slice_between(source, "function revealedAtomsOf(atoms)", "function engineAtomPosition")
    assert "state.ribbonResidues" in reveal, (
        "the suppression is applied wherever a representation says so rather "
        "than where the ribbon actually is; with a cartoon that can cover part "
        "of a structure, the two are no longer the same question"
    )
    assert "covered.has(atom.residue_id)" in reveal, (
        "the suppression is decided for the whole scene again, so a residue "
        "with no ribbon over it loses its backbone to one that is not there"
    )
    # The fallback survives the change that made a reveal take the residue's
    # whole side chain: it is taken on the *seed*, before the expansion, so a
    # user who selected one backbone oxygen still gets that oxygen.
    assert "kept.length ? kept : atoms" in reveal, (
        "an explicit ask for backbone atoms alone is now answered with nothing"
    )
    assert "return out.length ? out : atoms;" in reveal, (
        "the expanded reveal has no fallback of its own"
    )

    # Reached through the override now, because every representation applied to
    # a selection needs the same expansion — not just sticks.
    routing = slice_between(
        source, "function atomsForRepresentation(name, atoms)", "\n  }"
    )
    assert "revealedAtomsOf(atoms)" in routing, "the reveal draws the backbone again"
    assert "settings.showBonds === false" in routing, (
        "spheres is expanded to the whole residue too, which answers a "
        "different question than the one asked: there is no rod to leave "
        "hanging, so there is nothing to expand for"
    )


def test_installing_a_representation_keeps_the_stick_proportions(source: str):
    """`setQuality` takes the whole style, so anything that calls it owns all of it.

    The representation's own flags had already been lost this way once — a
    structure install reverted the cartoon and left an empty viewport. One
    layer down, the same call reverted the *radii*: cartoon, sticks, cartoon
    and the revealed residue came back at the quality tier's 0.32 scale, a row
    of beads where the sticks had been.

    The trap is closed by construction now rather than by ordering the calls
    correctly: an override's radii are in the *style table*, which
    `engine.setQuality` cannot reach — it writes slot 0 and slot 0 is the
    scene's. What is guarded here is that the scene path stays out of the
    per-atom state entirely.
    """
    body = slice_between(
        source, "function applyRepresentation(name)", "function defaultRepresentation"
    )
    assert "refreshRepresentation()" in body, (
        "a representation installs its own style directly again instead of "
        "going through the one place that reconciles the scene with the atoms"
    )
    assert "engine.setQuality(" not in body, (
        "the representation path pushes a style around the reconciliation"
    )
    assert "atomRepresentation" not in body, (
        "changing the scene's representation writes the atoms' own again, so a "
        "residue the user put in sticks is silently taken back"
    )

    table = slice_between(source, "function styleTableForSlots()", "\n  }")
    for radius in ("radiusScale", "minRadius", "bondRadius"):
        assert radius in table, (
            f"the style table no longer carries {radius}, so an override's "
            "size comes from the engine-wide style and setQuality can revert it"
        )


# --------------------------------------------------- the ribbon, in the source


def test_the_ribbon_is_wound_outward(source: str):
    """The sweep's corner order, which decides which wall is drawn.

    The ring runs counter-clockwise in the frame's (normal, binormal) plane
    and the frame is right-handed, so `ring step x tangent step` points
    outward. Given in the other order — which is how it shipped — every swept
    triangle is a back face and `cullFace(BACK)` draws the far wall instead of
    the near one.
    """
    body = slice_between(source, "function buildCartoonMesh()", "function capCartoonEnd")
    assert "index.push(a + k, a + k2, b + k);" in body, (
        "the ribbon's quads are wound the other way; under back-face culling "
        "that renders the inside of the tube"
    )
    assert "index.push(a + k2, b + k2, b + k);" in body


def test_the_ribbon_is_lit_by_more_than_one_light(source: str):
    """One light leaves everything turned away from it at flat ambient.

    Which is not a dark *surface* — it is a surface with no gradient at all,
    and its boundary falls on the ribbon's own edge. That is the hard dark
    wedge, and it is why the fix is here and not in the geometry.
    """
    style = slice_between(source, "cartoonKey:", "cartoonDebug:")
    fill = re.search(r"cartoonFillGain:\s*([0-9.]+)", style)
    assert fill, "the ribbon's fill light is gone"
    assert float(fill.group(1)) > 0, (
        "the fill light is off, so every face turned away from the key is "
        "drawn at flat ambient with no gradient"
    )
    frag = slice_between(source, "const CARTOON_FRAG", "const MESH_VERT")
    assert "uFill" in frag and "uKey" in frag, (
        "the lights are constants in the shader again; they have to come from "
        "the style object, which is what the unlit check reads"
    )


def test_the_ribbon_does_not_overshoot_and_clip(source: str):
    """`ambient + lambert * (1 - ambient)`, like the sphere and bond passes.

    A free gain on top of ambient reaches 1.17 and clips the bright faces to
    white, losing the gradient at that end exactly as the clamp lost it at
    the dark end.
    """
    frag = slice_between(source, "const CARTOON_FRAG", "const MESH_VERT")
    assert "uAmbient + lambert * (1.0 - uAmbient)" in frag


# ------------------------------------------------------- state, in the source


def test_every_pass_sets_its_own_state(source: str):
    """No pass may work because of what the pass before it left behind.

    This is what the new pick pass broke: it binds another framebuffer and
    another viewport, and the passes after it were relying on the state the
    previous *frame* had set.
    """
    assert "function beginPass(want)" in source, "the per-pass state setter is gone"
    for pass_name, following in [
        ("function drawSpheres(pickPass)", "function drawBonds"),
        ("function drawBonds()", "function drawSurface"),
        ("function drawCartoon()", "function drawMesh"),
        ("function drawMesh()", "function drawTube"),
        ("function drawTube()", "function drawLines"),
        ("function drawLines()", "const api = {"),
    ]:
        body = slice_between(source, pass_name, following)
        assert "beginPass(" in body, f"{pass_name} inherits its GL state"


def test_the_pick_pass_restores_the_viewport(source: str):
    """It renders at its own size, and the canvas is not that size."""
    for entry, following in [
        ("pick(x, y, width, height, scale, fresh)", "project(indices"),
        ("pickSnapshot(width, height, scale)", "basis()"),
    ]:
        body = slice_between(source, entry, following)
        assert "gl.getParameter(gl.VIEWPORT)" in body, f"{entry} does not save it"
        assert "gl.viewport(restore[0]" in body, f"{entry} does not put it back"


# -------------------------------------------------------------- the live run


def geometry_fixture(tmp_path: Path) -> Path:
    from titan.structure.snapshot import read_snapshot
    from titan.workspace.geometry import build_geometry

    payload = build_geometry(read_snapshot(FIXTURE))
    path = tmp_path / "geometry.json"
    path.write_text(payload.model_dump_json())
    return path


@pytest.mark.skipif(
    not (CHROME and NODE), reason="needs Chrome and Node to drive a real renderer"
)
@pytest.mark.slow
def test_the_whole_policy_holds_in_a_real_renderer(tmp_path):
    """Every case the policy names, driven through a browser that is drawing.

    The probe reports named steps. A failure here prints the step and the
    numbers behind it, because "the selection is not visible" was the report
    that cost several rounds and "spheres.eligible=0 with 7 atoms selected" is
    the same fact in a form that says where to look.
    """
    payload = geometry_fixture(tmp_path)
    environment = dict(os.environ)
    environment.setdefault("DISPLAY", ":1")

    result = subprocess.run(
        [NODE, str(PROBE), "--geometry", str(payload),
         "--residue", "THR A/2", "--other", "LYS A/50"],
        capture_output=True, text=True, timeout=420, env=environment,
    )
    assert result.stdout.strip(), f"the probe produced nothing: {result.stderr[-2000:]}"
    report = json.loads(result.stdout)

    assert report.get("renderer") == "webgl2", (
        "the page fell back to Canvas 2D, so nothing below measures the "
        f"renderer under test: {report.get('steps', [])[:1]}"
    )

    failures = [s for s in report["steps"] if not s["ok"]]
    assert not failures, "\n".join(
        f"{s['name']}: {s['detail']}" for s in failures
    )

    # The specific numbers, so a regression names itself rather than only
    # reporting that some step went red.
    #
    # THR A/2 is N CA C O CB OG1 CG2. The ribbon is already drawing N, C and O,
    # so a reveal draws the other four. Drawing all seven put sticks *inside*
    # the ribbon, where the only thing visible was the occluded halo ringing
    # them through it.
    #
    # Five bonds, not three: a bond is drawn when either end is, so the two
    # that join CA to N and C come with it. They are the joint, and they are
    # inside the ribbon.
    by_name = {s["name"]: s for s in report["steps"]}
    residue = by_name[
        "the residue's side chain is drawn, and the backbone the ribbon has is not"
    ]["data"]
    assert residue["selection"]["atomCount"] == 7
    assert residue["spheres"]["eligible"] == residue["sideChain"] == 4
    assert by_name["the side chain's own bonds are drawn"]["data"]["bonds"]["eligible"] == 5

    # A representation asked for on a selection changes that selection and
    # nothing else — the complaint the whole mechanism exists for. Two slots in
    # `radii` is two representations on screen at once; one is the old
    # behaviour whichever one it happens to be.
    mixed = by_name[
        "a representation asked for on a selection draws two representations"
    ]["data"]
    assert set(mixed["radii"]) == {"0", "4"}, (
        "the scene and the selection are drawn at the same radii again, so the "
        f"selection restyled the structure: {mixed['radii']}"
    )
    assert mixed["representation"]["scene"] == "ball_and_stick"

    # And the ribbon over a scene that is not a ribbon, which is the case that
    # could not be expressed at all before.
    ribbon = by_name[
        "cartoon asked for on a stretch draws a ribbon over that stretch only"
    ]["data"]
    assert 1 < ribbon["cartoon"]["residues"] < ribbon["representation"]["ribbonResidues"] + 1
    assert ribbon["representation"]["scene"] == "ball_and_stick", (
        "asking for a cartoon on a selection switched the whole scene to one"
    )

    winding = by_name["the ribbon is wound so its outward face is the front face"]
    assert winding["data"]["windingReversed"] == 0

    lit = by_name["no part of the ribbon is left unlit"]["data"]
    assert lit["unlitFraction"] < 0.05

    drawn = by_name["the drawn ribbon has no flat dark patch"]["data"]
    assert drawn["darkFraction"] < 0.06


# ---------------------------------- a representation inherits nothing it did
# ---------------------------------- not ask for


def test_every_representation_names_every_flag_it_cares_about(source: str):
    """A row that omits a flag does not get the default; it gets the leftovers.

    `engine.setQuality` takes the *whole* style in one object, so the merge in
    `applyRepresentation` is `quality` under `REPRESENTATION_SETTINGS[name]` and
    an unmentioned key falls through to whatever the quality tier and the last
    representation left there. `sticks` never mentioned `showTraces`, whose
    default was on, so switching to sticks laid the backbone tube of the
    `backbone` representation straight through the stick model — reported as
    switching to sticks breaking the cartoon, and it was the tube.

    Naming every flag in every row is the fix that does not depend on anyone
    remembering the merge order.
    """
    table = slice_between(source, "const REPRESENTATION_SETTINGS", "\n  };")
    rows = re.findall(r"(\w+):\s*\{([^}]*)\}", table)
    assert len(rows) == 6, f"the representation table has {len(rows)} rows, not 6"
    for name, body in rows:
        for flag in ("showAtoms", "showBonds", "showTraces", "showCartoon"):
            assert flag in body, (
                f"representation {name!r} does not name {flag}, so it inherits "
                "whatever the previous representation left in the style"
            )


def test_the_tube_is_opt_in_everywhere_it_is_read(source: str):
    """`showTraces` off unless asked, like `showCartoon` and unlike the atoms.

    The tube *is* the `backbone` representation. Every reader used
    `!== false`, which turns "unset" into "draw it" — and unset is the state
    every representation that had never heard of the tube was in.
    """
    for reader in ("style.showTraces = quality.showTraces",
                   "state.showTraces = settings.showTraces"):
        assert f"{reader} === true;" in source, (
            f"{reader} does not test for `=== true`, so a representation that "
            "never mentions the tube gets one"
        )


def test_a_quality_change_does_not_reset_the_representation(source: str):
    """The tier is radii and bond sides. It is not a representation.

    `applyQuality` pushed the resolved tier straight into `engine.setQuality`,
    which reads the entire style from that one object — so a level change under
    a cartoon switched the ribbon off, switched every atom on, and left the
    representation's own mask hiding all of them. Measured on protein G:
    showCartoon false, showAtoms true, baseAllowsAtoms 0, drawScene 0, and an
    empty viewport, from a level change that happens on its own while the user
    rotates a large structure.
    """
    body = slice_between(source, "function applyQuality()", "\n  }")
    assert "engine.setQuality(resolved)" not in body, (
        "applyQuality pushes a bare tier again; the representation's flags go "
        "with it and the viewport empties"
    )
    assert "applySceneStyle()" in body, (
        "applyQuality no longer merges the tier under the current "
        "representation"
    )
    for geometry in ("syncGLCartoon", "buildCartoonMesh", "engine.setGeometry"):
        assert geometry not in body, (
            f"applyQuality rebuilds geometry through {geometry}; a tier can "
            "change on every rotate, which is the cost a tier exists to remove"
        )


def test_sticks_is_a_stick_model(source: str):
    """The same trap `SELECTION_STICK_STYLE` was fixed for, one table over.

    `radiusScale` scales the van der Waals radius: 0.16 of carbon's 1.7 A is
    0.27 against a 0.16 rod, so `sticks` drew a bead at every joint and was
    ball-and-stick under another name. The floor has to be stated in the row
    too, or it comes from the tier — 0.18 at `quality`, which is a bead wider
    than the rod on its own.
    """
    table = slice_between(source, "const REPRESENTATION_SETTINGS", "\n  };")
    row = re.search(r"sticks:\s*\{([^}]*)\}", table)
    assert row, "the sticks representation is gone"
    numbers = dict(re.findall(r"(\w+):\s*([0-9.]+)", row.group(1)))
    assert float(numbers["radiusScale"]) == 0, (
        "a stick's atoms are sized from their element again, so every joint is "
        "a bead of a different width from the stick leaving it"
    )
    assert float(numbers["minRadius"]) == float(numbers["bondRadius"]), (
        "the sphere at a joint is no longer the width of the bond"
    )


def test_an_overlay_is_not_gated_on_the_tube(source: str):
    """The line buffer carries measurements, not traces.

    The trace became a tube and this buffer kept only the overlays — a
    measurement, a contact, a finding's geometry — but the `showTraces` gate
    stayed on the draw. So a measurement taken under a cartoon was computed,
    reported in the panel, and never drawn.
    """
    body = slice_between(source, "function drawLines()", "\n    }")
    assert "style.showTraces" not in body, (
        "drawLines is gated on the tube again, so every overlay disappears "
        "under any representation that switches the tube off"
    )
