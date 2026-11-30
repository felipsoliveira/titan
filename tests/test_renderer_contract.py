"""The renderer's architecture, asserted against the shipped file.

The rewrite this file guards made four claims, and each of them is the kind of
thing that gets quietly undone by a later edit that looks like a simplification:

  1. a still scene stops drawing;
  2. atoms are drawn with one instanced call, not one call per atom;
  3. selection writes a buffer and does not rebuild geometry;
  4. picking is an id-buffer read on demand, not a scan every frame.

The static checks below read `viewer/index.html` and are cheap, so they always
run. The **live** ones drive a real headless Chrome, because a static check can
show the code is written and only a browser can show it holds — and the measured
"before" for claim 1 was 542 frame requests and 5,406,992 draw calls over five
idle seconds, which no amount of reading the source would have revealed.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

# Same directory, same convention as `strip_comments` below: one definition of
# "the source between these two markers, and say which marker moved".
from test_selection_over_representation import slice_between

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "index.html"
PROBE = ROOT / "tools" / "probe_viewer_state.mjs"

CHROME = shutil.which("google-chrome") or shutil.which("chromium")
NODE = shutil.which("node")


@pytest.fixture(scope="module")
def source() -> str:
    # Imported as a top-level module, not as `tests.test_viewer_contract`:
    # `tests/` has no `__init__.py` and pytest puts the directory on the path
    # rather than making it a package.
    from test_viewer_contract import strip_comments

    return strip_comments(VIEWER.read_text())


# ------------------------------------------------------------------- static


def test_the_frame_loop_is_not_unconditional(source: str):
    """The defect: `frame()` ended with `requestAnimationFrame(frame)`.

    That one line is why a still picture of a 16,000-atom protein was measured
    at 906 frame requests over five seconds. Nothing may re-schedule a frame
    from inside a frame except the scheduler, which does it only while a flag
    is set.

    Scoped to the viewer's own render function rather than to the whole file:
    the scheduler legitimately calls `requestAnimationFrame(frame)` — that is
    what a scheduler is — and the claim is that the *render* does not.
    """
    assert "createScheduler" in source
    assert "function invalidate(reason)" in source

    render = source[source.index("function renderFrame(now, reasons)"):]
    render = render[: render.index("const ATOM_PLAIN")]
    assert "requestAnimationFrame" not in render, (
        "renderFrame schedules its own successor; the loop cannot stop"
    )

    # And the scheduler only comes back when a reason is still set.
    scheduler = source[source.index("function frame(now)"):]
    scheduler = scheduler[: scheduler.index("return {")]
    assert "if (anyDirty()) {" in scheduler and "schedule('continued')" in scheduler, (
        "the scheduler re-arms without checking whether anything is dirty"
    )


def test_every_dirty_reason_the_contract_names_exists(source: str):
    for reason in (
        "camera", "geometry", "style", "selection", "labels", "overlay", "animation",
    ):
        assert f"{reason}:" in source or f"'{reason}'" in source, (
            f"the scheduler has no {reason} flag"
        )


def test_the_scheduler_clears_its_flags_before_rendering(source: str):
    """A render that sets a flag must leave it set.

    Clearing after `render()` discards a camera interpolation that had not
    converged, and the animation stops one frame early — visible as a camera
    that never quite arrives.
    """
    body = source[source.index("function frame(now)"):]
    body = body[: body.index("function schedule(")]
    clear = body.index("dirty.camera = dirty.geometry")
    call = body.index("render(now, snapshot)")
    assert clear < call, "flags are cleared after the render, not before"


def test_atoms_are_drawn_with_one_instanced_call(source: str):
    """One call for every atom, not one call per atom.

    The check is scoped to the draw functions. A `for` loop over the atoms is
    fine in `setGeometry`, which runs once per structure and fills the pick-id
    buffer; it is the defect only in a function that runs every frame.
    """
    assert "drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, scene.atomCount)" in source, (
        "the sphere pass is no longer one instanced call over every atom"
    )

    # Anchored on code, not on a comment banner: the fixture strips comments,
    # so a banner is not there to slice on by the time this reads the source.
    #
    # Scoped to the two *instanced* passes. The screen-space passes after them
    # legitimately loop — `drawDepthCue` over the two directions of a separable
    # blur, `drawSurface` over its smoothing iterations — and both are a fixed
    # small number that does not depend on the structure, which is the property
    # under test. `drawLines` is a single non-instanced call.
    draws = source[source.index("function drawSpheres(pickPass)"):]
    draws = draws[: draws.index("function drawDepthCue(width, height)")]
    for keyword in ("for (", "while ("):
        assert keyword not in draws, (
            f"a {keyword.strip()} loop appeared in the per-frame draw path"
        )

    # And the depth cue's own loop is over blur directions, never over atoms.
    cue = source[source.index("function drawDepthCue(width, height)"):]
    cue = cue[: cue.index("function drawSurface(width, height)")]
    assert "for (const horizontal of [true, false])" in cue, (
        "the depth cue's separable blur is gone, or has become a loop over "
        "something that is not its two directions"
    )
    assert "atomCount" not in cue, (
        "the depth cue grew a per-atom loop; it shades the ribbon from a depth "
        "texture and must not touch the atoms at all"
    )

    # And the surface's own loops are over passes, never over atoms.
    surface = source[source.index("function drawSurface(width, height)"):]
    surface = surface[: surface.index("function drawTube()")]
    assert "scene.atomCount" in surface, "the surface no longer draws the atoms"
    assert "for (let pass = 0" in surface, "the smoothing loop is gone"
    assert "atomCount; i++" not in surface, (
        "the surface pass grew a per-atom loop; its whole point is that its "
        "cost does not depend on the atom count"
    )


def test_selection_is_a_sub_buffer_write_not_a_rebuild(source: str):
    body = source[source.index("setStates(selected, highlighted, dimOthers, focus)"):]
    body = body[: body.index("updatePositions(positions)")]
    assert "bufferSubData" in body, "selection no longer updates in place"
    assert "setGeometry" not in body, "selection rebuilds the geometry"
    assert "bufferData(" not in body, "selection reallocates a buffer"


def test_the_selection_representation_is_a_byte_not_a_second_copy(source: str):
    """A residue promoted to ball-and-stick over a cartoon must not duplicate.

    Drawing the selection as a second set of instances would double every
    buffer it touches and put the same atoms on screen twice, z-fighting. The
    override is one byte per atom that the vertex shader reads.
    """
    body = source[source.index("setDrawState(draw)"):]
    body = body[: body.index("syncBondDraw()")]
    assert "bufferSubData" in body
    assert "bufferData(" not in body, "the draw state reallocates"

    # And the shader is what applies it, so the CPU never re-derives geometry.
    # The byte has four values — 0 hidden, 1 present-but-not-drawn, 2 scene,
    # 3 selection — and the vertex stage is where each pass decides which of
    # them it accepts. It used to also pick a *radius* from the byte; the
    # selection no longer changes any size, so what is left is visibility.
    assert "float drawFloor = uPickPass == 1 ? 0.5 :" in source
    assert "if (draw < drawFloor)" in source


def test_the_surface_is_built_from_atoms_a_representation_does_not_draw(source: str):
    """A cartoon does not remove atoms from the molecule.

    The draw byte separates "the user hid this" from "this representation does
    not draw it" precisely so the surface can be built from the second. Folding
    them together meant that under a cartoon the surface was built from the few
    ligand atoms and came out full of holes with the tube showing through.
    """
    surface = source[source.index("const SURFACE_DEPTH_VERT"):]
    surface = surface[: surface.index("const SURFACE_DEPTH_FRAG")]
    assert "if (draw < 0.5)" in surface, (
        "the surface skips atoms the representation does not draw"
    )

    spheres = source[source.index("const SPHERE_VERT"):]
    spheres = spheres[: spheres.index("const SPHERE_FRAG")]

    # The colour pass still skips what the representation does not draw. The
    # threshold moved into a variable when picking gained its own: a cartoon
    # draws no atoms, so under one shared threshold the id buffer was empty and
    # clicking the ribbon selected nothing at all.
    # Picking accepts anything the *user* has not hidden; drawing accepts only
    # what the representation draws. A third floor was added for the halo,
    # which draws the selection and nothing else, so the expression is matched
    # by its parts rather than as one literal.
    assert "float drawFloor = uPickPass == 1 ? 0.5 :" in spheres, (
        "the sphere pass no longer distinguishes drawing from picking"
    )
    # The outline's two modes — 1 the ring, 2 the coverage mask — both draw
    # the selection and nothing else, so they share the selection's floor.
    assert "uHaloPass > 0 ? 2.5 : 1.5" in spheres, (
        "the outline no longer restricts itself to the selection"
    )
    assert "if (draw < drawFloor)" in spheres


def test_hiding_an_atom_is_a_byte_not_a_rebuild(source: str):
    """`view.hide` used to rebuild five bond buffers to hide one chain."""
    body = source[source.index("function applyWorkspaceCommand"):]
    body = body[: body.index("function atomsWithinRadius")]
    assert "rebuildBonds" not in body, (
        "a visibility command rebuilds the bond geometry again"
    )
    assert "applySelectionRepresentation()" in body


def test_recolouring_is_a_sub_buffer_write_too(source: str):
    """Colour changes update the existing atom buffer in place.

    setMesh legitimately creates new buffers, so this test must inspect only
    the setColours method.
    """
    body = source[source.index("setColours(colours)"):]
    body = body[: body.index("setMesh(mesh)")]
    assert "bufferSubData" in body
    assert "bufferData(" not in body


def test_the_surface_mesh_is_released_when_it_is_removed(source: str):
    """Removing a surface releases its large GPU allocation."""
    body = source[source.index("setMesh(mesh)"):]
    body = body[: body.index("meshBytes()")]
    assert "scene.meshIndexCount = 0;" in body
    assert "meshBytesLive = 0;" in body


def test_picking_is_an_id_buffer_read(source: str):
    assert "readPixels" in source
    assert "ensurePickTarget" in source
    # And it is not called from the frame path.
    frame = source[source.index("function renderFrame(now, reasons)"):]
    frame = frame[: frame.index("function syncGLState")]
    assert ".pick(" not in frame, "picking runs inside the frame loop"


def test_the_canvas_2d_path_is_a_fallback_and_says_so(source: str):
    assert "const glReady =" in source
    assert "getContext('2d'" in source, "the fallback for a machine with no WebGL2 is gone"
    assert "glReady ? null : canvas.getContext('2d'" in source, (
        "the 2D context is taken even when WebGL2 is available"
    )


def test_the_metrics_surface_is_behind_the_same_gate_as_the_test_api(source: str):
    body = source[source.index("function installTestInterface()"):]
    assert "if (!enabled) return;" in body[:400]
    assert "getRendererMetrics" in body
    assert source.count("getRendererMetrics:") == 1


def test_a_chain_break_is_never_bridged(source: str):
    """Drawing across a gap hides the defect the Inspector reports.

    The trace is a tube now rather than a polyline, which makes this *more*
    important: a tube asserts a continuous chain far more emphatically than a
    thin line did.
    """
    body = source[source.index("function traceSegments()"):]
    body = body[: body.index("function syncGLTube()")]
    assert "broken.has(i)" in body and "continue" in body


def test_no_renderer_command_claims_to_know_a_charge(source: str):
    """`color.charge` is in the catalogue and disabled; the renderer must not
    implement it, because implementing it would mean inventing the value."""
    body = source[source.index("function applyWorkspaceCommand"):]
    body = body[: body.index("function atomsWithinRadius")]
    assert "'color.charge'" not in body
    assert "case 'color.custom':" in body


def test_the_renderer_refuses_a_command_it_does_not_implement(source: str):
    body = source[source.index("case 'workspace_command':"):]
    body = body[: body.index("case 'set_overlay':")]
    assert "does not implement" in body, (
        "an unhandled command is silently ignored, which reports success for a "
        "menu item that did nothing"
    )



def test_focus_center_and_zoom_have_distinct_renderer_paths(source: str):
    body = source[source.index("function applyWorkspaceCommand"):]
    body = body[: body.index("case 'view.reset':")]
    assert "case 'view.focus':" in body and "return frameAtoms(atoms);" in body
    assert "case 'view.center':" in body and "return centerAtoms(atoms);" in body
    assert "case 'view.zoom_to':" in body and "return zoomAtoms(atoms);" in body
    assert "function focusAtoms(" not in source, (
        "the duplicate camera implementation returned"
    )


def test_framing_turns_the_structure_and_the_other_two_do_not(source: str):
    """Framing is "show me this", and a residue behind an opaque ribbon is not
    an answer to it.

    Under a cartoon a side chain leaves the backbone in one direction and about
    half the time it leaves it away from the camera, so Frame flew to the
    residue and landed on the ribbon in front of it. Centre and Zoom-to are
    deliberately not this: they are asked for when the aim is already right.
    """
    frame = slice_between(source, "function frameAtoms(atoms,", "function centerAtoms")
    assert "faceSelection(atoms, bounds)" in frame, "framing no longer orients"

    for name, following in [
        ("function centerAtoms(atoms)", "function zoomAtoms"),
        ("function zoomAtoms(atoms,", "function setRotationCenter"),
    ]:
        body = slice_between(source, name, following)
        assert "faceSelection" not in body, f"{name} turns the structure"


def test_framing_leaves_a_view_that_is_already_good_alone(source: str):
    """It returns null rather than a direction, and the whole rule is bounded.

    Both ends of the window matter and one of them is easy to lose: past the
    far end the residue is behind the fold, and inside the near end the camera
    is looking straight down the side chain, which shows a ring as a line.
    """
    body = slice_between(source, "function facingDirection(atoms, bounds)", "function perpendicular")
    assert "FACING_MAX_ATOMS" in body and "FACING_MAX_EXTENT" in body, (
        "framing orients a whole domain, which has no one direction to be seen "
        "from"
    )
    # Anchored on code: the fixture strips comments before this reads it.
    assert "if (along <= nearest && along >= farthest) return null;" in body, (
        "the camera is turned even when it is already looking at the residue"
    )
    assert "FACING_SETTLED" in body, (
        "the flat case aims at one direction and has no tolerance around it, "
        "so framing turns the whole structure to improve a ring by degrees"
    )

    window = re.search(r"FACING_NEAR = ([0-9.]+), FACING_FAR = ([0-9.]+)", source)
    assert window, "the facing window is gone"
    near, far = float(window.group(1)), float(window.group(2))
    assert 0 < near < far < math.pi / 2, (
        "the window is not an arc between end-on and side-on; at 0 the residue "
        "is a circle and past pi/2 the camera is behind the backbone"
    )


def test_the_pick_pass_does_not_shrink_with_the_representation(source: str):
    """A thin picture is not a statement that the atoms are harder to hit.

    Lines draws a 0.08 scale and a revealed residue a 0.16 stick; picking those
    numbers makes every atom in the protein a third of the disc it was to
    click, under exactly the representations where there is nothing else to
    click on.

    The floor is applied to **every** representation slot, not to the scene's
    alone. With a representation per selection there is no longer one radius to
    floor: a structure can be drawing a cartoon, a residue in sticks and a
    ligand in lines at the same time, and each of those is a different target
    size for the same click.
    """
    body = slice_between(source, "function drawSpheres(pickPass)", "function drawBonds")
    assert "uploadSphereStyles(sphereUniforms, PICK_RADIUS_SCALE, PICK_MIN_RADIUS)" in body, (
        "the pick pass takes the drawn radii again"
    )
    assert "const PICK_RADIUS_SCALE = 0.28, PICK_MIN_RADIUS = 0.18;" in source

    upload = slice_between(
        source, "function uploadSphereStyles(uniformSet, floorScale, floorMin)", "\n    }"
    )
    assert "for (let slot = 0; slot < STYLE_SLOTS; slot++)" in upload, (
        "the pick floor is applied to one slot rather than to every "
        "representation on screen"
    )
    assert "Math.max(scale, floorScale)" in upload
    assert "Math.max(min, floorMin)" in upload


def test_camera_report_exposes_translation_and_settling(source: str):
    body = source[source.index("function cameraReport()"):]
    body = body[: body.index("function resetPan()")]
    for field in (
        "focus:",
        "target_focus:",
        "effective_focus:",
        "target_effective_focus:",
        "focus_settled:",
    ):
        assert field in body, f"camera report lost {field}"




def test_selection_does_not_implicitly_focus_or_label(source: str):
    assert "showSelectionLabels: false, focusOnSelection: false" in source

    body = source[source.index("function selectAtom(atomId, options)"):]
    body = body[: body.index("function selectAtomIndex")]
    assert "if (options.focus === true) focusSelection" in body
    assert "state.labelsDirty = state.showSelectionLabels" in body


def test_shift_is_the_only_modifier_a_click_reads(source: str):
    """Ctrl no longer decides what a click selects.

    It used to: a plain click took the atom, Ctrl-click took its residue. The
    level is now a persistent mode, so a click reads it and no modifier changes
    the meaning of the gesture except Shift, which adds and removes. The rest
    of the grammar is guarded in `tests/test_selection_grammar.py`.
    """
    body = source[source.index("canvas.addEventListener('pointerup'"):]
    body = body[: body.index("canvas.addEventListener('pointercancel'")]
    assert "ctrlKey" not in body
    assert "mode: e.shiftKey ? 'toggle' : 'replace'" in body
    assert "focus: false" in body


def test_frame_selection_is_bound_to_f_and_double_click(source: str):
    assert "canvas.addEventListener('dblclick'" in source
    assert "frameAtoms(state.selectionAtoms)" in source

    keyboard_start = source.index("window.addEventListener('keydown'")
    keyboard = source[keyboard_start:]

    assert "e.code === 'KeyF'" in keyboard
    assert "frameAtoms(state.selectionAtoms || [])" in keyboard




def test_atom_and_residue_selection_policies_are_not_inverted(source: str):
    body = source[source.index("const SELECTION_POLICY = {"):]
    body = body[: body.index("function selectionPolicy()")]
    assert "atom:      { promote: 'self'" in body
    assert "residue:   { promote: 'residue'" in body
    # Two user levels and one internal. Chain was a level nothing could reach.
    assert "chain:" not in body
    assert "set:       { promote: 'self'" in body


def test_there_is_exactly_one_selection_level(source: str):
    """Two fields holding the level is how the two paths drifted apart.

    `state.level` fed the panel and `state.selectionLevel` fed the Lens and the
    policy. `selectAtom` wrote both, `selectResidue` wrote only the first, and
    the level buttons wrote only the first — so a residue reached from a
    finding was at one level for the panel and another for the renderer. One
    field cannot disagree with itself.
    """
    assert "state.level" not in source, (
        "a second selection level field is back; the two will drift"
    )
    assert "focusAtom: -1, selectionAtoms: null," in source
    assert "selectionLevel: 'atom'," in source
    assert "selectionIds: null," in source


def test_the_residue_path_and_the_click_path_resolve_identically(source: str):
    """ADR 0022: findings use the same selection state as direct picking.

    The proof is structural, not behavioural: `selectResidue` must not compute
    a selection of its own. It resolves an anchor atom and hands it to the same
    entry point a click uses, so there is one implementation of "what does
    selecting this mean" and no second one to fall behind.
    """
    body = source[source.index("function selectResidue(residueId, level)"):]
    body = body[: body.index("function renderSelection()")]

    assert "selectAtomIndex(anchor" in body, (
        "selectResidue no longer routes through the click path"
    )
    assert "residueAtomIndices(residue)[0]" in body

    # The things it used to do instead, and must not do again.
    assert "state.selectionAtoms =" not in body
    assert "state.focusAtom =" not in body
    assert "state.selectionLevel =" not in body

    # It announces itself as a residue selection, not as a clicked atom.
    assert "orbitEmit('residue_selected'" in body
    assert "quiet: true" in body


def test_both_residue_shapes_are_read_when_promoting(source: str):
    """A residue arrives in two shapes and both are real.

    The geometry payload carries a span (`atom_start`/`atom_end`); the scene
    payload carries an id list. Reading only one shape does not fail loudly —
    it silently promotes to nothing, which looks like a selection bug anywhere
    except where it is.
    """
    body = source[source.index("function residueAtomIndices(residue, into)"):]
    body = body[: body.index("function applySelectionRepresentation")]

    assert "residue.atom_start !== undefined" in body
    assert "residue.atom_ids && residue.atom_ids.length" in body


def test_every_selection_route_ends_in_one_commit(source: str):
    """Three entry points, one thing that acts on the result.

    `selectAtom` (a click), `selectAtomSet` (a finding's atoms) and
    `selectResidue` (an id) differ only in how they decide the members. What
    happens next — draw bytes, panel, camera, the report to the host — is one
    function, so a fourth route cannot be added that forgets half of it.
    """
    assert "function commitSelection(resolved, origin, options)" in source

    body = source[source.index("function selectAtomSet(indices, options)"):]
    body = body[: body.index("function transientHighlight")]
    assert "commitSelection(" in body
    # An explicit set is a result handed to the user, not a mode they chose:
    # it must not move the Atom/Residue control out from under them.
    assert "state.selectionLevel =" not in body
    # A set is exactly what was asked for; nothing is promoted around it.
    assert "residueAtomIndices" not in body
    assert "chainAtomIndices" not in body


def test_a_finding_lights_atoms_given_by_index(source: str):
    """The shell sends `{atoms: [...]}`; reading only `residue_ids` lost it.

    `useWorkspace.ts` lights a finding, a selection and a focus by scene index.
    The renderer accepted only residue ids, and an unknown key looks exactly
    like an empty one — so those three commands cleared the highlight and lit
    nothing, without an error anywhere.
    """
    body = source[source.index("case 'highlight_atoms':"):]
    body = body[: body.index("case 'clear_highlight':")]
    assert "const atoms = params.atoms || []" in body
    assert "selectAtomSet(atoms, { quiet: true })" in body
    assert "count: ids.length || atoms.length" in body

    # The shape of the original defect, which the schema now prevents from
    # reaching this handler at all: an absent key defaulted to an empty list.
    assert "Array.isArray(params.atoms) ? params.atoms : []" not in body
    assert "atoms: 'atom_index_list'" in source, (
        "the handler trusts the payload, so the schema must be the thing "
        "that established it"
    )


def test_pick_targets_are_reachable_by_a_real_pointer(source: str):
    """The ID buffer does not know the DOM is in front of it.

    `getPickTargets` samples the id buffer, which reports an atom under a point
    that the scene title, a panel or the tooltip actually covers. A click
    dispatched there hits that element, misses the canvas, and the viewer
    clears the selection — so the probe was measuring the header. Nine of its
    forty checks failed for that reason and none of them were about the
    product.
    """
    body = source[source.index("getPickTargets: (limit = 8) =>"):]
    body = body[: body.index("clearSelection: () =>")]

    # The scan asks one question and keeps the answer, so a rejected candidate
    # is diagnosable instead of merely absent.
    assert "canvasReachAt(x, y)" in body
    assert "pickTargetRejections.push" in body

    # And the question itself: inside the rect *and* the topmost element.
    # Both, because they fail differently — outside the rect the event never
    # reaches the page; inside it but covered, it reaches the wrong listener.
    guard = source[source.index("function canvasReachAt(x, y)"):]
    guard = guard[: guard.index("function pick(px, py, fresh)")]
    assert "document.elementFromPoint" in guard
    assert "top === canvas" in guard
    assert "outside the canvas rect" in guard

    # The probe must consult it before dispatching, not after concluding that
    # selection is broken.
    probe = (
        Path(__file__).resolve().parents[1] / "tools" / "probe_interaction.mjs"
    ).read_text(encoding="utf-8")
    assert "pointHitsCanvas(${point.x}, ${point.y})" in probe
    assert "reaches the canvas" in probe


def test_command_camera_motion_is_slower_than_direct_interaction(source: str):
    assert "const CAMERA_INTERACTION_SMOOTHING = 0.18;" in source
    assert "const CAMERA_COMMAND_SMOOTHING = 0.065;" in source
    assert "function cameraSmoothing()" in source
    assert "state.focusAnimation" in source


def test_selected_atoms_have_a_geometric_outline(source: str):
    """The selection is marked by geometry, never by colour alone.

    A colour wash cannot be seen on an atom that is already that colour, and it
    is invisible to a colour-blind user. The rule has always been that there is
    a *shape* to the mark; only the shape has changed. It used to be a dashed
    ring drawn inside the atom's own disc, which is a fraction of an object
    often ten pixels across and vanished at the zoom where a user most needs to
    find what they clicked. It is now a halo drawn *outside* the geometry at a
    constant pixel width, which is what ChimeraX and PyMOL both do.
    """
    vert = source[source.index("const SPHERE_VERT"):]
    vert = vert[: vert.index("const SPHERE_FRAG")]
    assert "uHaloPass" in vert and "uHaloPixels" in vert, (
        "the selection lost its geometric mark; a colour wash alone is not one"
    )
    # In pixels, so it is the same weight at every zoom — the whole point.
    assert "uPixelA * abs(centreView.z) + uPixelB" in vert

    shader = source[source.index("const SPHERE_FRAG"):]
    shader = shader[: shader.index("const BOND_VERT")]
    assert "uHaloColour" in shader
    # Written at the atom's centre, so the real atom covers the middle and
    # leaves the rim, and so the halo is still occluded by what is in front.
    assert "gl_FragDepth = (centreClip.z / centreClip.w)" in shader


def test_live_probe_uses_real_pointer_modifiers():
    from pathlib import Path

    probe_path = (
        Path(__file__).resolve().parents[1]
        / "tools"
        / "probe_interaction.mjs"
    )
    probe = probe_path.read_text(encoding="utf-8")

    assert "getPickTargets" in probe
    assert "await click(second, 8)" in probe, "Shift-click proof is missing"

    # Ctrl is no longer a selection modifier: the level is a persistent mode,
    # set once, and every click obeys it. A probe still dispatching CDP
    # modifier 2 or 10 would be proving a grammar that no longer exists.
    assert "await click(first, 2)" not in probe
    assert "await click(second, 10)" not in probe
    assert "setSelectionLevel('residue')" in probe, (
        "the residue proof no longer sets the mode it depends on"
    )


def test_live_probe_compares_the_two_selection_paths():
    """The convergence is only proved by reaching one residue two ways.

    A static check can show `selectResidue` calls `selectAtomIndex`. Only the
    browser shows that the atoms lit by clicking a residue and the atoms lit by
    asking for it by id are the same atoms — which is the claim, and which was
    false before: `drawnAsSelection` was the residue's atom count from a click
    and zero from a finding.
    """
    probe = (
        Path(__file__).resolve().parents[1] / "tools" / "probe_interaction.mjs"
    ).read_text(encoding="utf-8")

    assert 'postOrbit("select_residue"' in probe
    assert "report.selection_paths" in probe
    assert "viaResidueId.atomCount === viaClick.atomCount" in probe
    assert "viaResidueId.drawnAsSelection === viaResidueId.atomCount" in probe
    assert "viaIdInAtomMode.level === \"atom\"" in probe

    # The representation check reads its own baseline. Carrying one down from
    # an earlier step is what made a preserved selection look like a
    # regression when a Ctrl+Shift step was inserted between them.
    assert "const beforeCartoon = await api" in probe
    assert "underCartoon.atomCount === beforeCartoon.atomCount" in probe

    # The workspace's own payload shape, driven end to end.
    assert 'postOrbit("highlight_atoms", {' in probe
    assert 'viaAtomSet.level === "atom"' in probe

# --------------------------------------------------------------------- live


def geometry_fixture(tmp_path: Path) -> Path:
    """A real geometry payload, built the way the backend builds one."""
    from titan.structure.snapshot import read_snapshot
    from titan.workspace.geometry import build_geometry

    payload = build_geometry(
        read_snapshot(ROOT / "tests" / "fixtures" / "inspector" / "small_protein.pdb")
    )
    path = tmp_path / "geometry.json"
    path.write_text(payload.model_dump_json())
    return path


@pytest.mark.skipif(
    not (CHROME and NODE), reason="needs Chrome and Node to drive a real renderer"
)
@pytest.mark.slow
def test_the_renderer_holds_its_claims_in_a_real_browser(tmp_path):
    """Every claim, measured, in a browser that is actually drawing.

    Runs headless. The GPU numbers from a headless run are not meaningful and
    are not asserted; the counters — frame requests, draw calls, geometry
    rebuilds, picking passes — are, and those are what the claims are about.
    """
    payload = geometry_fixture(tmp_path)
    environment = dict(os.environ)
    environment.setdefault("DISPLAY", ":1")

    result = subprocess.run(
        [
            NODE, str(PROBE), "--json", "--headless",
            "--url", f"file://{VIEWER}?titan-test-api=1",
            "--geometry", str(payload),
        ],
        capture_output=True, text=True, timeout=300, env=environment,
    )
    assert result.stdout.strip(), f"the probe produced nothing: {result.stderr[-2000:]}"
    report = json.loads(result.stdout)

    failures = [step for step in report["steps"] if not step["ok"]]
    assert not failures, "\n".join(
        f"{step['name']}: {step['detail']}" for step in failures
    )

    # And the specific numbers, so a regression names itself.
    assert report["idle"]["framesRequested"] == 0
    assert report["idle_engine_draws"] == 0
    assert report["selection"]["geometryRebuilds"] == 0
    assert report["renderer"] in ("webgl2", "canvas2d")


@pytest.mark.skipif(
    not (CHROME and NODE), reason="needs Chrome and Node to drive a real renderer"
)
@pytest.mark.slow
def test_the_scene_is_drawn_before_any_finding_exists(tmp_path):
    """The split, from the renderer's side.

    A geometry payload carries no diagnostics, no proposals and no plan. If the
    renderer needed any of them to draw, this would fail — and that dependency
    is exactly what made the viewport wait for a completed Inspect run.
    """
    payload = geometry_fixture(tmp_path)
    body = json.loads(payload.read_text())
    assert "diagnostics" not in body
    assert "proposals" not in body
    assert "plan" not in body

    environment = dict(os.environ)
    environment.setdefault("DISPLAY", ":1")
    result = subprocess.run(
        [
            NODE, str(PROBE), "--json", "--headless",
            "--url", f"file://{VIEWER}?titan-test-api=1",
            "--geometry", str(payload),
        ],
        capture_output=True, text=True, timeout=300, env=environment,
    )
    report = json.loads(result.stdout)
    assert report["scene"]["atomCount"] > 0, "nothing was drawn from geometry alone"
    assert report["scene"]["bondCount"] > 0


def test_the_surface_is_screen_space_and_not_a_mesh(source: str):
    """The claim: a surface costs the same for any structure.

    A mesh cannot make that claim — its vertex count follows the molecule. This
    one is three viewport-sized textures, so the check is that no vertex or
    index buffer for a surface exists anywhere, and that the passes are
    full-screen.
    """
    assert "SURFACE_DEPTH_VERT" in source and "SURFACE_SHADE_FRAG" in source
    assert "marchingCubes" not in source and "marching_cubes" not in source
    # A full-screen triangle from `gl_VertexID` — no vertex buffer at all.
    assert "gl_VertexID" in source
    assert "surfaceVertexBuffer" not in source and "surfaceIndexBuffer" not in source

    # And its targets are released when it is switched off, which is the whole
    # memory argument: nothing is paid for while the surface is not shown.
    body = source[source.index("setSurface(options)"):]
    body = body[: body.index("setTraceRadius(radius)")]
    assert "releaseSurfaceTargets()" in body


def test_the_surface_targets_do_not_scale_with_the_structure(source: str):
    """The allocation is derived from the viewport, never from the atom count."""
    # Anchored on code: the fixture strips comments, so a banner is not there.
    body = source[source.index("function ensureSurfaceTargets(width, height)"):]
    body = body[: body.index("const camera = {")]
    assert "scene.atomCount" not in body, (
        "the surface targets are sized from the structure, which is the mesh "
        "behaviour this design exists to avoid"
    )
    assert "width * height" in body, "the byte count is not derived from the viewport"


def test_the_tube_shares_the_bond_pass(source: str):
    """A ribbon mesh would be geometry to build, hold and rebuild.

    The tube is the bond program and the bond prism with a different radius, so
    thickness is a uniform and costs nothing to change.
    """
    body = source[source.index("function drawTube()"):]
    body = body[: body.index("function drawLines()")]
    assert "gl.useProgram(bondProgram)" in body, "the tube grew its own program"
    assert "style.traceRadius" in body, "the tube no longer has its own radius"
    assert "drawArraysInstanced" in body


def test_the_tube_is_not_called_a_cartoon_in_the_interface(source: str):
    """Secondary structure is not assigned, so it is a tube and says so."""
    assert "not a secondary-structure cartoon" in VIEWER.read_text()


def test_no_shader_literal_contains_a_backtick():
    """A backtick in a GLSL comment ends the JavaScript template literal.

    It has happened twice, both times in a doc comment naming a uniform, and
    both times the symptom was the whole engine failing to construct — which
    the fallback path turns into "this machine has no WebGL2" rather than into
    an error anybody would read. A one-character typo becoming a silent
    downgrade to the slow renderer is worth a test.
    """
    import re

    source = VIEWER.read_text()
    offenders = []
    for match in re.finditer(r"= `#version 300 es(.*?)`;", source, re.S):
        if "`" in match.group(1):
            offenders.append(source[: match.start()].count("\n") + 1)
    assert not offenders, (
        f"shader literals starting at lines {offenders} contain a backtick, "
        "which terminates the template literal and breaks the whole file"
    )
