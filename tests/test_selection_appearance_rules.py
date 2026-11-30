"""How a selection is made to stand out, and how it must never be made to.

**Attenuation is a colour operation. It is never transparency.**

Dimming with alpha turned the molecule into an x-ray: these are impostor
spheres and instanced prisms drawn with no depth sorting, so a translucent one
shows every atom behind it and the fold dissolves into overlapping ghosts. The
user's word for it was "raio-x", and they were exactly right.

The rules below are the ones that were arrived at by getting them wrong first:

  1. a dimmed atom stays opaque;
  2. a dimmed bond stays opaque;
  3. an ordinary selection attenuates the rest — it was the one highlight
     channel that did not, which is why a selected residue was invisible;
  4. the selection is drawn clearly larger than the scene, under *every*
     representation;
  5. genuinely translucent representations do not reuse any of this.
"""

from __future__ import annotations

import re

import pytest

from test_viewer_contract import strip_comments
from pathlib import Path

VIEWER = Path(__file__).resolve().parents[1] / "viewer" / "index.html"


@pytest.fixture(scope="module")
def source() -> str:
    return strip_comments(VIEWER.read_text())


def shader(source: str, name: str, until: str) -> str:
    """One shader's source, sliced at the next declaration by name.

    `until` is matched literally, so a caller can end on a function rather than
    on another `const` when the shader is the last one in its group.
    """
    body = source[source.index(f"const {name} = `"):]
    marker = f"const {until}" if until.isidentifier() else until
    return body[: body.index(marker)]


# ------------------------------------------------------------- opacity


def test_a_dimmed_atom_stays_opaque(source: str):
    """The x-ray, stated so it cannot come back."""
    frag = shader(source, "SPHERE_FRAG", "BOND_VERT")
    # The dim branch is now the first of the chain: the clicked atom's own
    # branch moved out of the fragment stage when it became a wider halo.
    branch = frag[frag.index("if (vState > 2.5) {"):]
    branch = branch[: branch.index("} else if (vState > 1.5) {")]

    assert "alpha" not in branch, (
        "the dim branch writes alpha again; attenuation must be a colour "
        "operation, and a translucent impostor is an x-ray"
    )
    assert "mix(base," in branch, "the dim branch no longer desaturates"


def test_a_dimmed_bond_stays_opaque(source: str):
    """A translucent bond behind a translucent sphere was the worst of it."""
    frag = shader(source, "BOND_FRAG", "LINE_VERT")
    branch = frag[frag.index("if (vState > 2.5) {"):]
    branch = branch[: branch.index("} else if (vState > 0.5) {")]

    assert "alpha" not in branch
    assert "mix(base," in branch


def test_the_dim_factor_uniform_is_no_longer_an_alpha(source: str):
    """`uDimFactor` fed `alpha` directly. If it survives, it must not do that.

    Kept as a check on both shaders at once: any future reintroduction of a
    scalar that multiplies alpha in a dim branch is the same defect under a new
    name.
    """
    for name, until in (("SPHERE_FRAG", "BOND_VERT"), ("BOND_FRAG", "LINE_VERT")):
        frag = shader(source, name, until)
        assert "alpha = uDimFactor" not in frag, f"{name} dims with alpha"


# --------------------------------------------------------- what dims what


def test_an_ordinary_selection_does_not_attenuate_the_rest(source: str):
    """This rule is the reverse of the one it replaces, deliberately.

    An ordinary selection *did* attenuate the structure, because the only cue
    was a dashed silhouette and an 18% tint and those cannot be picked out of a
    scene drawn at full weight in the same palette. The halo replaced the cue
    and left the attenuation as a cost with nothing to buy: every element
    colour washed 50% toward one grey-blue the moment a single atom was
    clicked. Carbon, nitrogen and oxygen are the information the viewer exists
    to show; a pointer may not erase them.

    The other channels keep it, and that is the distinction. A restraint
    overlay, a local environment and a finding all mean "look at this subset
    instead of the structure". A selection means "this is where I am in it".
    """
    predicate = source[source.index("function attenuatesTheStructure()"):]
    predicate = predicate[: predicate.index("function syncGLState()")]

    assert "selectionAtoms" not in predicate, (
        "an ordinary selection attenuates the structure again; the halo is the "
        "cue and washing out every element colour is not a substitute for one"
    )

    # The channels it came from still do, which is what makes it a distinction
    # rather than a removal.
    for channel in ("atomHighlight", "environmentHighlight", "highlighted"):
        assert channel in predicate, (
            f"{channel} no longer attenuates the structure; receding the rest "
            "is what that channel is for"
        )


def test_one_predicate_decides_dimming_for_the_atoms_and_the_ribbon(source: str):
    """The two used to disagree, and the ribbon's answer was the wrong one.

    `syncGLState` stopped dimming for an ordinary selection when the halo
    arrived. `applyCartoonState` was not part of that change and went on
    writing STATE_DIMMED into every unselected ribbon vertex, so clicking one
    residue under a cartoon washed the whole fold toward grey — the exact
    effect the atoms had just been freed from, on the representation where it
    is most of the picture.

    Asserted as a single reader rather than as two matching literals, because
    two copies of a rule are what produced the divergence.
    """
    for reader in ("function syncGLState()", "function applyCartoonState()"):
        body = source[source.index(reader):]
        body = body[: body.index("\n  }")]
        assert "attenuatesTheStructure()" in body, (
            f"{reader} decides dimming for itself again instead of reading the "
            "one predicate; that is how the ribbon and the atoms diverged"
        )


def test_clearing_the_selection_stops_dimming(source: str):
    """Nothing may be left attenuated with nothing selected.

    Dimming is *derived* on every call rather than accumulated into a flag: the
    predicate reads the live highlight channels and returns, so there is no
    state that can survive the thing that set it. A `let` that is raised to
    true and never lowered is what this has always been guarding against.
    """
    predicate = source[source.index("function attenuatesTheStructure()"):]
    predicate = predicate[: predicate.index("function syncGLState()")]
    assert "=" not in predicate.split("return", 1)[0].split("{", 1)[1], (
        "the predicate assigns before it returns; dimming is derived from the "
        "live channels on every call and must hold no state of its own"
    )
    for reader in ("function syncGLState()", "function applyCartoonState()"):
        body = source[source.index(reader):]
        body = body[: body.index("\n  }")]
        assert "const dimOthers = attenuatesTheStructure();" in body, (
            "dimming is no longer recomputed per call; a stale flag would "
            "leave the whole structure grey after the selection is cleared"
        )


# ------------------------------------------------------------ the emphasis


def test_the_selection_does_not_change_the_size_of_anything(source: str):
    """Also the reverse of the rule it replaces.

    A selected atom used to be drawn at 1.5x the scene's radius with another
    10% on the atom actually clicked, and a selected bond at twice the scene's
    thickness. That was the same compensation the attenuation was — with no cue
    that survived being small, the selection was made bigger so it could be
    found — and it costs more than it buys: an atom larger than its neighbours
    is a false statement about the structure, and it hides whatever sits behind
    it. The halo is drawn *outside* the geometry, so the geometry is free to
    stay honest.

    Asserted by absence, because the failure mode is a mechanism quietly coming
    back rather than a number drifting.
    """
    for gone in (
        "SELECTION_RADIUS_GAIN",
        "SELECTION_RADIUS_FLOOR",
        "selectionRadiusFor",
        "uSelectionRadiusScale",
        "uSelectionBondRadius",
        "uFocusInflate",
    ):
        assert gone not in source, (
            f"{gone} is back: the selection is changing the size of the "
            "geometry again instead of being outlined"
        )

    # The radius is indexed by the atom's *representation* and by nothing else.
    # A radius that reads the state channel is the mechanism this forbids,
    # whatever it is spelled; a radius that reads the style slot is the
    # per-selection representation, which is a different thing and is allowed.
    vert = shader(source, "SPHERE_VERT", "SPHERE_FRAG")
    radius = re.search(r"float r = max\(([^;]*)\);", vert)
    assert radius, "the sphere's radius is no longer one expression"
    assert "uStyleScale[slot]" in radius.group(1), (
        "a selected atom is no longer drawn at its own representation's radius"
    )
    assert "state" not in radius.group(1), (
        "the radius is computed from the selection state again"
    )
    assert "r *= " not in vert, "something still inflates the radius per state"

    bond = shader(source, "BOND_VERT", "BOND_FRAG")
    thickness = re.search(r"float bondRadius = ([^;]*);", bond)
    assert thickness, "the bond's radius is no longer one expression"
    assert "uStyleBondRadius" in thickness.group(1), (
        "a selected bond is no longer drawn at its own representation's "
        "thickness"
    )
    assert "state" not in thickness.group(1), (
        "the bond's thickness is computed from the selection state again"
    )


def test_the_primary_atom_is_still_distinguishable_from_the_set(source: str):
    """Set and anchor are different things and must look different."""
    vert = shader(source, "SPHERE_VERT", "SPHERE_FRAG")
    # Both are haloed; the anchor's is wider. It used to be a solid ring versus
    # a dashed one, drawn inside each atom — two patterns that were
    # indistinguishable from each other once the atoms were small.
    assert "state > 3.5 ? uHaloFocusPixels : uHaloPixels" in vert, (
        "the clicked atom is no longer distinguishable from the rest of the set"
    )


# ------------------------------------------- what must not reuse the rule


def test_the_surface_mesh_does_not_use_the_dim_channel(source: str):
    """The surface is *legitimately* translucent, and is a different thing.

    It has its own `uOpacity`, deliberately: a user asking for a 40% surface is
    asking to see through it. Attenuation is not that, and the two must not be
    driven by one uniform — the moment they are, dimming the scene makes the
    surface disappear, or a translucent surface makes the atoms x-ray again.
    """
    frag = shader(source, "MESH_FRAG", "LINE_VERT")
    assert "uOpacity" in frag, "the surface lost its own opacity control"
    assert "uDimFactor" not in frag
    assert "vState" not in frag


def test_the_screen_space_surface_does_not_use_the_dim_channel(source: str):
    body = source[source.index("const SURFACE_SHADE_FRAG = `"):]
    body = body[: body.index("const SPHERE_VERT")] if "const SPHERE_VERT" in body else body[:4000]
    assert "uDimFactor" not in body
    assert "vState" not in body


def test_the_line_pass_does_not_dim_with_alpha(source: str):
    """Overlay lines carry their own alpha for a different reason.

    A measurement's dashed line is drawn translucent on purpose. That is not
    attenuation, and it must not be routed through the dim factor.
    """
    frag = shader(source, "LINE_FRAG", "function compile(")
    assert "uDimFactor" not in frag
    assert "vState" not in frag


# ------------------------------------------------ the outline, and what it names


def test_the_outline_is_the_silhouette_of_the_selection_not_of_each_atom(source: str):
    """Eight circles are not an outline.

    Drawn per atom, every ring includes the arcs that fall *inside* the
    selection, so a residue reads as a pile of overlapping bubbles and an atom
    hidden behind another still contributes a ring around nothing. Whether a
    pixel is inside the union of eight discs is a *coverage* question, and no
    arrangement of depth tests answers it — which is why there is a stencil.

    The order matters as much as the mask: the outline is drawn after the
    geometry, so it is also occluded by whatever is genuinely in front.
    """
    assert "stencil: true," in source, (
        "the context lost its stencil buffer, so the outline cannot be masked "
        "to the silhouette of the union"
    )
    body = source[source.index("function beginPass(want)"):]
    body = body[: body.index("function pixelScale")]
    assert "gl.stencilFunc(gl.ALWAYS, 1, 0xff)" in body, "the mask cannot be written"
    assert "gl.stencilFunc(gl.NOTEQUAL, 1, 0xff)" in body, (
        "the outline is no longer restricted to outside the mask"
    )

    frame = source[source.index("draw(width, height) {"):]
    frame = frame[: frame.index("pick(x, y, width, height, scale, fresh)")]
    mask = frame.index("drawSelectionHalo(height, false, true)")
    ring = frame.index("drawSelectionHalo(height, false, false)")
    atoms = frame.index("drawSpheres(false)")
    assert atoms < mask < ring, (
        "the outline must be drawn after the geometry and after its own mask, "
        "or it is a circle around every atom instead of one silhouette"
    )


def test_the_selection_is_named_on_the_molecule(source: str):
    """The outline says *where*. Something has to say *what*.

    With the identity only in a side panel, answering "what did I just click"
    costs a glance away from the molecule and back. The tag names the entity at
    the current level — one residue is its label and not eight atom names —
    and it is not the Labels tool, which names every atom and answers a
    different question.
    """
    assert 'id="selectionTag"' in source
    body = source[source.index("function renderSelectionTag()"):]
    body = body[: body.index("function renderLabels(clear)")]

    assert "state.selectionLevel === 'residue'" in body, (
        "the tag no longer follows the selection level, so a selected residue "
        "would be named after one of its atoms"
    )
    assert "residues} residues" in body, "a multi-selection is not named as a set"
    # It follows the camera, and it goes when the selection does.
    assert "engine.project(members" in body
    assert "tag.hidden = true" in body



# ------------------------------------------- the ribbon gets the same outline


def test_the_ribbon_is_outlined_rather_than_repainted(source: str):
    """The cartoon had no outline at all, and its tint was the wrong colour.

    Under a cartoon no polymer atom is drawn, so no atom carries the selection
    draw byte, so `drawSelectionHalo` returns "nothing is selected" — measured,
    with 14 atoms selected. The only cue left was the cartoon fragment shader
    mixing the selected residue 45% toward `uSelectColour`, which is
    [0.184, 0.435, 0.929] — blue, on a ribbon whose own palette is blue-grey,
    while every other selection in the application is outlined in
    `haloColour` green. The user reported that selecting on the cartoon shows
    nothing, and that is what it showed.

    Asserted by absence *and* presence: the tint gone, the outline there.
    """
    frag = shader(source, "CARTOON_FRAG", "MESH_VERT")
    assert "uSelectColour" not in frag, (
        "the ribbon repaints the selected residue again; an indicator that "
        "recolours the thing it points at is two cues for one fact"
    )
    assert "uOutlineColour" in frag and "uOutlinePass" in frag, (
        "the ribbon's outline is gone, and nothing else marks a selection "
        "under a cartoon"
    )
    assert "function drawCartoonOutline" in source


def test_the_ribbon_outline_is_the_same_green_as_the_atoms(source: str):
    """One selection colour, or the cue means something different per pass."""
    body = source[source.index("function drawCartoonOutline"):]
    body = body[: body.index("\n    }")]
    assert "style.haloColour" in body and "style.selectColour" not in body, (
        "the ribbon outlines the selection in a colour the atoms do not use"
    )
    assert "style.haloOccludedColour" in body, (
        "the part of the ribbon behind the fold is no longer marked, so a "
        "selection you cannot see is indistinguishable from none"
    )


def test_the_ribbon_outline_masks_before_it_rings(source: str):
    """Whether a pixel is inside the union is coverage, not depth.

    Without the stencil mask every ring of the sweep outlines itself and a run
    of selected residues comes out striped rather than as one shape. The same
    reasoning, and the same three stages, as `drawSelectionHalo`.
    """
    body = source[source.index("function drawCartoonOutline"):]
    body = body[: body.index("\n    }")]
    assert "stencil: 'write'" in body and "stencil: 'outside'" in body, (
        "the ribbon's outline no longer masks, so each ring outlines itself"
    )
    assert "gl.clear(gl.STENCIL_BUFFER_BIT)" in body, (
        "the ribbon's outline assumes a clean stencil; the atom halo writes "
        "the same value into the same buffer later in the frame"
    )


def test_an_int_uniform_shared_by_both_cartoon_stages_is_precision_qualified(
    source: str,
):
    """This one takes the whole renderer down, silently, from a comment-free typo.

    `precision highp float` says nothing about int, whose default is highp in a
    vertex shader and mediump in a fragment one. A bare `uniform int` declared
    in both stages therefore fails to *link* — "Precisions of uniform
    'uOutlinePass' differ between VERTEX and FRAGMENT shaders" — the cartoon
    program is dropped, and the renderer falls back to Canvas 2D for the whole
    session. Nothing about the picture says which uniform did it.
    """
    vert = shader(source, "CARTOON_VERT", "CARTOON_FRAG")
    frag = shader(source, "CARTOON_FRAG", "MESH_VERT")

    def ints(stage: str) -> dict[str, str]:
        return {
            name: qualifier.strip()
            for qualifier, name in re.findall(
                r"uniform\s+(lowp\s+|mediump\s+|highp\s+|)int\s+(\w+)\s*;", stage
            )
        }

    shared = set(ints(vert)) & set(ints(frag))
    assert "uOutlinePass" in shared, "the outline's pass selector is gone"
    for name in sorted(shared):
        assert ints(vert)[name], (
            f"uniform int {name} is unqualified in CARTOON_VERT; it is highp "
            "there and mediump in the fragment stage, so the program will not "
            "link and the renderer falls back to Canvas 2D"
        )
        assert ints(vert)[name] == ints(frag)[name], (
            f"uniform int {name} is {ints(vert)[name]} in the vertex stage and "
            f"{ints(frag)[name]} in the fragment stage; the program will not link"
        )
