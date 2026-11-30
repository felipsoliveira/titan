# The selection outline: colour, silhouette, and a name

Three complaints, all from looking at the previous version: the colour was bad,
the picture was odd, and it did not say what had been selected.

## Colour — green, not blue

Blue was the product's accent and it was the wrong choice here: it is
*nitrogen's* colour. A nitrogen inside a blue outline beside a nitrogen outside
one is a puzzle, not a cue. [ChimeraX](https://www.cgl.ucsf.edu/chimerax/docs/user/selection.html)
and [Mol\*](https://molstar.org/viewer-docs/making-selections/) both settled on
green for the same reason — no common element is green. This is the shell's own
green, so it stays inside the design system while sitting outside CPK. The
faint wash on the selected atoms and bonds follows the outline's colour instead
of contradicting it.

## Silhouette — one outline, not eight circles

`01-before-rings-per-atom.png` versus `02-after-union-silhouette.png`.

Drawn per atom, every ring includes the arcs that fall *inside* the selection,
so a residue read as a pile of overlapping bubbles — and an atom hidden behind
another still contributed a ring around nothing.

Whether a pixel lies inside the union of eight discs is a **coverage** question.
No arrangement of depth tests answers it, which is what the first two attempts
got wrong. It takes one stencil bit:

1. **mask** — the selection's whole 2D footprint at its true radius, stamped
   into the stencil with colour and depth writes off, depth test off;
2. **visible** — the inflated shape, kept only *outside* the mask, where it
   passes the scene's depth;
3. **occluded** — the same, where it fails (`depthFunc(GREATER)`), in a paler
   tone. Mol\*'s marking pass.

All three run after the geometry, so the outline is also occluded by whatever
is genuinely in front. Three extra draw calls over the selection's instances,
and only while something is selected.

## A name on the molecule

`03-named-on-the-molecule.png`, `04-two-residues.png`.

The outline says *where*. Nothing said *what*: the identity lived only in a
side panel, so answering "what did I just click" cost a glance away from the
molecule and back. A tag now names the entity **at the current level** — one
residue is `ASN A/8`, not eight atom names; two are `2 residues` — anchored at
the centroid of the members actually on screen and moving with the camera.

It is not the Labels tool, which names every atom of the selection and answers
a different question.

## Found and not fixed: the panel disagrees with the viewport

`06-viewport-says-GLU-A14.png` and `07-panel-says-LEU-A7.png` are the same
click, in a freshly started app, four seconds apart from each other.

- the viewport outlines one atom and the tag reads **N · GLU A/14**
- the shell's panel reads **1/A/7#1:CB, LEU A/7, scene 52**

The renderer's id buffer is the authority for what is under the pointer, and
the hover tooltip, the outline and the tag all agree with each other. The panel
does not.

**This predates the work in this round.** The first capture of the session —
before any change to the shell — already showed the panel reading
`LEU A/7 CB scene 52` while the renderer's hover read `N · GLU 1/A/14#1` at the
same pointer position. It was dismissed at the time because the box turned out
to be the hover tooltip rather than the selection. The tag is what makes it
undeniable: the viewer now states its own answer on the picture, beside the
shell's.

What is ruled out: the backend indexes the same geometry payload the renderer
does (`WorkspaceService.index` is built from `self.payload`), so scene indices
are not being compared against topology indices at that boundary. The viewer
emits `scene_atom_index: state.focusAtom`, which is the primary atom's own
index. The smoke script's `workspace.select` calls bypass `ws.select` and so do
not populate this panel.

What is not ruled out, and is where to look next: whether `atom_selected`
reaches `onOrbitEvent` for every click, and whether `refreshPanels` is being
given the selection it thinks it is. That needs the shell instrumented — the
test API inside the iframe plus a log line at the boundary — rather than more
screenshots, which is how this round found it and also where this round stopped.
