# The selection halo

The selection was correct and hard to see. The cue was a ring drawn *inside*
each selected atom's own disc — solid on the clicked atom, dashed on the rest,
plus an 18% colour wash. Three marks, all of them a fraction of an object that
is often ten pixels across, so all three vanished at exactly the zoom where a
user needs to find what they clicked.

## What the established viewers do

| | indicator |
|---|---|
| [ChimeraX](https://www.cgl.ucsf.edu/chimerax/docs/user/selection.html) | green **outline** around the selection |
| [Mol\*](https://molstar.org/viewer-docs/making-selections/) | green tint plus a dedicated **marking pass** that outlines visible *and hidden* parts |
| [PyMOL](https://pymol.org/dokuwiki/doku.php?id=setting%3Aselection) | indicator dots on each atom, sized in **pixels** (`selection_width` 3–10) |

Two things are common to all three and neither was true here. The indicator is
a **separate layer** that never mutates the representation's own colour, and
its size is in **screen space**, not in the object's units.

## What was built

One pass over the same instances, with one uniform flipped: the vertex stage
inflates the radius by a fixed number of *pixels* and the fragment stage paints
it flat. Drawn before the real atoms and bonds, which then cover the middle and
leave the rim. Two extra draw calls, and only while something is selected — no
new geometry, no new buffers, nothing per selected atom.

- `haloPixels: 4.0` — measured by looking. Two reads as anti-aliasing against a
  white background; above about six the halos of one residue merge into a blob
  that hides the atoms they point at.
- `haloFocusPixels: 6.5` — the atom actually clicked, so it stays identifiable
  inside a haloed residue. That replaces "solid ring versus dashed ring", two
  patterns that became indistinguishable once the atoms were small.
- The dashed ring and the solid focus ring are gone. The wash stays at 0.14,
  which is what keeps a selected atom legible when a neighbour covers its rim.

Because the halos of adjacent atoms merge, a selected residue reads as one
outline around the residue rather than as eight separately marked atoms —
which is the ChimeraX effect, arrived at without a screen-space pass.

## The trap in the middle of it

The halo has to be **behind** the geometry it outlines, or the fatter shell
wins the depth test and paints over the very atom it is pointing at.

For the spheres that is a one-line change: the halo writes `gl_FragDepth` at
the atom's *centre* rather than at its own surface, so the real atom's front
face is always in front of it. The impostor already wrote `gl_FragDepth` on
every path, so nothing else changed.

The bonds were not so lucky. Writing the axis depth in the fragment stage
looked equivalent and was not: **GLSL ES leaves the depth undefined for every
path of a shader that assigns `gl_FragDepth` on some other path.** The bond
shader had never written it, so making the halo branch write it left every
ordinary bond in the scene sorting at random. It was measurable — the whole
molecule shifted 18% in colour — and it was not obviously a depth problem to
look at. The halo shell is now biased backwards in view space in the vertex
stage instead, which needs no `gl_FragDepth` at all and leaves early-Z intact.

Isolated by setting `haloPixels` to zero: the shift stayed, so the halo was not
the cause and the depth write was.


## Second round: colour, size, and the occluded part

Three changes, all asked for after looking at the first version.

**The structure is no longer attenuated.** An ordinary selection used to set
`dimOthers`, washing every element colour 50% toward one grey-blue the moment a
single atom was clicked. That was there because the old cue could not be picked
out of a scene at full weight; with the halo carrying it, the attenuation was a
cost with nothing to buy. Carbon, nitrogen and oxygen are the information the
viewer exists to show. The other highlight channels keep it — a restraint
overlay, a local environment and a finding all mean "look at this subset
*instead of* the structure", where a selection means "this is where I am in
it".

**The selection changes no size.** A selected atom was drawn at 1.5x the
scene's radius, the clicked one at another 10% on top, and a selected bond at
twice the scene's thickness. Same compensation as the attenuation, same
verdict: an atom larger than its neighbours is a false statement about the
structure and it hides whatever is behind it. `SELECTION_RADIUS_GAIN`,
`SELECTION_RADIUS_FLOOR`, `selectionRadiusFor`, `uSelectionRadiusScale`,
`uSelectionBondRadius` and `uFocusInflate` are gone rather than set to
neutral values, so the mechanism cannot come back by a number being edited.

**The occluded part is outlined**, which is the thing
[Mol\*'s marking pass](https://molstar.org/viewer-docs/making-selections/)
does and the reason to copy it: a selection behind the fold is otherwise
indistinguishable from no selection at all, and rotating to hunt for it is
exactly what a marker should save you.

Two properties make it safe. The halo is now an **annulus** — the fragment
stage discards everything inside the atom's own silhouette — so what appears
over the geometry in front is a *ring*, never the atoms themselves. And the two
passes are exact complements: the visible ring draws where the selection passes
`LEQUAL`, the pale one where it fails, using `depthFunc(GREATER)` with depth
writes off. Drawn with no depth test at all, as it was first written, the pale
ring simply painted over the strong one everywhere and the whole selection came
out uniformly faint.

Bonds are in the visible pass only. A bond halo is a fatter prism whose
*surface* is the ring, so there is no interior silhouette to discard against;
without depth it would be a solid stick painted over whatever is in front of
it. The honest limit is that an occluded selection is marked by its atoms and
not by its bonds.

The two guards that encoded the old decisions were **inverted**, not deleted:
`test_an_ordinary_selection_does_not_attenuate_the_rest` and
`test_the_selection_does_not_change_the_size_of_anything` state the new rule
and carry why the old one existed, so neither behaviour can return unnoticed.
