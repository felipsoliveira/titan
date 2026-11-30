# Two cartoon defects, and what was actually wrong

Fixture: `tests/fixtures/inspector/beta_protein_g.pdb` (1PGB, protein G B1).
Camera: yaw 0.900, pitch 0.350, zoom 3.709 — set explicitly, identical in every
before/after pair. Residue: THR A/2 (`1/A/2#1`, 7 atoms, 8 bonds).

Regenerate with:

```
node tools/diagnose_cartoon.mjs --geometry <payload.json> \
     --residue "THR A/2" --blotchZoom 3.709 --out /tmp/shots
```

## 1. Selected sticks did not appear over a cartoon

`01-selection-before-after.png`, `02-selection-evidence.png`.

**Root cause.** `drawSpheres` and `drawBonds` opened with

```js
if (!scene.atomCount || !style.showAtoms) return;
if (!scene.bondCount || !style.showBonds) return;
```

and `REPRESENTATION_SETTINGS.cartoon` is `{showAtoms: false, showBonds: false}`.
Both passes therefore returned **before `useProgram`**, so no draw call was ever
issued no matter what was selected. The selection state was entirely correct the
whole time — the trace shows 7 atom indices, 8 bonds, the draw bytes written,
`DRAW_SELECTION` on all seven — and none of it reached the GPU. Nothing in the
renderer reported this: `drawCalls` was simply one lower than it should have
been, which is indistinguishable from a frame that had nothing to draw.

The rule is now `visibleAtom = representationAllowsAtom OR atomIsSelected`, and
the same for bonds. The representation is **not** changed by selecting; the
scene stays a cartoon and the selected atoms get an extra pass at their own
radii, decided per instance in the vertex shader from the draw byte.

## 2. A dark angular wedge on the ribbon

`03-blotch-diagnosis.png`.

Two independent defects were found. Only the second caused the wedge.

**Defect A — the ribbon was wound inside out.** 8,800 of 8,816 swept triangles
had their winding opposite to their own vertex normals; the 16 cap triangles
were correct. Under `cullFace(BACK)` that culls the wall facing the camera and
draws the one behind it: the ribbon was the *inside* of its own tube, and its
depth was the far wall's. The winding view (bottom row) shows this immediately —
the entire ribbon back-facing, in red. It survived unnoticed because the
silhouette is nearly identical and the fragment shader's two-sided normal flip
put the shading back. **Fixing it did not change the picture**, which is exactly
why it had to be found by measurement rather than by looking.

**Defect B — one light, and the wedge.** The ribbon was lit by a single key with
`max(dot(N, key), 0.0)`. Every face turned more than 90° from it landed on flat
`base * ambient` — 28.5% of this ribbon's vertices, 1,262 of 4,426 — with *no
gradient at all*, against neighbours at up to 1.17 (which also clipped to
white). A 2.8× step whose boundary falls on the ribbon's own edge, because that
is where the surface turns: a hard, angular, uniformly dark patch.

The unlit view (second row) is the proof that this is lighting and not geometry:
before and after are identical, so the mesh, the frames and the colours were
never wrong. The frames measure clean too — 0 flipped, 0 kinked, 0 left-handed,
0 degenerate triangles out of 551 rings.

Fixed with a key and a weaker roughly-opposite fill, both with positive z so no
camera-facing normal can miss both, and with the same `ambient + lambert *
(1 - ambient)` curve the sphere and bond passes use. Unlit vertices: 1,262 → 14.
Pixels at or below flat ambient: 28.3% → 1.9%.

## Known and not fixed this round

`getCartoonTriangles` reports 3,347 of 8,816 triangles whose vertex normals are
more than 18° from their own face normal, worst case 78°. These are the corner
and thin-edge triangles of the squared-off cross-section: `cartoonRing` computes
ellipse-gradient normals for a profile that is a rectangle. It is confined to
the ribbon's thin edges — a one-to-three pixel sliver — and it is not the wedge.
Fixing it properly needs the four corners split so each face can carry its own
normal, which is a change to the cross-section's topology and belongs with the
β/arrow work rather than here.

`getCartoonFrames` also reports a width step of 0.79 Å between adjacent rings
where the arrowhead flare begins — the flare starts at full width instead of
from zero. Also deferred to the arrow work.
