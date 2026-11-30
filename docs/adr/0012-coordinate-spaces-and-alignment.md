# ADR 0012 — Three coordinate spaces, one order, one rotation convention

Status: accepted
Date: 2026-07-25

## Context

Following an atom through a trajectory looks like three lines of code: read
`reader.track(index)`, point the camera at each position, done. That version is
wrong in three independent ways, and each way produces a picture that looks
plausible.

The camera lurches a box length when the atom crosses a periodic boundary. It
drifts off-screen with the system's centre of mass. And it cannot distinguish an
ion moving from an ion standing still while the protein moves past it — which is
the actual scientific question in the PfPK2 system.

All three are answered by *which coordinates the position is read from*. So the
coordinates need names, and the names need an order.

## Decision

### Three spaces

| space | meaning |
| --- | --- |
| `raw` | exactly what the integrator wrote; periodic images wherever the simulation left them |
| `imaged` | periodicity resolved against a stated anchor; distances are now minimum-image distances |
| `aligned` | superposed on a reference frame; global translation and rotation removed, absolute positions meaningless |

Every transform declares its input and output space. The frame manifest declares
which space the exported binary is in. The two disagreeing is a bug that would
otherwise show as a structure rotating around coordinates that were never imaged.

### One order

```
raw --[image]--> imaged --[centre]--> imaged --[align]--> aligned
```

Imaging must precede alignment. Alignment computes a centroid and a covariance,
and an atom in the wrong periodic image contributes most of a box length to
both — on the PfPK2 cell, a 158 Å error in a fit whose signal is angstroms.
Reversed, the rotation is dominated by whichever molecules happened to wrap that
frame, and the "aligned" structure wobbles frame to frame.

Centring sits between them because superposition is defined on centred sets.

`spaces.PIPELINE` is data rather than a comment, so `tests/test_spaces.py`
asserts the order. `run_pipeline` refuses a stage whose input space is wrong and
refuses an unrecognised stage name outright — a silently ignored stage is an
alignment that never happened.

### One rotation convention

```
x_aligned = R @ (x − centroid_mobile) + centroid_reference
          = R @ x + t
```

`R` is row-major and multiplies **column** vectors. For an `(N, 3)` array that is
`coords @ R.T`, not `coords @ R`.

This is cpptraj's convention, established by measurement rather than by reading:
a frame was rotated by a known matrix, cpptraj was asked for its fit via
`rmsd ... savematrices`, and the two candidate readings compared.

| reading | RMSD to the reference |
| --- | --- |
| `M @ (x − c)`, column vectors | **1 × 10⁻⁶ Å** |
| `(x − c) @ M`, row vectors | 5.94 Å |

`tests/test_superposition_cpptraj.py` re-runs that measurement.

### Full topology fits; the scene only draws

The superposition is computed on the alignment selection read from the
**topology**, not from the scene. At trace detail the scene holds a fraction of
the atoms, and fitting on whatever happened to be drawn would make the alignment
change when the user changed the level of detail.

The transform therefore travels as nine numbers and three, not as a second copy
of every coordinate. Imaging cannot travel that way — a periodic image is a
per-atom choice and is not affine — so imaging is baked into the exported
binary and alignment is applied by the frontend.

### Science and camera smoothing are separate

Camera smoothing is a visual convenience and lives only in the frontend, in
`stepCamera`. It cannot modify coordinates, reported positions, transforms,
distances, frames, times, or anything the backend exports. Under
`prefers-reduced-motion` the interpolation constant becomes 1 — the target is
centred immediately — and playback continues normally.

## What probing changed

Four assumptions were measured with `toolkit-probe` and three of them were wrong.

### 1. Fractional rounding is not the minimum image

The obvious implementation — to fractional coordinates, round, back again — is
exact for a rectangular box and wrong for a truncated octahedron. **The PfPK2
production system is a truncated octahedron** (a = b = c = 158.228 Å,
α = β = γ = 109.471°).

Over 5,000 random separations in a 40 Å octahedral cell:

| method | disagreements with brute force | worst error |
| --- | --- | --- |
| fractional rounding alone | 1,379 / 5,000 (28%) | **18.0 Å** |
| rounding + 27-neighbour search | 0 / 5,000 | — |

18 Å is nearly half a box length: a visible teleport. `UnitCell.minimum_image`
does the neighbour search, and `test_fractional_rounding_alone_is_wrong_in_a_truncated_octahedron`
asserts the naive method *fails*, so the extra work can only be removed on
evidence.

### 2. `autoimage` is a change of reference frame, not a repair

cpptraj's `autoimage` centres an anchor molecule and images everything else
relative to it. An atom that never moved in the file therefore moves on screen.

Measured on a two-frame trajectory in which three K⁺ ions had **identical**
coordinates in both frames and only the solute moved:

```
K+1: raw displacement 0.000 Å   autoimaged displacement 17.005 Å
K+2: raw displacement 0.000 Å   autoimaged displacement 17.005 Å
K+3: raw displacement 0.000 Å   autoimaged displacement 17.005 Å
```

Following an ion through an autoimaged trajectory shows motion the ion does not
have.

### 3. cpptraj treats ions as *mobile*

From `help autoimage`: the `fixed` set defaults to "all non-solvent non-ion
molecules". Ions are imaged freely, one frame at a time, exactly like water. For
four K⁺ that are the object of study, that is the wrong default.
`nearest_image_to_alignment` exists because of it: it moves the followed atoms
only, and leaves every other coordinate as the integrator wrote it.

### 4. What is *not* claimed

`autoimage_solute` is **not** bit-for-bit cpptraj `autoimage`. It implements the
stated rule — anchor the solute, minimum-image every other molecule to it, whole
molecules only. cpptraj additionally distinguishes `fixed` molecules by
orientation history under `byvec`, and `moveanchor` reassigns the anchor per
molecule. Those are not implemented and are not approximated under the same
name.

## A defect this exposed

The degeneracy test in `superpose` originally rejected any fit whose **smallest**
singular value vanished. That is wrong. A *coplanar* selection has a zero third
singular value and still determines the rotation uniquely, because forcing the
determinant to +1 picks the proper rotation out of the two that fit; only a
*collinear* selection leaves a genuine one-parameter family.

Measured: a coplanar 24-atom set recovers a known rotation to 1.7 × 10⁻¹⁶, and a
collinear one recovers a different rotation that fits equally well.

The criterion is now the **second** singular value. The bug was invisible to
every synthetic test, because a random 3-D point cloud is never coplanar. It
surfaced on the first real cross-check against cpptraj, because tleap builds an
extended peptide *exactly* planar — z extent 0.000 Å.

## Limitations kept deliberately

**Stateless imaging cannot remove every jump — and that is a product decision,
not an oversight.** There are two imaging regimes, they serve different features,
and only one of them exists today.

| | seekable / stateless | continuous / history-dependent |
| --- | --- | --- |
| rule | frame 900 is computed from frame 900 | frame 900 depends on the image chosen at 899 |
| serves | slider, deep links, thumbnails, random access, resumable playback | continuous visual motion, trails, accumulated displacement, video export without jumps |
| costs | can switch image near the half-box locus | not directly seekable |

`nearest_image_to_alignment` is the **stateless** one, because everything Slice 1
and Slice 2 build — a slider, a deep link, a frame index in a URL — requires that
frame 900 be reachable without having drawn 899.

The continuous regime is **not implemented**. When trails, accumulated
displacement or video export arrive, the temptation will be to reuse the
stateless imaging and report the image switch as a bug. It is not a bug; it is
the wrong regime for that feature.

The way to build the continuous one, when it is needed, is periodic checkpoints:

```
frame 0    checkpoint
frame 100  checkpoint
frame 200  checkpoint
...
```

Seeking to frame 950 then replays from checkpoint 900 — fifty frames, not nine
hundred and fifty — so continuity is recovered without giving up the slider.
That keeps both regimes available and makes which one is in use explicit, the
same way the coordinate spaces are.

`test_stateless_imaging_cannot_remove_every_jump` asserts the limitation, so it
cannot be quietly rediscovered as a defect.

**ASCII `.mdcrd` is sequential.** It has no index and no frame boundary marker,
so frame *N* is reachable only by parsing the *N−1* before it. There is no seek
to implement — the information a seek needs is not in the file. The project's own
production runs are 3.3 GB each. `trajectory/preflight.py` reports the format,
the size, the limitation and the cpptraj command that would convert it, and
**does not convert**: writing another multi-gigabyte file is not a reasonable
side effect of opening a trajectory.

## Naming, in the interface and in the code

The three modes are labelled by the **representation** they show, never as a
repair:

```
Raw coordinates
Nearest image to alignment
Aligned internal motion
```

There is deliberately no "Fix PBC" button. Imaging does not fix anything — it
chooses which periodic image to display, and that choice changes distances. A
user who reads "imaged" as "more correct than raw" would trust a picture in
which an ion that never moved appears to travel 17 Å.

In the viewer, nothing is called `frames`. Three different things wanted that
name and the object literal let the last one win, which is how the fps counter
came to increment the trajectory's `ArrayBuffer`. They are now
`trajectoryBuffer`, `renderedFrameCount` and `playbackFrameIndex`.

In the transform payload the target position carries its space in the key:
`target_position_input_space` and `target_position_output_space`. The camera has
to use the one matching the space the atoms are drawn in, and a bare `target`
made the wrong choice invisible.

## The test interface is not a frontend API

Headless screenshots prove that pixels changed. They cannot prove which atom was
selected, which frame was live, which coordinate space was on screen, or whether
the target stayed centred — and those are the claims this slice makes. So the
checks drive the real page through `window.__titan_test__`.

It is a verification surface with a deliberately narrow contract:

- getters only, returning plain serialisable snapshots taken through a
  structured copy, so a check cannot mutate what it is measuring;
- no filesystem paths, file contents or subprocess access;
- a `version` field, so a check can refuse a build it does not understand;
- frozen, so nothing can be bolted onto it later;
- absent unless `?titan-test-api=1` or the `data-titan-test-api`
  attribute asks for it, with a test asserting a default build does not expose
  it.

The name carries the intent. `__titan` would eventually be treated as the
official frontend API by someone in a hurry; `__titan_test__` cannot be.

## Consequences

`ResolvedSelection` now keeps the atom indices the mask selected, not only how
many. The restraint projection was re-parsing a 55 MB topology to recompute an
answer the resolver already had; both callers now read the same list.

`AlignmentSelection.check()` holds the empty/too-small rules, and
`build_follow_plan` re-runs it rather than trusting the caller — a selection can
be constructed directly as well as resolved, and an invariant enforced at one of
two entry points is not enforced. Before that, a hand-built empty selection
raised `ValueError: max() iterable argument is empty` instead of producing a
diagnostic.
