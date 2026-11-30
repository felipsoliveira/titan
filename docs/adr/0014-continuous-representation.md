# ADR 0014 — Two temporal regimes, whole entities, and checkpoints

Status: accepted
Date: 2026-07-26

## Context

ADR 0013 recorded that the stateless regime can change an entity's periodic
image between neighbouring frames near the half-box locus, and that this is the
regime behaving as designed rather than a defect. Trails and video export make
that visible, so the continuous representation has to exist before either.

## Decision

### Two regimes, neither called correct

| | seekable / stateless | continuous / history-dependent |
| --- | --- | --- |
| rule | frame *n* is reconstructed from frame *n* | frame *n* is placed in continuity with *n−1* |
| serves | slider, deep links, thumbnails, independent inspection | playback, and later trails and video |
| costs | the image can change near the half-box locus | needs sequential processing or a checkpoint |

They answer different questions. `TEMPORAL_DESCRIPTIONS` is asserted in a test
to contain neither "correct" nor "true" for either regime.

The existing seekable results are unchanged: continuity is a second buffer, not
a replacement.

### The unit is the connected molecule

Choosing an image per atom tears molecules. The unit comes from the topology's
bond graph, and every atom of an entity receives **one** shift.

`ImagingEntity` carries `entity_id`, `atom_indices`, `residue_indices`,
`category`, `connectivity_source` and `anchor_policy`.

**Classification is carried, not re-derived.** The Inspector already decided
what each residue is; that decision now travels through
`ResidueMappingEntry.residue_class` into `EntityLineage.residue_class` and is
translated — not recomputed — into an imaging category. Re-deriving it in the
trajectory module from names like `WAT` or `K` would be a second definition of
what counts as water, and the two would drift the first time a name was added to
one list only.

An entity whose class does not resolve is kept **whole**, imaged about its
geometric centre, and reported. It is never assumed to be solvent or an ion:
those have different anchor policies, and guessing either moves it for the wrong
reason.

### Anchor policies, named honestly

| category | anchor |
| --- | --- |
| `polymer` | `semantic_selection` — the resolved selection, e.g. `protein_backbone` |
| `ligand_or_cofactor` | `geometric_centre` |
| `solvent_molecule` | `geometric_centre` |
| `ion` | `single_atom` |
| `unknown_nonpolymer` | `geometric_centre`, with a classification warning |

`geometric_centre` is the mean of the atom positions and is called that. It is
**not** a centre of mass: this module does not validate masses, and naming one
the other is exactly the quiet error the project keeps finding.

### Two steps per entity, in this order

```
1. make-whole intramolecular   reassemble across the boundary, from the bonds
2. continuous placement        one lattice shift for the whole entity
```

Make-whole walks the bond graph from the lowest topology index, so the result
does not depend on the order bonds appear in. Cycles are **checked**: a ring that
closes onto a different image than the path around it is reported rather than
resolved by whichever path arrived first.

The order matters. Placing an entity whose atoms are split would anchor it on a
centroid lying halfway across the box.

### State is a position, not an integer

`ContinuousEntityState.previous_unwrapped_anchor` is a coordinate. Under NPT the
cell breathes, so a shift recorded as `(1, 0, 0)` is a different displacement in
every frame. A test drives a box oscillating by ±2% and asserts the reconstructed
step stays 1.700 Å.

### Ambiguity is bounded by the cell, not by a guess

A displacement is unambiguous below **half the smallest perpendicular width**
between opposite faces — the standard minimum-image condition. For the
truncated octahedron this is *not* half the edge: 16.45 Å against 20.14 Å for a
40.28 Å cell.

Two things are flagged: the runner-up replica being nearly as good, or the
accepted step already reaching the limit. The policy is `block` by default;
`warn_and_choose_deterministically` is available and explicit.

### Checkpoints

`ContinuousCheckpoint` carries `frame_index`, `algorithm_version`,
`trajectory_identity`, `trajectory_hash`, `topology_hash`,
`entity_partition_hash`, `periodicity_policy`, `ambiguity_policy`,
`anchor_configuration`, `cadence` and `entity_states`.

A mismatch on **any** of those refuses the checkpoint entirely. There is no
partial reuse: shifts computed for a different arrangement of atoms would move
the wrong molecules and produce something that looks like a plausible
trajectory.

Checkpoints are produced by replaying to each cadence point, so a stored
checkpoint is exactly what a replay would have produced — not a separately
maintained accumulator that could drift from it.

## Probing, and three hypotheses it overturned

### 1. `unwrap bymol` does not repair a split molecule

Expected: `unwrap bymol` reassembles molecules. Measured, on a system whose
molecules were deliberately split by per-atom wrapping (longest "bond" 64.7 Å):

| command | longest bond, frame 3 | molecules intact |
| --- | --- | --- |
| input (split) | 45.96 Å | no |
| `autoimage` | 45.96 Å | no |
| `image bymol` | 45.96 Å | no |
| `unwrap byatom` | 64.71 Å | no |
| `unwrap bymol` | 45.96 Å | no |
| `unwrap byres` | 45.96 Å | no |

**No cpptraj mode reassembles a split molecule.** They shift a molecule as a
block; a molecule already split stays split. `unwrap byatom` makes it worse,
freezing the frame-0 split into every later frame.

### 2. cpptraj has no make-whole because MD toolkit never needs one

Expected: make-whole would be a routine repair. Measured on real sander output —
20 frames, 12,225 atoms — the **longest bond is 1.897 Å**. sander writes
molecules whole.

So `make_whole` here is a guard against foreign or reprocessed input, and on
MD toolkit output it should change nothing. Two tests assert exactly that, including
one on a real tleap system where it moves **0 atoms**. If it ever starts moving
atoms on MD toolkit output, something upstream changed and that is worth noticing.

### 3. Fractional rounding is *not* wrong for unwrapping

ADR 0012 recorded that fractional rounding gives the wrong minimum image 28% of
the time in a truncated octahedron. That is a different question from unwrapping,
and applying the earlier figure here would have been wrong.

Measured in a 40.28 Å octahedron (smallest perpendicular width 32.89 Å):

| true step | fractional rounding wrong | exact 27-image search wrong |
| --- | --- | --- |
| 1–15 Å | 0 / 3000 | 0 / 3000 |
| 18 Å | 736 / 3000 | 0 / 3000 |
| 20 Å | 1500 / 3000 | 0 / 3000 |
| 25 Å | 2262 / 3000 | 2859 / 3000 |

Three regimes: below the unambiguous radius everything works; above it rounding
fails and the search still recovers; beyond the minimum-image limit **no method
can**, because the information is not in the data.

`cpptraj unwrap bymol scheme frac` recovers a well-sampled 3 Å/frame walk in
that octahedron with **0.0000 Å** error over 30 frames.

### 4. `scheme tor` refuses triclinic cells

cpptraj reports: "Toroidal-preserving-view unwrap calculation currently only
works for X-aligned orthogonal cells." Only `scheme frac` is comparable in the
octahedron.

### 5. `unwrap bymol` anchors on the first atom

"By molecule using all atoms based on first atom position." The anchor here is
per category. On a rigid molecule both give the same replica, which is why the
two agree.

## Equivalence with cpptraj

| behaviour | status |
| --- | --- |
| continuous placement of whole molecules, well-sampled | **equivalent** to `unwrap bymol scheme frac`, agreeing to < 1e-3 Å on a truncated octahedron |
| make-whole | **no equivalent exists** in cpptraj; asserted by test |
| per-atom unwrapping | **deliberately different** — `byatom` is cpptraj's default and is what this module forbids |
| anchor choice | **compatible, not identical**: first atom versus per-category |
| `scheme tor` | **not applicable**; cpptraj refuses triclinic |

## The limitation that cannot be fixed

A true step of 21 Å in a 30 Å box is stored as a −9 Å step. Those are the *same
numbers*: nothing distinguishes "moved 21 Å forward" from "moved 9 Å backward".
The reconstruction takes the short path, reports no ambiguity — there is none to
see — and is wrong.

No algorithm can do better. What can be done is to say so, which is why
`test_a_step_far_past_the_limit_is_silently_reconstructed_the_short_way` asserts
the wrong answer rather than hoping for the right one.

## Bugs this surfaced

**`_second_best` excluded exact ties.** It filtered candidates by
`distance > best`, which removes the replica that is *equally* close — the one
case that is definitely ambiguous. An exact half-box step came back with a
27.7 Å margin and looked well determined. It now excludes by **shift**.

**The temporal facts were rendered once.** The panel showed "checkpoint 0,
frames replayed 0" while the viewer was at frame 47 and the test interface
correctly reported checkpoint 40 and 7 frames. Same class as the stale RMSD and
the frozen measurement: a value computed at render time and never refreshed. The
three per-frame values now have ids and are updated with the frame.

Worth noting how it was found: the **test API was right and the display was
wrong**. Only looking at the screenshot caught it.

**`imaged → imaged` over a continuous buffer.** The continuous regime supersedes
the periodic representation — continuity has already chosen every image — so
reporting the representation's space would put a false label over the buffer,
exactly as "Raw coordinates / imaged → imaged" did. `effectiveSpaces` now
accounts for the temporal axis and the panel says `periodic images: chosen by
continuity`.

## Visual validation

`class="active"` is not proof that anything is on screen. Two tests now ask the
browser directly: one reads the **computed style** of an active control and
requires an opaque background distinct from the inactive one and a real bounding
box; the other collects the bounding boxes of every visible panel and fails on
any overlap. Both exist because the corresponding defects shipped and survived
DOM checks and screenshot hashes for a whole slice.

## Out of scope

Trails, path lines, accumulated displacement, video export, contacts over time,
occupancy, automatic events, angles, dihedrals, chemical coordination, NetCDF
conversion, trajectory writing, Tauri, editing, distributed checkpoints and
remote streaming.
