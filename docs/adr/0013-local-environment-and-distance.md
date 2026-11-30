# ADR 0013 — Camera, coordinates, and what "6 Å away" means

Status: accepted
Date: 2026-07-25

## Context

ADR 0012 named three coordinate spaces and put them in a fixed order. It left
one thing entangled, and the entanglement produced a label that was simply
false. The panel read

```
Raw coordinates
imaged -> imaged
```

because `highlight` — a *camera* mode — had been given the name of a coordinate
space. A user reading that is told the picture is unprocessed when it is not.

Measuring distances then raises the same question from the other side. "How far
apart are these two atoms?" has an easy wrong answer — subtract the stored
coordinates — that in a periodic box can be 150 Å out for a contacting pair.

## Decision

### Two axes, never one

```
camera_mode                  where the viewpoint is
  highlight                  mark the target, do not move
  follow_target              keep the target framed

coordinate_representation    what the coordinates mean
  raw                        as the integrator wrote them
  nearest_image_to_alignment periodicity resolved against the fit selection
  aligned_internal_motion    superposed on a reference; global motion removed
```

Every combination is legal — including `highlight` + `aligned_internal_motion`,
which the old enumeration could not express. Neither axis moves the other:
switching the camera cannot change the space, the target or the frame;
switching the representation cannot change the target or restart playback.

`raw` combined with any periodicity is **refused**, not relabelled. That is the
only way the label and the coordinates cannot disagree.

`resolve_representation` is the single definition; the viewer's
`effectiveSpaces` mirrors it and `tests/test_representation.py` asserts the two
agree. Old `mode=` deep links still work and say what they were translated into
— a silent reinterpretation would hide exactly the conflation being removed.

### Distance: image first, rotate second

```
raw coordinates
  -> minimum image chosen in the periodic space
  -> minimum displacement vector
  -> optional rotation into the aligned space
  -> distance
```

**Measuring after alignment is not an error.** A rigid transform preserves the
norm of a difference: the translation cancels in `B − A` and the rotation is
orthogonal. So

```
‖d_imaged‖ == ‖R · d_imaged‖
```

Verified on the real system to `0.000e+00 Å` — bit-identical, not merely close.

**Choosing the image after alignment is an error.** The box belongs to the frame
it was written in; the aligned space is a rotated copy of it, and asking the
unrotated cell for a minimum image asks the wrong lattice. If a box were ever
needed in the aligned space its vectors would have to be rotated too.
`test_imaging_after_alignment_would_use_the_wrong_lattice` asserts the two
orders give different answers, so the ordering cannot be "simplified" away.

Quantities that are **representation-dependent** — absolute position,
displacement from the origin, orientation against the laboratory axes,
accumulated path — are deliberately absent. They are not invariant under the
alignment, and reporting them beside an invariant distance would imply they were.

### Neighbours carry their replica

A distance cannot say where to draw a neighbour. `NeighborHit` carries
`displacement_imaged` and `lattice_shift`, so the viewer places the neighbour in
the image the measurement used:

```
neighbour_aligned = target_aligned + R · displacement_imaged
```

Drawing it where the file stores it while labelling it 3 Å produces a picture
that contradicts its own annotation. Nothing modifies the scene's coordinates:
the substitution happens during projection, so turning the environment off
restores the picture exactly.

### The tie-break

Two replicas can be exactly equidistant — the half-box locus. The **distance is
unambiguous**; which replica is *drawn* is a choice. The rule:

> Fractional rounding first (numpy's round-half-to-even), then the 27 correction
> offsets searched in order of magnitude with `(0, 0, 0)` first, keeping the
> earliest on a tie.

In words: **the image nearest the one the file already stores.** Ties are
reported (`MEASUREMENT.EQUIDISTANT_REPLICA`) rather than resolved in silence.

### Science and picture are counted separately

```
selected by topology   the science
drawn in scene         what this level of detail can show
omitted by detail      the difference
```

`drawn + omitted == selected`, always. The search runs against the full topology
and the full frame, never against the drawn subset — a neighbour list built from
what happens to be on screen answers a smaller question without saying so.

Measured on the real system, following a Cl⁻ with a 6 Å radius:

| detail | scene atoms | selected | drawn | omitted |
| --- | --- | --- | --- | --- |
| full | 12,225 | 105 | 105 | 0 |
| backbone | 12,104 | 105 | 82 | 23 |
| trace | 12,075 | 105 | 82 | 23 |

The 23 omitted are polymer sidechain atoms. All 82 waters stay drawn:
heteroatoms are never decimated, and the Cl⁻ centre is still drawn at trace
detail.

## Probing

### cpptraj `distance` images by default

`noimage` is the opt-out, so `distance` is a usable reference. Agreement:

| box | frames | largest disagreement with cpptraj |
| --- | --- | --- |
| rectangular, 34 × 39 × 27 Å | 30 | **4.6 × 10⁻⁵ Å** |
| truncated octahedron, 40 Å | 40 | **4.8 × 10⁻⁵ Å** |

That is float32 trajectory precision. On the same octahedral cases:

| method | disagreements | worst error |
| --- | --- | --- |
| fractional rounding alone | 6 / 40 | **12.42 Å** |
| no imaging at all | 40 / 40 | 69.53 Å |

`tests/test_measurement_cpptraj.py` re-runs this, including an assertion that
rounding alone **fails** — so the 27-neighbour search can only be removed on
evidence from cpptraj rather than on a comment.

### Where equivalence is and is not claimed

| behaviour | status |
| --- | --- |
| minimum-image distance, rectangular and triclinic | **equivalent** to cpptraj `distance`, measured to 5 × 10⁻⁵ Å |
| neighbour search within a radius | **conceptually compatible**; cpptraj has no single command with this contract, and no equivalence is claimed |
| `autoimage_solute` | **not equivalent** to cpptraj `autoimage`: `byvec` and `moveanchor` are not implemented (ADR 0012) |
| half-box tie-breaking | **no equivalence claimed**; the distance agrees, the chosen replica is this project's documented rule |

## The stateless regime, again

The local environment of a frame is reconstructible from that frame alone. No
state carries between frames, so seeking to frame 900 does not require having
drawn 899 — which is what the slider, the deep links and the thumbnails need.

The cost is the one ADR 0012 already recorded: near the half-box locus the
chosen replica can differ between neighbouring frames. That is the
**seekable/stateless** regime behaving as designed, not a defect. The
**continuous/history-dependent** regime, and the periodic checkpoints that would
make it seekable, remain out of scope.

## Closing the periodic-replica gap

The replica path was first verified only against synthetic cells and cpptraj.
On the real trajectory every neighbour came back with
`lattice_shift == (0, 0, 0)`, because the ion being followed sat in the interior
of the box. A path that has only ever run on toy cells has not run.

Waiting for a production trajectory to place an atom near a face is not a test,
so the case is built deliberately: a real tleap topology, a real truncated
octahedron, real coordinates, the target moved to just inside one face and one
neighbour stored in the adjacent replica.

Measured on a 43.35 Å octahedral cell:

| | |
| --- | --- |
| stored separation | **40.75 Å** (nearly the whole cell) |
| imaged distance | **2.600 Å** |
| lattice shift | `(1, 0, 0)` |
| ‖drawn − stored‖ | 43.35 Å — exactly one lattice vector |
| ‖drawn − target‖ | 2.600 Å — the reported distance |
| neighbours in the 6 Å shell | 94, of which **41** come from a replica |

In the browser the planted neighbour is drawn **22.4 px** from the target at a
scale of 7.5 px/Å. Drawn at its stored coordinate it would be ~326 px away.

**One deviation from the obvious specification.** The shell cannot contain
exactly one neighbour. These are real solvated coordinates — water sits about
3 Å apart — so any point inside the octahedron has dozens of neighbours at 6 Å.
Forcing `selected == 1` would mean displacing the interfering atoms, at which
point the coordinates stop being real. The planted pair is verified *among* the
real clutter instead, which is the stronger claim.

## Bugs this surfaced

**A measurement was a cached number.** It froze at the frame where it was
pinned: the panel showed 2.390 Å labelled "frame 0" while the viewer was on
frame 3, where the same pair is 2.423 Å apart. A measurement is now a *pair of
topology indices*, and the values are read from the current frame every time. A
pair that leaves the shell says so rather than showing its last distance.

**Screenshots were not deterministic.** Two identical captures differed in 2,933
pixels, all inside the status bar. `renderStatus()` was only ever called by the
once-per-second frame-rate timer, so whether the status line had appeared
depended on when the capture happened. It is now rendered when the scene loads
and when the frame changes, and the frame-rate readout — a rendering diagnostic
with no scientific content — is omitted under `prefers-reduced-motion`.

**`Time(0)` is falsy.** `Time.__bool__` is `attoseconds != 0`, so `if frame.time:`
silently drops frame 0 — the first frame of every trajectory. The product code
uses `is not None` throughout; a verification script did not, and produced
`time: null` on frame 0. `test_a_zero_time_is_falsy_and_must_never_be_tested_for_truth`
now checks the product code for the pattern.

**A second `const table`.** The legacy deep-link map and the coordinate-space
map were both called `table`; the migration one is now `legacyModes`.

**Two CSS variables were never defined.** `.follow-mode.active` set
`background: var(--accent); color: #fff`, and `--accent` does not exist in the
palette — the variable is `--blue`. The *selected* mode button was therefore
white text on a transparent panel: invisible. `.follow-panel` had the same
problem with `var(--panel)` and so had no card background at all.

Both shipped in the follow slice and survived every check. The DOM said
`class="follow-mode active"`, so the test interface and `--dump-dom` were
satisfied; screenshot hashes were only ever compared with each other, so they
were satisfied too. Only *looking at the rendered image* caught it. There is now
a test asserting that every `var(--x)` in the viewer resolves to a defined
variable.

**The right-hand panels overlapped.** The follow panel was positioned
independently at `top: 76px` and sat behind the selection panel at `top: 78px`,
hiding the target label and both camera buttons entirely. They now share a
`.right-rail` flex column, so neither can cover the other when either grows.

## Consequences

`UnitCell.minimum_image` is implemented in terms of
`minimum_image_with_shift`, so the vector and the replica come from one code
path. The search walks the 27 replicas one at a time keeping a running minimum
rather than materialising a `(27, N, 3)` array — N is the whole topology, and
for PfPK2's 275,126 atoms the wide form would allocate 178 MB per query.

The radius must carry a unit (`"6 Å"`, `"0.6 nm"`). A bare number is refused for
the same reason `Time.parse` refuses one: silently assuming angstrom over
nanometre is a radius ten times wrong with no symptom but more neighbours.
