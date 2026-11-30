# ADR 0015 — The desktop shell, and the trajectory cache contract

Status: accepted
Date: 2026-07-26

## Context

Everything up to here runs from a CLI and a static viewer. The product is a
desktop application, and the first question a shell has to answer is not "which
framework" but **who is allowed to decide that a step succeeded**.

## Decision

### Three processes, one contract

```
React (webview)  ── invoke ──▶  Rust (Tauri)  ── stdio JSON ──▶  Python backend
                 ◀── events ──                ◀── events ─────
```

`session/protocol.py` and `desktop/src/lib/protocol.ts` describe the same
shapes, and `PROTOCOL_VERSION` is checked at the handshake **and on every
reply**. A shell and a backend that disagree fail loudly rather than misreading
a field.

One line of JSON per message, not HTTP: a desktop application that opens a port
is a desktop application with a port open, and the shell already owns the child
process.

### The frontend cannot conclude anything

`RunRecord.settle()` reads the diagnostics the service produced and returns the
state. Nothing outside the backend may set `passed`. The interface renders what
it is told.

This is not defensive style. tleap exits 0 having silently dropped three
potassiums (ADR 0005). A shell that inferred success from "the process exited"
would put a green tick over exactly that.

The Rust side exposes three commands — `backend_start`, `backend_call`,
`backend_stop` — and none of them runs a tool. The frontend cannot spawn
`tleap`, `sander`, `cpptraj`, `reduce` or `propka` because it cannot spawn
anything at all.

`backend_call` is one door rather than one command per method: the method list
belongs to the protocol, and mirroring it in Rust would be a second contract to
keep in step with the first.

### Seven states, and `stale` is not a warning

```
pending  running  passed  warning  blocked  stale  cancelled
```

`stale` gets its own colour (violet), its own glyph (`⟳`), and the words "Out of
date" — never a shade of `warning`. A warning is a finding about the science;
stale says the finding is about a different input altogether. A user who reads
one as the other will trust a topology built from a file they replaced.

Verified in the browser: seven states, seven distinct computed colours, all with
a real bounding box.

### Invalidation is not a refresh button

Every run records the hashes of its inputs and its configuration **when it
starts** — a run that hashed them on completion would always agree with itself,
and invalidation would never fire.

`Project.reconcile()` walks the step order forwards and marks a run stale when
its own inputs changed, when a step it depends on is stale, or when a dependency
was re-run since. Staleness propagates: a Build on a stale Prepare is no more
current than the Prepare.

Demonstrated end to end: editing the structure file turns Inspect from `passed`
to `stale` with the reason "the structure changed since this ran".

### Steps the backend cannot drive are absent, not decorative

`inspect` is driven from the shell in this slice. The other four report
`available: false` with "Not driven from the desktop shell yet; available in the
CLI." No step shows invented data, and no control does nothing.

### One viewer

Orbit is the same `viewer/index.html` the CLI opens, embedded in an iframe and
handed its scene by `postMessage`. Not a second renderer that would drift from
it, and not a viewer that fetches paths itself — the shell owns the filesystem.

## The binary trajectory cache — contract, not implementation

Designed here and deliberately **not built** in this slice.

```
titan.traj.v1
├── header
│   ├── magic                "AMBSTRAJ"
│   ├── format_version       1
│   ├── source_trajectory    path, size, sha256 of the first 4 MiB
│   ├── source_topology      path, size, sha256
│   ├── atom_count           in scene order
│   ├── frame_count
│   ├── scene_to_topology    the permutation, once
│   ├── coordinate_space     raw | imaged | continuous
│   ├── periodicity_policy
│   ├── temporal_regime      seekable | continuous
│   ├── algorithm_version    matches ALGORITHM_VERSION
│   ├── entity_partition_hash
│   ├── produced_at, produced_by
│   └── header_checksum
├── frame_index              (offset, byte length, checksum) per frame
├── box_table                cell per frame — never assumed constant
├── coordinate_chunks        compressed groups of frames
└── continuity_checkpoints   ContinuousCheckpoint records at the stated cadence
```

Five rules the format exists to enforce.

**It is recreatable, and says so.** The cache is a playback artifact. Deleting
it costs time and nothing else. Nothing scientific may exist only here.

**It never claims more precision than it has.** Coordinates arrive as float32
from the trajectory; a cache that stored float64 would suggest a precision the
source never had. If compression is lossy, the header records it and the
interface says so — a cached trajectory must not silently become the citable
one.

**Every identity is checked before a byte is read.** Source hashes, topology
hash, entity partition hash and algorithm version. Any mismatch discards the
cache; there is no partial reuse, for the reason ADR 0014 gives about
checkpoints.

**Access is lazy.** The frame index makes frame *n* an offset computation, which
is what `.mdcrd` cannot offer (ADR 0012) and what the slider needs.

**The box is per frame.** Storing one cell would be correct only for NVT, and
ADR 0014 already records what a breathing cell does to a continuous
reconstruction.

Invalidation: any of `source_trajectory`, `source_topology`,
`entity_partition_hash`, `algorithm_version`, `format_version`,
`coordinate_space` or `periodicity_policy` differing from the current
reconstruction.

## Measurements — superseded

The table below is the **reference implementation**, kept because it is what the
vectorised path is checked against. It is no longer the production path; see
ADR 0016 for the measured replacement.

`tools/benchmark_continuous.py`, on the real 275,126-atom system — real
topology, real truncated octahedron, 77,370 imaging entities:

| stage | one frame |
| --- | --- |
| load topology (ParmEd) | 5.25 s, once |
| build lineage | 7.27 s, once |
| bond map (275,082 bonds) | 0.12 s, once |
| entity partition | 0.64 s, once |
| **make-whole** | **63.51 s** (0.821 ms per entity) |
| anchors | 0.27 s |
| **continuous placement** | **43.89 s** |
| peak memory | 3.3 GB |

**107 s per frame.** A 25-frame continuous export is about 45 minutes. That is
not usable interactively, and it is the reason this measurement exists.

The cost is a Python loop over 77,370 entities twice per frame, not the
arithmetic. Nothing has been optimised: the instruction was to measure first,
and an optimisation chosen before this table would have targeted the wrong
thing. The seekable export of the same system is a single vectorised gather and
is not in the same order of magnitude.

A continuous representation of a production system is an artifact that must be
**built once and stored**, which is what the cache is for.

**The `n²/2c` claim in the first version of this ADR was wrong.** It described
what the implementation did, not what the problem requires: checkpoints were
being rebuilt from frame 0 for every cadence point. During a sequential build the
state at frame 100 is already in hand when frame 100 is processed, so emitting a
checkpoint is a copy of a few floats per entity. Corrected in ADR 0016 and
measured at 0.29 s for three checkpoints of 77,370 entities.

## Visual validation

`class="active"` is not proof, and neither is a screenshot hash. The preview
page renders all seven states and is checked by reading **computed styles**,
comparing bounding boxes for overlap, and resolving every `var(--x)` in the
stylesheet against the document.

Ancestry, not geometry, decides overlap: a panel inside a scrolling rail
legitimately extends past its parent's box, and the first version of the check
reported that as a collision.

Looking at the rendered image then caught something all three automated checks
passed: `.step.selected` is two classes and outranked `.step-blocked`, so
selecting a blocked step repainted it blue and erased its state. Selection is
now a ring that leaves the background alone.

## Out of scope

Trail, video export, temporal analysis, contacts, automatic coordination, an
editable Protocol Builder, solvation the backend does not yet drive, the Tauri
updater, an installer, remote streaming, collaboration and plugins.
