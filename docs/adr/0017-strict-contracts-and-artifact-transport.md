# 0017 — Strict contracts, artifact transport, and semantic automation

Status: accepted
Date: 2026-07-26

## Context

Three failures in this project came from the same shape of mistake: something
was accepted that should have been refused, and the acceptance was silent.

**A protocol lost every restraint.** `StageSpec` declares `restraints`; a call
site wrote `restraint=`. Pydantic's default configuration ignores fields it does
not recognise, so the model validated, `restraints` took its default of `None`,
and the compiled protocol contained no positional restraints at all. Nothing
raised. The stages were written, the mdin files were correct for a protocol that
nobody meant to run, and the mistake surfaced only because a number in the
interface looked smaller than expected.

**A coordinate buffer could be asked for at any size.** `artifact.bytes`
base64-encoded whatever it was pointed at and returned it on one JSON line.
That is fine for a few megabytes. Twenty-five frames of the PfPK2 tetramer at
backbone detail is 242,835 atoms × 12 bytes × 25 = 72.8 MB, which encodes to
~97 MB, and producing it materialises the payload four times — file bytes,
base64 string, JSON line, WebView string — before a single frame draws. There
was no ceiling, no way for a caller to learn the cost in advance, and no way to
tell a truncated or corrupted transfer from a good one.

**The demonstration clicked at coordinates.** `tools/demo_desktop.sh` drove the
release window with `xdotool mousemove 1230 715`. When the pipeline grew a sixth
step and the rail changed width, those coordinates addressed different controls.
The script did not fail — it clicked somewhere, screenshotted, and reported
success. A demo that cannot fail is a screen recording.

## Decision

### 1. Every contract model forbids unknown fields

`model_config = ConfigDict(extra="forbid")` on all seventeen models that cross a
boundary: the eight in `protocol/spec.py` that describe the science, and the
nine in `session/protocol.py` that describe the wire.

The reasoning is asymmetric on purpose. Being liberal in what you accept is good
advice for a format read from strangers; it is bad advice for a call in your own
process, where the only thing an unknown field can mean is that somebody meant a
known one. `extra="forbid"` converts that from a silently defaulted value into a
`ValidationError` naming the field, at the call site, before anything is
computed.

Version tolerance is explicitly **not** the model's job. `Response(protocol_version=0)`
still parses; the handshake decides whether the peers can talk. A model that
refused the wrong version would make "we disagree about the protocol"
unparseable, and neither side could then report *what* they disagreed about.

### 2. Two artifact transports, chosen by size

| | Small artifact | Large artifact |
|---|---|---|
| Threshold | ≤ `ARTIFACT_INLINE_LIMIT` (64 MiB) | above it |
| Mechanism | base64 on the JSON line | the file path; the reader opens it |
| Reply carries | `bytes`, `encoded_bytes`, `sha256`, `base64` | a refusal |
| Failure mode | checksum mismatch → error, nothing drawn | `ArtifactTooLarge` |

The refusal is a distinct exception type, not a generic error, because the
caller has to tell "too big for this channel, read the file" apart from
"missing", "outside the project" and "corrupt" — and those lead to four
different actions. It carries the original size, the encoded size, the limit and
the path, because "too large" without numbers leaves the caller unable to decide
between slicing fewer frames and switching transport.

`max_bytes` may lower the ceiling and can never raise it. A caller asking for
more gets the default.

**The checksum is not optional and is verified after decoding.** Four
re-encodings separate the file from the buffer the renderer draws, and none of
them fails loudly: a buffer that lost or transposed bytes still decodes, still
has a plausible length, and draws a molecule whose coordinates are quietly
wrong. `desktop/src/lib/backend.ts` hashes the decoded bytes and throws on
mismatch, so a corrupt transfer is an error rather than a picture.

64 MiB is chosen as the largest payload that is uncomfortable but survivable on
one line, and covers what the viewer actually loads. It is not a target to raise
when something does not fit; a buffer above it wants streaming, which is a
different design and not this one.

### 3. Automation names controls, never coordinates

Every interactive control carries `data-testid`. The test harness
(`desktop/src/lib/harness.ts`, gated behind `?titan-test-api=1`) resolves
those names, and the scripted demonstration is a list of `{action, target,
label}` records executed *inside* the application.

A target that does not resolve stops the run and fails the demo. That is the
whole point: the previous script could not distinguish "the control moved" from
"the control worked", and this one cannot proceed without finding it. `xdotool`
survives only for window management — raising, sizing, locating for capture —
which is genuinely about pixels.

The recorder and the application synchronise through a marker file: the app
writes the label of the step it just completed, the shell screenshots under that
name and blanks the file. Screenshots are therefore taken *after* the state they
claim to show, not on a timer that hopes.

### 4. Reconciliation happens on window focus

A run records the hashes of the inputs it consumed. Files get edited outside
this application — that is the normal way to work — and a run that consumed a
structure since replaced still reports `passed` about a file that no longer
exists in that form. The window asks the backend to re-hash on focus, which is
the moment the user comes back to look, and any run whose inputs moved becomes
`stale`.

`stale` remains a distinct state from `warning` (ADR 0015): a warning is a
finding about the science, stale says the finding is about a different input
altogether.

### 5. The renderer has one source

`desktop/public/orbit.html` is a copy of `viewer/index.html` — it is what the
Tauri window loads. The copy was made by hand, which meant it was not made: two
slices of renderer work never reached the desktop, and the application answered
with the old contract while nothing reported a mismatch. The neighbour list
existed in the viewer and the desktop panel simply stayed empty.

The copy is now a build step (`npm run sync-viewer`, wired into `build`) and a
test compares their digests. Editing the copy instead of the source now fails.

## Consequences

- A misspelled field is now a loud failure at the call site. Existing callers
  that were relying on tolerated extras will break — which is the intent, since
  every such reliance is a value being discarded.
- The desktop cannot load a trajectory larger than 64 MiB of buffer. This is
  visible: the demonstration project stages 12 frames (~35 MB) rather than 25
  (~73 MB), and the limit is a real constraint recorded here rather than a
  number quietly raised until the demo passed.
- The demonstration can fail, and does, when a control is renamed without the
  script being updated. Renaming a `data-testid` is now a contract change.
- The harness is a gated, frozen, versioned interface (ADR 0015), not a
  debugging hatch: a test asserts the default build does not expose it.

## Verified

- 22,052 atoms and 0 hydrogens for `solute_heavy_atoms` against
  the PfPK2 tetramer project's `system.parm7`, cross-checked by evaluating the emitted mask
  with `parmed.amber.ToolMask` on the prmtop directly — the interface's counter
  and an independent ToolMask evaluation agree.
- 21,904 / 10,656 / 11,248 (topology / drawn / omitted) for the tetralocal
  system staged into the demonstration project, showing the distinction between
  atoms a restraint holds and atoms a scene draws.
- 1.0900 Å between topology atoms 10 and 8 (HG22 → CG2 of ILE 1), measured in
  the release window through the neighbour list, in `raw` space — a C–H bond
  length, and the nearest entry in a shell whose next three are 1.71, 1.77 and
  2.30 Å.
- 21 semantic actions at both 1280×720 and 1440×900 against the release binary,
  with a validated MP4 at each (h264, yuv420p, every frame decoded).
- `tests/test_strict_contracts.py`, `tests/test_artifact_transport.py`,
  `tests/test_desktop_assets.py`. Full suite: 583 passed.

## What looking at it caught

Four defects in this slice were invisible to the tests and visible in a
screenshot:

- `.stage` named both the main layout row and a protocol stage chip, so each
  chip inherited `display: flex; flex: 1` and rendered its name and type fused:
  `Minimizationminimization`.
- `.neighbour`, `.nlabel`, `.ndist`, `.control-row`, `.radius` and `.clock` had
  no rules at all. The neighbour list read `CG2 ILE /11.09 Å` — a residue label
  and a distance run together into a number that means nothing.
- `describe_stage()` prose was rendered in a `<p>`, collapsing its deliberate
  line breaks, so `Residues: 2,664` ran into `Force constant: 10 kcal mol^-1`.
- `xdotool getwindowgeometry` reports the *frame* origin under a reparenting
  window manager. Screenshots were clipped on the left and included a strip of
  whatever sat behind the window on the right. `xwininfo` reports the client
  area, which is what a screenshot of the application means.

And one that was visible only in the *state*: the environment counts were
merged with `??`, so hiding the shell left the panel reporting "56 selected · 22
drawn" for a shell no longer on screen.
