# 0019 — The run lifecycle: one record, one contract, one settle

## Context

`do_run_prepare` reported `passed` having written no file at all.

Nothing in the system disagreed, because nothing in the system had an opinion
about what Prepare owed. A run reached `passed` when its diagnostics contained
nothing blocking, and Prepare had produced no diagnostics. "Nothing complained"
and "the structure is prepared" were the same green tick.

Four separate defects made that possible, and each of them was invisible on its
own.

**Two ways to change a run.** `finish_run(run_id, diagnostics=…, artifacts=…)`
took lists, and services also mutated `record.diagnostics` directly. Which style
won was decided by an `or []` in the middle of `finish_run`: `diagnostics or []`
treated "not passed" and "passed empty" identically, so `finish_run(run_id)`
erased everything a handler had appended. `do_run_prepare` used the losing
style. There were nineteen call sites and no error when the wrong one was used.

**`settle()` returned a state instead of writing one.** Two call sites did
`record.state = record.settle()`, one called it and discarded the answer, and
what reached disk depended on which. It also had no way to know about
artifacts — its whole input was the diagnostics list.

**Nothing knew what a step owed.** There was no declaration anywhere that
Inspect produces a report and a scene, or that Prepare produces a structure and
a mapping. A missing artifact was therefore not a detectable condition.

**`_latest_artifact(kind)` selected by properties that are not identity.** It
walked `reversed(project.runs)` and returned the first record whose `kind`
string matched and whose path existed: no state check, no hash check, no stage
check, and every ambiguity resolved by list order.

### What the instrumentation actually found

The audit that opened this work expected `_latest_artifact` to be returning a
file with no `plan` key. It was not. Instrumented against real runs
(`tools/probe_artifact_selection.py`), it returned the *correct*
`inspection.json`, which did carry a plan with a source. The `input_value={}` in
the ValidationError was `PreparationPlan()` — constructed with **no arguments**,
at `sidecar.py:427` — and `PreparationPlan.source` is required. Prepare died
building the filtered plan before it ever read the stored one.
`report.get("plan", {})` validated fine; the fallback never fired.

That mattered: fixing the fallback would have changed nothing, and the run would
have gone on reporting `passed` with zero artifacts. The selector was replaced
anyway, for the four reasons above — but on the evidence, not the guess.

## Decision

**One canonical record.** `Project` owns every run and is the only thing that
changes one: `append_diagnostic`, `extend_diagnostics`, `add_artifact`,
`extend_artifacts`, `add_tool`, `set_progress`, `mark_cancelled`,
`mark_execution_failed`. All of them append; none replaces a list. Naming a run
that does not exist raises `UnknownRun` rather than returning `None`, because a
silent no-op means a diagnostic never reached the record and the run finishes
looking clean.

**`finish_run(run_id)` takes one argument.** Passing `diagnostics=` or
`artifacts=` is now a `TypeError`. The migration had to be loud: a
silently-ignored keyword is worse than the bug it hides, because the call still
looks like it works.

**`settle()` writes its own state and returns `self`.** Seven rungs, in order,
each answering a different question:

1. `stale` — this record is not about the current project; that supersedes
   any verdict about the run.
2. `cancelled` — a human stopped it. Progress is *not* driven to 1.0; a full
   bar over "Cancelled" claims work that was never done.
3. `failed` — it raised, or reported an operational blocker.
4. `blocked` — it ran, read its inputs, and found a condition that stops the
   pipeline. The finding is the answer, so its artifacts are not demanded.
5. `failed` — the stage's artifact contract is not satisfied.
6. `warning` — non-blocking findings over verified artifacts.
7. `passed` — and only here.

**`failed` is a new state, and it is not a shade of `blocked`.** Blocked is a
scientific verdict; failed means no verdict was reached. A user who reads
`failed` as `blocked` goes looking for a chemistry problem that is not there;
one who reads `blocked` as `failed` retries a run that will always reach the
same correct conclusion. They differ in colour (rust against red), in glyph
(`◍` against `■`), in word, and — because hue is not load-bearing for everyone
— `failed` carries a left rule no other state has.

The distinction is decided in exactly one place, `DiagnosticRecord.operational`,
from a namespace registry (`SESSION.`, `ARTIFACT.`, `LIFECYCLE.`, plus named
codes). No call site gets to make it by feel.

**`StageArtifactContract` declares what a step owes**, and validating it *reads
every artifact back off disk*: it exists, it is a regular file, it is inside the
project, it is not empty, its bytes still hash to what the record claims, its
schema parses with the model that wrote it, and a second read returns the same
bytes. `allow_empty_artifacts` defaults to `False` and is `False` everywhere, so
turning it off has to appear in a diff.

**`project.require_artifact(kind=…, producer_stage=…)`** replaces
`_latest_artifact`. The producing step's **latest run** is the only candidate —
the project's own answer to "which inspection is current", shared with
`reconcile` and `can_run` so the three cannot drift. It never falls back to an
older run, and ambiguity raises rather than resolving: every available tie-break
is a rule about list order or file name, not about the science.

**Prepare commits atomically.** Everything is written to
`runs/.staging/<run_id>/` and moved into place with one `rename`, after every
file has been written, hashed and read back. A failure part-way leaves the
project exactly as it was.

## Consequences

`passed` now means the backend read the output back. That is a stronger claim
than the one the word made before, and the two are not comparable — so a run
carries `lifecycle_version`, `artifact_contract_validated` and
`settled_by_version`, and `Project.open` re-offers old runs their contract.
Those whose artifacts survive are revalidated and earn the flag; those whose do
not keep their recorded state and gain `SESSION.LEGACY_RUN_UNVERIFIED`. They are
**not** retroactively failed — they may well have been correct, and claiming
they failed would be inventing a result the same way claiming they passed did.
`can_run` re-checks, so an unverified legacy run cannot quietly feed the next
step.

A step with no contract is `applicable=False`, which is deliberately distinct
from `satisfied=True`. "Nothing was required" and "everything required was
verified" are different claims and only the second may be shown as a checked
result.

Tests can no longer reach `passed` by finishing a run that produced nothing.
`tests/lifecycle_fixtures.py` produces one real inspection and one real
preparation per session and stages the bytes into each project, so the
invalidation tests exercise the contract instead of bypassing it, and still run
in about a second.

The scene and the plan now share one id space (`op-NNNN`). They had two —
`prop-NNNN` in the scene, `op-NNNN` in the plan — for the same operations, in
the two places that must agree for a human decision to reach the right one. The
interface reads ids from the scene and sends them to Prepare; the mismatch meant
every decision would have named nothing.

Prepare declares one optional artifact, `prepared_scene`, carrying both
structures and the mapping between them. Without it the viewport's
Original / Prepared toggle cannot exist without the interface building a
structure view of its own, which would be a second answer to what an atom's
element is.

### Cost

Every run now hashes its artifacts twice with a full SHA-256 read, once at
recording and twice during validation. For Inspect's ~17 kB and Prepare's
~100 kB that is unmeasurable. It will need revisiting when a step produces a
trajectory: `session.project.hash_file` reads a 1 MiB prefix for exactly that
reason, and the two hashes answer different questions — invalidation asks "did
this move", a contract asks "are these the bytes I am handing over".
