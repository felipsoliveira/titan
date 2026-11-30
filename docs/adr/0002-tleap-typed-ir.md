# ADR 0002 — `tleap.in` is compiled from a typed IR, not built by string concatenation

Status: accepted
Date: 2026-07-24

## Context

The naive implementation of a tLEAP GUI appends strings to a buffer. It works
until the first ordering bug: a `solvateOct` emitted before the unit exists, a
`set default PBRadii` emitted after `saveAmberParm` (where it silently does
nothing), a ligand `loadMol2` after the structure that references it.

These bugs are invisible in the generated text and produce either a hard tleap
error or — worse — a topology that builds successfully and is subtly wrong.

## Decision

A `SystemRecipe` compiles to a `TleapProgram`: a list of typed commands, each
carrying a `phase` and an `origin` string.

* **Phases** give ordering structurally. `Phase.FORCE_FIELD < Phase.UNITS <
  Phase.SOLVATION < Phase.IONS < Phase.FINALIZE < Phase.SAVE`. The renderer
  emits in phase order, so `set default PBRadii` cannot land after
  `saveAmberParm` no matter what order the compiler appended in.
* **`validate_program()`** runs structural checks with no subprocess: units used
  before creation, no force field sourced, paths containing spaces (which tleap
  cannot parse), no output saved.
* **`origin`** is rendered as a comment above each command, so every line in the
  generated script explains itself:

  ```
  #   Background salt at 0.15 mol/L: 10 pairs, from 3767 waters
  #   measured in the probe pass (n = C x N_water / 55.5).
  addIons mol Na+ 10 Cl- 10
  ```

Rendering is deterministic, which makes the script golden-testable and makes
diffs between two builds meaningful.

## Consequences

Adding a tLEAP feature means adding a command class, not editing a template.
Supporting a future MD toolkit whose syntax shifts means changing one
`to_tleap()` method.

The escape hatch is `RawCommand`, rendered verbatim and never reinterpreted, for
expert users who need something the IR does not model yet. It is deliberately
exempt from validation.
