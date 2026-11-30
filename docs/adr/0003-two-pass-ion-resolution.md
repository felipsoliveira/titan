# ADR 0003 — Salt concentration is resolved by a probe pass, not estimated

Status: accepted
Date: 2026-07-24

## Context

tLEAP takes ion *counts*, not concentrations. Converting `0.15 mol/L` into a
number of NaCl pairs requires knowing how many waters the box ends up holding,
which is only known after solvation has run.

The manual workaround is well known — it is written into the comments of the
reference `tleap.in` for the PfPK2 tetramer that motivated this project:

```
# Step 2: add 0.15 M NaCl on top.
#   Number of ion pairs ≈ 0.15 × V_box(L) × N_A
#   Check the box volume from the saveAmberParm output / cpptraj,
#   then calculate and update the counts below.
#   Rough estimate for this system: ~180–220 ion pairs.
addIonsRand mol Na+ 200 Cl- 200
```

Run tleap, read the log, do arithmetic, edit the script, run it again. The
placeholder `200` is a guess with a ±20 spread, and nothing checks it afterwards.

The alternative — estimating waters from box volume before solvating — trades a
correct number for an approximate one to save one solvation.

## Decision

A build with `salt_concentration_molar > 0` runs **two passes**.

1. **Probe** (`compile_probe_program`) sources the force fields, loads the
   structure, solvates, neutralises, and quits. It writes no topology. The
   parser reads `Added N residues` from `leap.log`.
2. **Final** (`compile_program`) is compiled with
   `resolved_salt_pairs = round(C × N_water / 55.5)`.

The probe runs in `builds/<id>/probe/` and its artifacts are kept, so the
measurement is auditable. The generated script states the number, its source and
the formula in a comment.

Verified on the test system: solute charge +4, probe measured 3767 waters,
0.15 mol/L → 10 pairs. Final build placed 10 Na⁺ and 14 Cl⁻ (10 salt + 4
neutralising) and 3743 waters — exactly 3767 − 24 ions. Final charge 2 × 10⁻⁵.

## Consequences

Solvation runs twice, which for a large system is real time. Mitigations
available if it becomes a problem: cache the probe result keyed on the structure
and box parameters (they fully determine the water count), or expose
`BuildOptions.run_probe_pass = False` for users who want to supply counts
directly. The option already exists.

If the probe fails or reports nothing, the build continues **neutral, without
background salt**, and says so with `BUILD.PROBE_INCONCLUSIVE`. It does not
guess.
