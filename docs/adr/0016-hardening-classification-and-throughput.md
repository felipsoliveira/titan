# ADR 0016 — Where a component's category comes from, and what a frame costs

Status: accepted
Date: 2026-07-26

## Context

Three defects, one theme: a value was recomputed where it should have been
carried, or a loop was written where an array operation belonged.

## 1. The category travels; it is not rediscovered

The four ADP and four PEP of the PfPK2 system came out of the imaging partition
as `unknown_nonpolymer`. The cause was not a missing rule. `tleap`'s `savePdb`
writes **every** atom as an `ATOM` record — measured, 148 ATOM and zero HETATM
for ADP and PEP — and `classify_residue` treated `hetero` as evidence.
Reclassifying from the prepared file discarded what the project already knew.

The obvious patch was rejected:

> a non-standard residue with more than one atom is a ligand

That turns a covalently bound cofactor into a free ligand, a glycan into a
ligand, a modified residue in the middle of a chain into a ligand, and a lipid
into a ligand. Each is a different thing to a force field, to a restraint mask,
and to the unit periodicity may move.

**Decision.** `ComponentRole` is decided where it is knowable and carried:

```
original structure → PreparationMapping → EntityLineage → imaging entity
```

```
polymer  modified_polymer  ligand  cofactor  covalent_cofactor
solvent  ion  unknown_nonpolymer
```

`ResidueMappingEntry.component_role` and `EntityLineage.component_role` carry it,
with `classification_source` alongside. `ATOM`/`HETATM` is not consulted
anywhere in `structure/components.py`: it is a column several producers fill
differently, not chemical authority.

**The fallback, for a topology imported with no history.** Evidence is the
canonical polymer, water and ion sets, plus the bond graph:

| evidence | role |
| --- | --- |
| every residue in the canonical polymer set | `polymer` |
| standard residues plus unknown ones, bonded together | `modified_polymer` |
| canonical waters | `solvent` |
| single atom in the canonical ion set | `ion` |
| covalently bonded to a polymer chain | `covalent_cofactor` |
| free, multi-atom, in no canonical set | `ligand`, *inferred* |
| single unbonded atom, not a known ion | `unknown_nonpolymer` |

Every fallback result is marked `inferred=True` and carries a confidence, and
the partition emits `ENTITIES.CLASSIFICATION_INFERRED`. A deduced category is
usable; it is not presented as known.

**Result on the real system:** 4 polymer chains, 8 `ligand_or_cofactor` (the
four ADP and four PEP), 76,934 solvent, 424 ion, **0 unknown**. The eight are
reported as `topology_connectivity`, `inferred` — honest, because that run went
through `savePdb` and no original structure was available to carry the role.

A bug found while doing this: the first version asked "is this bonded to a
polymer?" by scanning every bond for every entity — 77,370 × 275,082, which does
not finish. `atoms_bonded_to_polymer` now computes it in one pass.

## 2. The loop, not the arithmetic

| | reference | compiled |
| --- | --- | --- |
| per frame, 275,126 atoms | **107.40 s** | **0.167 s** |
| make-whole | 63.51 s | 0.007 s (detection only) |
| placement | 43.89 s | 0.078 s |
| throughput | 0.009 frames/s | **6.0 frames/s** |
| streaming memory over baseline | — | **+34 MB** |

**645×.** Nothing about the mathematics changed. The partition is compiled once
into flat CSR-style arrays and each frame becomes a handful of whole-array
operations: `np.add.reduceat` for every anchor, one batched minimum image, one
`np.repeat` to apply the shifts. No per-frame Python list, no `ImagingEntity`
construction, no identity lookup.

Vectorised NumPy was sufficient. Numba, Cython and `pyo3` were not needed and
were not added — probing their cold start, packaging and desktop distribution
would have been work spent on a problem that turned out not to exist.

**make-whole has a measured fast path.** sander writes molecules whole (longest
bond 1.897 Å over 20 real frames), so one vectorised pass over the bond list
finds bonds longer than 5 Å and only those entities are reconstructed. On real
output that set is empty and the pass costs one array subtraction. It does not
skip foreign input: a split molecule has a bond spanning most of a box, which is
exactly what the pass detects.

**The reference stays.** `continuity.reconstruct` is slow, simple and is the
definition. `tests/test_compiled.py` runs both over orthorhombic, triclinic and
octahedral cells, ions, waters, ligands, polymers, a torn ring, a breathing cell
and an ambiguous step, and requires agreement to 1e-9 Å.

## 3. Checkpoints cost one copy, not a rebuild

ADR 0015 claimed the cadence costs `n²/2c` reconstructions. That described the
implementation, not the problem: checkpoints were being rebuilt from frame 0 for
every cadence point.

During a sequential build the state at frame 100 is already in hand when frame
100 is processed. Emitting a checkpoint is a copy of three floats per entity.

Measured, 30 frames of 275,126 atoms, cadence 10:

| | |
| --- | --- |
| serialising 3 checkpoints of 77,370 entities | **0.29 s** |
| share of the whole pass | **8.9%** |
| buffer with and without checkpoints | byte-identical |

Three operations that were being conflated:

```
cache build       one sequential pass, emitting checkpoints as it goes
random seek       load the nearest checkpoint, replay the remainder
isolated build    replay from the start, only when no state was persisted
```

## Streaming and cancellation

`export_continuous` streams: read a frame, transform, write, release. Nothing
accumulates — 5,000 frames of 275,126 atoms would be 16 GB. Measured overhead
over the baseline (topology, lineage, partition): **+34 MB**.

A cancelled export closes the file, emits `TRAJECTORY.EXPORT_CANCELLED`, and
returns a payload with `complete: false`. A partial cache is never openable as a
valid artifact.

## 4. The desktop application, actually run

`cargo check`, `tsc`, `vite build` and a headless Chrome prove none of: the
WebView starting, `invoke` resolving, the sidecar handshake, events reaching
React, or the process shutting down.

`tools/smoke_desktop.sh` launches the real binary on a real X server and drives
`hello → project.create → project.set_structure → run.inspect → smoke_finish`.
All nine checks pass and the process exits 0, having produced two hashed
artifacts from a real inspection.

**Two things about this machine had to be discovered, and both will recur.**

The development shell runs inside the **VS Code snap**. `GTK_PATH`,
`GTK_EXE_PREFIX` and `GIO_MODULE_DIR` point into `/snap/code/253`, so GTK loads
snap modules against the system glibc and the binary dies with
`undefined symbol: __libc_pthread_init, version GLIBC_PRIVATE`. The environment
is built from an allowlist — the same conclusion ADR 0001 reached for MD toolkit
tools, arrived at again from the other end.

A **debug** build points the WebView at `devUrl`, not at the bundled assets.
Without a Vite server on that port the window opens, runs no JavaScript, and
hangs with no error anywhere — the hardest failure mode to diagnose, because
everything reports success. The script starts one.

The smoke test needs a display and says so. There is no headless substitute, and
a test that claimed the desktop application worked without opening it would be
exactly the claim this project refuses to make about tleap exiting 0.

## Out of scope

Trail, video export, temporal analysis, contacts, automatic coordination, an
editable Protocol Builder, solvation, new ligand parameterisation, an installer,
an updater, remote streaming, collaboration, plugins, lossy compression and a
public trajectory format.
