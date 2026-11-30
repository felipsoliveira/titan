# ADR 0001 — MD toolkit tools run in a constructed environment, never an inherited one

Status: accepted
Date: 2026-07-24

## Context

The development workstation was surveyed before any code was written. It has
**five** MD toolkit installations:

| Root | Version | Source of truth |
| --- | --- | --- |
| `~/Documents/ambertools/toolkit-25` | 25 | built from source, 2025-10-16 |
| `~/miniforge3/envs/bat2` | 24.8 | conda-meta |
| `~/miniforge3/envs/openfe` | 24.8 | conda-meta |
| `~/miniforge3` | 23.6 | conda-meta |
| `~/miniforge3/envs/md-env` | 23.6 | conda-meta |

The shell environment mixes them:

```
AMBERHOME       = ~/miniforge3                       # MD toolkit 23.6
PATH            = ~/miniforge3/bin : … : ~/…/toolkit-25/bin
PYTHONPATH      = ~/…/toolkit-25/lib/python3.12/site-packages
LD_LIBRARY_PATH = ~/miniforge3/lib.AVX2_256 : ~/…/toolkit-25/lib
PERL5LIB        = both
```

So `tleap` resolves to 23.6, `import parmed` loads 25's copy, and the dynamic
linker searches both prefixes. Two concrete failures were observed:

* `import parmed` **segfaults** in the base environment, because it pulls in
  `openmm` 8.3.1 whose CUDA plugin crashes against this driver.
* After creating a clean conda environment with a working ParmEd, `import parmed`
  *still* failed — the inherited `PYTHONPATH` shadowed the new environment's copy
  with toolkit-25's, which then died on `numpy.compat` (removed in NumPy 2).

The second one is the dangerous class. It did not crash the pipeline; it made
topology verification quietly skip itself and report success.

## Decision

Every subprocess environment is **constructed**, never inherited.

`environment/process_env.py` copies a short allowlist (`HOME`, `USER`, locale,
`TMPDIR`), sets `AMBERHOME`, `PATH` and `LD_LIBRARY_PATH` from the installation
the user selected, and drops everything in `POISONED_VARS`.

Two supporting rules follow:

* `describe_inherited_pollution()` reports what *would* have leaked, so the app
  can explain why a manual terminal run may disagree with it.
* The test harness applies the same discipline to itself: `conftest.py` strips
  foreign `site-packages` entries from `sys.path`, because the test process is
  also a Python interpreter with the same inherited `PYTHONPATH`.

## Consequences

A build is reproducible for a given installation id regardless of the user's
shell configuration, and the choice of installation becomes an explicit,
recorded, per-project decision rather than an accident of `.bashrc` ordering.

The cost is that tools which genuinely need something from the user's
environment must have it passed in deliberately via `extra_env`. That is the
intended trade: explicit and inconvenient beats implicit and wrong.
