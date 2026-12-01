# TITAN

![Titan, Saturn's largest moon, circling Saturn behind its rings and in front of them (pixel art)](docs/assets/titan-orbit.gif)

A visual scientific compiler for the MD toolkit preparation pipeline: structured
decisions in, reproducible MD toolkit artifacts out.

```
decisions  →  validated scientific model  →  reproducible MD toolkit commands  →  artifacts with provenance
```

The GUI is the product, but the backend is the part that has to be right. It is
built and tested first, headless, so that every rule it enforces can be proven
against real MD toolkit output rather than asserted in a mockup.

## Install (Linux)

```bash
git clone git@github.com:felipsoliveira/titan.git
cd titan
./install.sh --check     # says what is missing on this machine; changes nothing
./install.sh             # Python environment + the app + an entry in the applications menu
```

What it needs from you first (the script tells you which are missing, and the command for each):

| | |
| --- | --- |
| conda | [Miniforge](https://github.com/conda-forge/miniforge) is the easy way |
| Node.js 18+ and npm | |
| Rust 1.77+ (`cargo`) | `rustup`, from <https://rustup.rs> |
| Window libraries | `sudo apt install build-essential pkg-config libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev libsoup-3.0-dev libssl-dev libxdo-dev` |

The first build compiles the Rust shell and takes several minutes; later ones are quick. `./install.sh` makes a conda
environment called `titan` from `environment.yml`, builds the app, and installs a launcher. To update: `git pull && ./install.sh`.
To remove the menu entry: `tools/install_launcher.sh --uninstall`.

The MD toolkit (tleap, antechamber, cpptraj) is not installed by this: TITAN finds one on the machine and says what it
can and cannot do without it. The viewer, the inspector, the trajectory analysis and the copilot do not need it.

Where the app looks for its Python and its backend, in order: `TITAN_PYTHON` / `TITAN_BACKEND_SRC`, then the checkout it was built
from and a conda environment named `titan`. Your data is kept in `~/.titan`.

Only Linux is built and tested. macOS and Windows are not supported yet.

## Status

Working end to end today: **PDB → verified `prmtop` / `inpcrd`.**

| Module | State |
| --- | --- |
| Environment discovery and isolation | working |
| Domain model and project manifest | working |
| tLEAP typed IR, renderer and compiler | working |
| `leap.log` parser and diagnostics | working |
| Build service with two-pass ion resolution | working |
| Independent topology verification (ParmEd) | working |
| Composition reconciliation (input vs topology) | working |
| Ligand Engine: validation of existing parameters | working |
| Ligand Engine: automatic GAFF2 (antechamber/parmchk2) | working |
| Ion and cofactor resolver | working |
| Route planning for non-polymer residues | working |
| Inspector: identity hazards, renumbering, mapping | working |
| Inspector: altloc, disulfides, termini, chain breaks | working |
| Inspector: protonation from reduce + propka | working |
| Tool cache for reduce/propka (content-addressed) | working |
| Scene contract for the interface | working |
| Orbit viewer: selection, findings, prepared state | working |
| Protocol Builder: exact time, steps and frequencies | working |
| Protocol Builder: masks resolved against the real topology | working |
| Protocol Builder: mdin compiler, replicas, run manifest | working |
| Restraint projection: exact atoms, shown in the viewer | working |
| Orbit: stage strip, contextual panel, restraint overlay | working |
| Canonical identity lineage (five numberings, one definition) | working |
| Trajectory reader: lazy frames, physical time, compatibility | working |
| Trajectory playback: binary frames, transport, persistent selection | working |
| Coordinate spaces: raw / imaged / aligned, fixed pipeline order | working |
| Superposition: Kabsch, convention checked against cpptraj | working |
| Periodicity: minimum image for triclinic and truncated-octahedron cells | working |
| Camera mode and coordinate representation as separate axes | working |
| Follow: highlight / follow target, three representations | working |
| Local environment: neighbours within a radius, periodic replicas | working |
| Atom-to-atom distance, imaged then rotated | working |
| Imaging entities from connectivity, classified by the Inspector | working |
| Continuous (history-dependent) representation, whole molecules | working |
| Checkpoints for seeking inside the continuous regime | working |
| Trajectory preflight (format, seekability, `.mdcrd` limits) | working |
| CLI (`env`, `inspect`, `prepare`, `scene`, `view`, `build`, `ligand`, `protocol`) | working |
| Loop modelling / missing heavy atoms | not started |
| Bonded metal sites (MCPB.py) | not started |
| Trails and accumulated path | not started |
| Contacts over time, angles, dihedrals | not started |
| Video export | not started |
| NetCDF conversion of ASCII `.mdcrd` | not started (reported, never automatic) |
| Accepting proposals from the interface | not started |
| Desktop shell: Tauri + React, versioned stdio protocol | working |
| Pipeline run states and dependency invalidation | working |
| Run lifecycle: artifact contracts, `failed`, atomic commit | working |
| Desktop `run.inspect`, `run.prepare`, `run.parameterize`, end to end | working |
| General component model: 15 categories from chemistry, not names | working |
| Parameterisation routing: 9 routes, metals and covalent components blocked | working |
| Chemical identity: graph hash + verified atom correspondence | working |
| Covalent component parameterisation (fragment-and-cap) | not started |
| Bonded metal models (MCPB.py) | not started (detected and blocked) |
| Binary trajectory cache | streaming export, contract in ADR 0015 |
| Component roles carried by lineage, connectivity fallback | working |
| Vectorised continuous export (645x) | working |

## Quick start

```bash
conda env create -f environment.yml && conda activate titan   # or ./install.sh
export PYTHONPATH=backend/src

# What MD toolkit installations exist, and what can they actually do?
python -m titan.cli env -v

# Build a solvated, neutralised system with 0.15 M NaCl
python -m titan.cli build protein.pdb --project ./myproject \
    --protein-ff ff19SB --water opc --box truncated_octahedron \
    --clearance 10 --salt 0.15

# See the tleap.in it would run, without running it
python -m titan.cli build protein.pdb --dry-run

# What is wrong or ambiguous about this structure?
python -m titan.cli inspect raw.pdb --plan plan.json

# Inspect and open it in the viewer
python -m titan.cli view raw.pdb --histidine-policy accept

# Apply a reviewed plan
python -m titan.cli prepare raw.pdb --output prepared.pdb \
    --histidine-policy accept --protonation-policy accept \
    --auto-disulfides --preserve-ion MG --preserve-ion K

# What route would each non-polymer residue take?
python -m titan.cli ligand routes holo.pdb --water tip3p

# Check parameters you already have, including an isolated tleap build
python -m titan.cli ligand inspect ADP.mol2 --frcmod ADP.frcmod
python -m titan.cli ligand validate --mol2 ADP.mol2 --frcmod ADP.frcmod \
    --charge -3 --structure holo.pdb

# Generate parameters; the formal charge is required, never inferred
python -m titan.cli ligand parameterize ligand.sdf --name L01 --charge -1

# An MD protocol: physical durations in, .in files out
python -m titan.cli protocol --topology system.prmtop \
    --mapping prepared.mapping.json \
    --production "500 ns" --timestep "4 fs" --replicas 3 \
    --output ./protocol

# A holo system: ligands, structural ions, a chosen Li/Merz tuning
python -m titan.cli build holo.pdb \
    --ligand ADP.mol2:ADP.frcmod --ligand PEP.mol2:PEP.frcmod \
    --preserve-ion MG --preserve-ion K --ion-tuning iod
```

Tests:

```bash
python -m pytest tests -q          # everything
python -m pytest tests -q -m "not slow"   # skip the real tleap runs
```

### Validation, in three levels

**1. Fast, and the default.** No graphical environment, no browser window.

```bash
PYTHONPATH=backend/src \
conda run -n titan python \
-m pytest -q
```

**2. The live viewport gate.** Runs `tools/probe_interaction.mjs` against a real
windowed browser and judges its JSON result.

```bash
DISPLAY=:1 TITAN_RUN_LIVE_VIEWER=1 \
PYTHONPATH=backend/src \
conda run -n titan python \
-m pytest -m live_viewer -vv
```

**3. Full release validation**, the whole suite with the gate enabled:

```bash
DISPLAY=:1 TITAN_RUN_LIVE_VIEWER=1 \
PYTHONPATH=backend/src \
conda run -n titan python \
-m pytest -q
```

Or `tools/run_live_viewer_gate.sh [--gate|--full|--probe]`, which resolves the
repository root from its own location and can be run from anywhere.

#### Why the live gate is optional, and why it is not optional

It is **opt-in** because it opens a real browser window on the developer's
desktop, which a plain `pytest -q` has no business doing, and because it needs
a display that CI and a remote shell may not have. Without
`TITAN_RUN_LIVE_VIEWER=1` it skips with the reason printed.

It is **not optional before a release**, because it is the only thing here that
can catch an interaction defect. Everything else about the probe is a *source*
assertion — that the file contains the right checks — and a source assertion
cannot fail when the browser does. On 2026-08-03 the suite was green at 937
tests while nine of the probe's forty live checks had been failing for days.

#### It must not be headless

A headless browser picks differently and composites differently, so a headless
pass says nothing about the windowed behaviour. The probe reports which mode it
ran in and the gate refuses a headless report; `probe_command()` never passes
`--headless`, and that is asserted.

`DISPLAY` is the X server the browser draws into — `:1` on this machine (`:0`
does not exist). It is used for nothing else.

#### How hit testing gets in the way

The WebGL ID buffer answers "which atom is drawn at this pixel". That is not
"what would a click here hit". The scene title, the tooltip and the label layer
sit in front of the canvas, and a synthetic click under one of them lands on
*that element* — the viewer then sees a click on empty space and clears the
selection, which reads exactly like a broken selection grammar.

That is what those nine failures were, and none of them were product defects.
Every pick target is now hit-tested with `document.elementFromPoint(...) ===
canvas` before it is offered, every click re-checks before dispatching, and the
refusals are recorded (`getPickTargetRejections`). Do not "fix" a failure here
by hiding a legitimate overlay.

#### Diagnosing a failure

The gate prints the name and detail of every check that failed. For more,
run the probe directly and read its JSON:

```bash
tools/run_live_viewer_gate.sh --probe | jq '.checks[] | select(.passed == false)'
tools/run_live_viewer_gate.sh --probe | jq '.protocol_rejections, .pick_target_rejections'
```

Drop `--json` from the underlying command for the human-readable list, and
`--headless` exists on the probe for debugging only — never for the gate.

The desktop application:

```bash
cd desktop && npm install

# development: Vite serves the frontend, the window loads it from devUrl
npm run tauri dev

# the supported build. Runs the frontend build and embeds the assets.
npx tauri build --no-bundle
```

`cargo build --release` is **not** a way to produce the application. It compiles
the Rust successfully and yields a binary whose window opens blank: it does not
run the frontend build, and the assets are never embedded. Use `npx tauri build`.

Opening the real window, with screenshots and a recording:

```bash
tools/smoke_desktop.sh                    # the automated smoke check (debug + Vite)
tools/smoke_desktop.sh --release          # the shipped binary, no dev server
tools/demo_desktop.sh --release           # drives the window and records it
```

The smoke check drives Inspect and then Prepare in the real window and refuses
to pass on a green tick it cannot account for: a `passed` run missing a required
artifact, a `failed` run with an empty findings list, a Prepared view without a
prepared structure, or a reply that disagrees with the manifest on disk. Those
refusals are themselves tested, in `tests/test_release_harness.py` — a harness
that cannot be made to fail is decoration.

Both need a real X server. There is no headless substitute: a WebView that never
starts, an `invoke` that never resolves and a sidecar that never handshakes are
exactly what a headless page cannot tell you about.

## Layout

```
backend/src/titan/
├── domain/         pure models, no I/O — recipes, revisions, artifacts, provenance
├── environment/    MD toolkit discovery, capability probing, subprocess isolation
├── adapters/
│   ├── execution/  async subprocess runner with a clean environment
│   └── mdtools/      tleap, antechamber, parmchk2, log parsing, verification
├── ligands/        MOL2/frcmod readers, chemistry checks, ions, routing
├── structure/      snapshot, identity, operations, detectors, preparation plan
├── protocol/       exact time, stage specs, mask resolution, mdin compiler
├── trajectory/     lazy frames, coordinate spaces, imaging, superposition, follow
├── session/        the desktop protocol: runs, states, invalidation, sidecar
├── presentation/   the serialisable scene contract for the interface
├── cache/          content-addressed cache for expensive external tools
├── tleap/          typed IR → renderer → tleap.in
├── application/    build and ligand services
└── diagnostics/    structured findings shared by every layer

viewer/index.html   the Orbit viewer, consuming a scene.json

desktop/
├── src-tauri/      the Rust shell: filesystem, child process, three commands
├── src/            React: pipeline strip, panels, Orbit embed
└── src/lib/        the wire contract, mirrored from session/protocol.py
```

A user project on disk:

```
myproject/
├── titan.project.json    manifest: decisions and references, never bulk data
├── inputs/                     original structures and ligands
└── builds/build-0001/          isolated, self-contained, never overwritten
    ├── tleap.in                generated, commented with the reason for each line
    ├── leap.log
    ├── system.prmtop
    ├── system.inpcrd
    └── probe/                  the solvation measurement pass
```

### Data from earlier versions

Where TITAN keeps its own data is `~/.titan` (set `TITAN_HOME` to move it). A machine that ran an earlier version
under its previous name keeps working: the first time TITAN needs its data folder it copies the old one forward,
and the first time it opens a project that only has an old manifest it writes `titan.project.json` beside it.
Nothing old is moved or deleted, so an older build can still open the same folders.

## The decisions that shape everything else

**1. The environment is never inherited.** See
[ADR 0001](docs/adr/0001-environment-isolation.md). This machine has five MD toolkit
installations; the `tleap` that wins on `PATH` is MD toolkit 23.6 while
`PYTHONPATH` points at a source-built 25. Every subprocess gets an environment
built from an allowlist plus the chosen installation's own paths.

**2. Capabilities are read, not assumed.** The MD toolkit has no reliable version
string — the MD toolkit 23.6 here ships an `antechamber` that calls itself 22.0.
So the force field list, solvent boxes and ion sets come from reading
`dat/leap/`, and the UI offers exactly what the installation provides.

**3. `tleap.in` is compiled, not concatenated.** See
[ADR 0002](docs/adr/0002-tleap-typed-ir.md). A recipe becomes a typed
`TleapProgram` that can be validated, ordered and golden-tested before a single
character of script is written.

**4. There is no single ligand path.** See
[ADR 0004](docs/adr/0004-ligand-routes.md). Ions resolve against the
installation's own library and can never reach antechamber; nucleotides and
phosphates refuse to parameterise automatically; existing curated parameters are
validated rather than regenerated.

**5. What went in is counted against what came out.** See
[ADR 0005](docs/adr/0005-composition-reconciliation.md). tleap discards atoms it
considers duplicates and reports it as a warning, so "tleap succeeded" is not
evidence that the system is complete.

**6. A residue's identity survives renumbering.** See
[ADR 0006](docs/adr/0006-residue-identity.md). PDB identity is not unique even
within one file; `ResidueUID` carries an occurrence counter, and preparation
emits a mapping that includes the tleap unit index.

**7. Charge and tautomer are answered by different tools.** See
[ADR 0007](docs/adr/0007-protonation-evidence.md). propka decides whether a
group is charged, reduce decides which nitrogen holds the proton, and the report
names which evidence produced each proposal.

**8. The interface joins on identity, not on PDB fields.** See
[ADR 0008](docs/adr/0008-interface-contract.md). Four K⁺ at residue 704 are four
entities in the viewer for the same reason they are four in the topology.

**9. Time is exact, and never rounded.** See
[ADR 0009](docs/adr/0009-exact-time.md). Durations and output intervals are
whole attoseconds; `duration = timestep × steps` holds exactly or the protocol
does not compile.

**10. A restraint is projected to atoms, not residues.** See
[ADR 0010](docs/adr/0010-selection-projection.md). `&!@H=` excludes every
hydrogen, so the viewer lights the exact atom set MD toolkit will hold — and a
divergence the level of detail does not explain blocks the scene.

**11. One entity, five numberings, one definition.** See
[ADR 0011](docs/adr/0011-identity-lineage.md). The same ion is `K 704`, `K 683`,
unit 2681, topology atom 43964 and scene atom 22060. Every translation goes
through `LineageIndex`; nothing rebuilds an identity locally. For anything
dynamic the anchor is `topology_atom_index`.

**12. Coordinates carry the name of their space.** See
[ADR 0012](docs/adr/0012-coordinate-spaces-and-alignment.md). `raw`, `imaged`
and `aligned` are different numbers for the same atom, and every transform
states which it consumes and which it produces. The order — image, centre,
align — is data, not a comment, so a test asserts it. The rotation convention is
cpptraj's, established by measurement: `x' = R @ x + t` on column vectors, which
for an `(N, 3)` array is `@ R.T`.

Two things that probing overturned. Fractional rounding is not the minimum image
in a truncated octahedron — the cell PfPK2 actually uses — where it is wrong 28%
of the time by up to 18 Å. And `autoimage` is a change of reference frame, not a
repair: three K⁺ with identical coordinates in two frames were displaced 17.005 Å
by it, because the solute moved.

**13. Camera and coordinates are separate axes, and a distance survives
alignment.** See
[ADR 0013](docs/adr/0013-local-environment-and-distance.md). `highlight` was a
camera mode wearing the name of a coordinate space, and the panel read "Raw
coordinates" over `imaged → imaged`. The two are now independent, and `raw`
combined with a periodicity is refused rather than relabelled.

A rigid transform preserves distances — the translation cancels in `B − A` and
the rotation is orthogonal — so measuring in the aligned space is correct, and
was verified bit-identical. Choosing the *periodic image* after alignment is not:
the box belongs to the unrotated frame. Neighbours therefore carry their
`lattice_shift`, so the viewer draws each one in the image its distance was
measured to. Neighbour counts are reported as `selected by topology`,
`drawn in scene` and `omitted by detail level`, which always sum.

**14. Two temporal regimes, and the unit of imaging is the molecule.** See
[ADR 0014](docs/adr/0014-continuous-representation.md). `seekable` reconstructs
every frame on its own; `continuous` places each entity in continuity with the
previous one. Neither is the correct one — they answer different questions, and
a test asserts that neither description calls itself true.

Periodicity is never chosen per atom: the unit is the connected molecule from
the bond graph, and every atom of an entity gets one shift. Categories come from
the Inspector's `residue_class`, carried through the mapping and the lineage
rather than re-derived from names.

Probing overturned three assumptions. No cpptraj mode reassembles a molecule
that is already split — a 45.96 Å bond survives `unwrap bymol`, `unwrap byres`,
`image bymol` and `autoimage` alike — because sander writes molecules whole
(longest bond 1.897 Å) and MD toolkit never needs one. And fractional rounding, which
is wrong 28% of the time for the minimum image, is *exact* for unwrapping a
well-sampled trajectory; it only fails past half the smallest perpendicular
width of the cell.

**15. The frontend never decides that a step passed.** See
[ADR 0015](docs/adr/0015-desktop-shell-and-trajectory-cache.md). The desktop
shell is three processes — React in a webview, Rust owning the filesystem and
the child process, Python owning the science — agreeing on one versioned
contract checked at the handshake and on every reply.

`RunRecord.settle()` writes the run's own state from the exception it did not
survive, the diagnostics it produced, and the verdict of its stage's artifact
contract; nothing else may set `passed`. tleap exits 0 having dropped three
potassiums, so "the process exited" is not the same claim.

Eight canonical states. `stale` is not a shade of `warning`: a warning is a
finding about the science, stale says the finding is about a different input.
Every run records its input hashes when it *starts*, and staleness propagates
downstream — a Build on a stale Prepare is no more current than the Prepare.

**20. A component is chemistry, not a residue name.** See
[ADR 0020](docs/adr/0020-general-component-model-and-parameterization-routing.md).
Routing used to consult a hardcoded set of 26 residue names; everything outside
it was parameterised automatically. A structure whose depositor used a different
name went through, and a molecule genuinely unsuitable went through because
nobody had listed it. The property that decides — net formal charge, whether the
bond orders are known, whether the elements are covered — is not in a name.

Components are found by connectivity, classified from the bond graph with every
competing candidate kept, matched to the installation's own libraries by
verified identity, and routed by capability. A metal never reaches the organic
route; a covalent component is refused rather than cut out; a molecule with no
bond orders blocks rather than being guessed at. `tests/test_no_fixture_hardcoding.py`
asserts that no production decision names anything in the fixtures — over
executing code, with docstrings stripped, because the prose that records *why*
the code is shaped this way has to survive.

**19. `passed` means the backend read the output back.** See
[ADR 0019](docs/adr/0019-run-lifecycle-and-artifact-contracts.md). `do_run_prepare`
reported `passed` having written no file at all: the state was decided from the
diagnostics alone, and it had produced none. Every step now declares a
`StageArtifactContract`, and validating it re-reads each artifact off disk —
present, regular, inside the project, non-empty, hashing to what the record
claims, parsing with the model that wrote it, and stable across two reads.

`failed` is the eighth state, and it is not a shade of `blocked`. Blocked is a
scientific verdict — the step ran and the finding stops the pipeline. Failed
means no verdict was reached: it raised, or an artifact it promised is missing
or does not match its hash. Reading one as the other sends a user looking for
the wrong problem, so they differ in colour, glyph, wording and a left rule that
does not depend on hue.

**16. A category is carried, and a loop is not an algorithm.** See
[ADR 0016](docs/adr/0016-hardening-classification-and-throughput.md). `savePdb`
writes every atom as `ATOM` — 148 of them for ADP and PEP, zero HETATM — so
`hetero` is not chemical evidence. `ComponentRole` is decided where it is
knowable and travels through the mapping and the lineage; a topology imported
with no history falls back to connectivity and the canonical residue sets, and
says it inferred the answer.

The continuous export went from **107.40 s to 0.167 s per frame** on the real
275,126-atom system without changing any mathematics: the partition is compiled
once into flat arrays and each frame is a few whole-array operations. The slow
reference implementation stays in the tree as the definition both paths are
checked against.

Checkpoints cost **0.29 s** for three checkpoints of 77,370 entities — the
earlier `n²/2c` estimate described a mistake in the code, not the problem.

## Notes on scope

`pmemd` ships with the licensed MD toolkit distribution and is never bundled;
TITAN detects what the user installed and reports its absence rather than
pretending it is there. The MD toolkit itself is free, but is treated as an external
dependency for the same reason.

The pipeline suggests; it does not decide. Every difference between the input
structure and the prepared one is a typed operation carrying its evidence,
confidence and rationale, and it is inert until a human or an explicit policy
flag confirms it. `titan inspect` prints the proposals; `titan
prepare` refuses to run while any are unconfirmed.

## Acceptance case

The PfPK2 holo tetramer drives the test suite. `tetraholo_fixed.pdb` is a real
structure that silently loses three K⁺ ions in tleap, and a hand-written script
was what previously turned it into a usable input. End to end:

```
tetraholo_fixed.pdb
   -> inspect    4 K share residue number 704 (blocking)
                 44 histidines, 4 buried aspartates proposed
   -> prepare    116 operations, composition preserved exactly
   -> build      44,052 atoms, K x4, MG x8, charge -12.008
```

That matches the reference pipeline's output, with the histidine states agreeing
on **44 of 44** residues — derived from reduce and propka rather than read from
a table.

## The viewer

```bash
python -m titan.cli view tetraholo_fixed.pdb \
    --histidine-policy accept --protonation-policy accept --auto-disulfides
```

Findings are bound to geometry: selecting one lights the residues it concerns,
and selecting a residue lists its findings and the revisions proposed for it.
The prepared state is available without running a build, so the effect of a plan
can be seen before committing to it.

With `--protocol-topology`, the viewer also carries the MD protocol: a strip of
stages along the bottom, a contextual panel of effective values, and a restraint
card that lights **exactly** the atoms MD toolkit will hold. Selecting
`solute heavy atoms` on the PfPK2 tetramer lights 22,052 atoms and no hydrogen;
restraining one K⁺ lights one atom.

Both are shareable. `?finding=INSPECT.RESIDUES_WILL_MERGE` opens on the blocking
finding with its four ions lit; `?select=1/A/704%231` selects one of them by its
canonical identity; `&state=prepared` opens the prepared structure;
`&stage=stage-equil-density&restraint=on` opens a protocol stage with its
restraint overlay pinned.

Inspection is cached on the exact bytes given to each tool, plus its version,
arguments and the parameters that change interpretation. On the PfPK2 tetramer
that is **34.9 s cold, 0.2 s warm** — and the raw `.pka` and reduce output are
kept in the cache entry, so provenance survives it.

## Copilot

A model you connect with your own API key (OpenAI-compatible, Anthropic, or a
local server) can select residues, run analyses, change the representation and
answer questions about the open structure — only through typed tools, with
every call audited. It remembers each protein and the cases it has seen. Water
coordination can be computed on the static structure or over an MD trajectory.
See [ADR 0025](docs/adr/0025-copilot.md). Tests: `tests/test_copilot*.py`.

## License

TITAN is source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE):
free for personal, research, educational and other noncommercial use. Commercial use
requires a separate license from the author. It is not an OSI "open source" license.

The MD toolkit, RDKit and other third-party tools are **not** bundled and keep their own licenses.
