# 0021 — The Inspect workspace, and a renderer that stops drawing

## Context

Inspect was a visualiser plus a report. A user could open a structure, wait for
`reduce`, `propka3` and every detector to finish, and then read a list of
findings beside a picture they could rotate. They could not select anything
below the residue level, could not measure anything, could not ask what was near
a metal, could not see a component's chemistry, and could not tell the program
what they had concluded.

Four measurements forced the shape of what replaced it.

**A still scene cost more than a moving one should.** With a 16,095-atom
structure loaded and nothing moving, an external probe counted **542 frame
requests and 5,406,992 draw calls over five seconds**, at 3.95 ms of CPU per
frame against a 5.5 ms budget. The cause was two lines: `frame()` ended with an
unconditional `requestAnimationFrame(frame)`, and `draw()` issued one
`beginPath/arc/fill` per atom after allocating one JavaScript object per atom in
`project()`. At 275,126 atoms the same code spent 11.15 ms per frame drawing a
picture nobody was interacting with.

**The scene format could not carry an all-atom structure.** `scene.json` is one
JSON object per atom. For the solvated system at full detail that is **76.5 MB**
which the WebView parses into 275,126 objects before the first frame. The
existing mitigation was to send `backbone` detail, which silently dropped every
side chain as well as the solvent — 8,024 of 16,095 atoms for a small protein,
and no bonds at all at any tier.

**Cancel did not cancel.** `run.cancel` added a run id to a set, and the set was
consulted at phase boundaries. A user who pressed Cancel during `reduce` was
shown "cancelled" while `reduce` kept a core busy and `propka3` started
afterwards. There was no path from the button to the process.

**The viewport was empty until Inspect finished.** Nothing produced a drawable
scene except a completed inspection, so opening a structure meant a spinner for
however long the tools took.

## Decision

### The renderer is WebGL2, and it draws only when something changed

`viewer/index.html` gains `TitanGL`, an instanced-impostor engine, and
`TitanScene`, a quality policy and a dirty-flag scheduler. Atoms are one
`drawArraysInstanced` over a shared quad with the sphere solved per fragment;
bonds are one instanced call over a shared prism. Positions, radii, colours and
pick ids are uploaded once and never touched by a frame.

Seven flags name the reasons a frame is needed — `camera`, `geometry`, `style`,
`selection`, `labels`, `overlay`, `animation`. When none is set the scheduler
does not call `requestAnimationFrame` at all. Measured after: **0 frame requests
and 0 draw calls** over five idle seconds at every size, and 0.04 ms of CPU per
frame while rotating 44,324 atoms with 45,775 bonds.

Selection is a `Uint8Array` and a `bufferSubData`; it does not rebuild geometry.
Picking renders atom ids to an offscreen framebuffer and reads one pixel, on
demand — not once per frame, and hover is coalesced to one query per animation
frame.

The Canvas 2D path is kept as a genuine fallback for a machine with no WebGL2,
and the renderer reports which one it took.

### The scene is buffers, and level of detail is declared

`titan.workspace.geometry` produces a `GeometryPayload`: typed arrays for
position, radius, colour, element, residue index, chain index, role, flags,
occupancy, B-factor and bonds, base64 encoded, with identity held once per
residue rather than once per atom. The solvated system is 3.66 MB instead of
76.5 MB and carries *more* content — every solute atom and every bond.

Every tier states what it omitted and how much. Bulk solvent is the only class
that may be dropped, and the count is on the payload and on screen. Ligands,
cofactors, metals, ions and modified residues are never decimated at any tier.

### Bonding is linear, and refuses what it cannot know

Connectivity comes from covalent radii on a uniform grid — O(N·k) with k bounded
by physics. A previous proposal compared every pair, which froze the application
at 17,000 atoms; nothing in `workspace/bonding.py` may reintroduce a pairwise
sweep. Bond *orders* are never inferred from distance: every geometric bond
carries `order=0` and `source="geometry"`, and the 2D depiction draws a topology
diagram rather than inventing a Kekulé structure.

Metals and monatomic ions get no covalent bonds. Coordination is a separate
analysis that reports the donors and the distances, which is a stronger and more
honest statement than four sticks.

### Every action is a typed command with a mutability

`workspace/commands.py` holds the catalogue. Three mutabilities and no fourth:
`renderer_only` executes in the viewport, `backend_analysis` returns a derived
result, `workflow_proposal` records intent for Prepare. A command that would
change a coordinate, a bond order, a protonation state or an identity is not
expressible.

The context menu is *generated* from the catalogue, so the shell cannot offer an
action the backend does not implement. Unavailable items are shown disabled with
the reason — "partial charges are not known at Inspect; Parameterize assigns
them" — because hiding them teaches the user the feature does not exist.

### Cancellation is a token that reaches the process

`domain/cancellation.py` defines `CancelToken`, passed from the sidecar through
`InspectorService` to `ReduceAdapter`, `PropkaAdapter` and `ToolRunner`.
Subprocesses run in their own session; cancelling sends SIGTERM to the process
*group*, waits a grace period, then SIGKILL. The tool's completion is raced
against the cancellation rather than awaited with the escalation in a `finally`,
because a `finally` cannot run until the await it guards returns — a tool that
ignores SIGTERM survived the first implementation for its full timeout.

Pure-Python phases check `raise_if_cancelled()` between detectors and every
16,384 atoms in the bonding loop. A cancelled Inspect writes to a staging
directory that is discarded, commits nothing, reaches `state="cancelled"`, and
can be run again with a fresh token.

### Opening a structure is not running Inspect

`structure.open` reads the file, bonds it and returns geometry. It runs no
subprocess, starts no run, produces no artifact and records no provenance,
because nothing scientific was concluded — opening a file is not a result. The
viewport is navigable in 280 ms for a 16k structure. Inspect runs afterwards and
its findings *attach* to the structure already on screen.

## Consequences

**Good.** Idle costs nothing. Interaction holds the display's refresh rate at
five times the previous content. The viewport is live before any tool runs.
Cancel stops the machine. Selection is hierarchical and survives a change of
detail tier, a switch to the prepared structure and a reload, because it is
anchored on canonical identity rather than on buffer indices.

**Costs.** The viewer is a larger single file — the engine, the policy and the
scheduler are about 1,600 lines of it. Two rendering paths exist, and the
fallback is exercised only where WebGL2 is unavailable; `test_renderer_contract`
asserts the fallback is still reachable but does not measure it.

**Known limits, stated rather than hidden.**

- Cartoon and ribbon are not implemented. `representation.cartoon` draws the
  polymer trace, and the catalogue does not claim otherwise.
- Surface is absent from the catalogue entirely rather than present and broken.
- Secondary structure and solvent accessibility are not assigned at Inspect; the
  residue panel says so instead of showing a blank.
- Hydrogen bonds without hydrogens use a heavy-atom criterion and cannot
  distinguish donor from acceptor. The method string says which criterion ran.
- The 2D depiction needs RDKit. Without it the panel reports its absence and
  everything else is unaffected.
- Periodic minimum-image is applied only when a box exists and was asked for;
  requesting it without a box reports the raw separation and says why.

## Measurements that changed a decision

Four analyses were wrong on first implementation and the fixes are recorded in
the code where somebody would otherwise "simplify" them back:

- **Salt bridges** by "any N within 4 Å of any O" returned 7,671 hits on a
  16,000-atom protein — every backbone amide and its neighbour's carbonyl. Now
  found by local connectivity: terminal chalcogens on a centre bearing two of
  them, against primary-amine or guanidinium nitrogens. 315 hits.
- **Hydrogen bonds** included each residue's own N and carbonyl O, 1-4 through
  N–CA–C=O at 2.82 Å. Pairs within three bonds are now excluded.
- **Unusual valence** reported 976 atoms, almost all of them water oxygens in a
  hydrogen-free structure and CA atoms bonded across alternate locations. Fixed
  by exempting monatomic residues and by refusing to bond different altlocs to
  each other. 0 hits on the same structure.
- **Clashes** reported 68, every one an ion–carboxylate contact at ordinary
  coordination distance. Metals are now excluded and the limitation is stated.
