# ADR 0008 — The interface keys residues on `ResidueUID`, never on PDB fields

Status: accepted
Date: 2026-07-25

## Context

The Inspector found that four K⁺ ions written as `K 704` in four chains are one
residue as far as tleap is concerned, and three of them were silently discarded.
The fix was `ResidueUID` (ADR 0006).

A viewer is a second consumer of the same structure, and it faces the same
temptation for the same reason: `chain + resseq + resName` looks like a natural
key, it is what the file gives you, and it is wrong. A viewer that used it would
show three potassiums where there are four, or highlight the wrong one when the
user clicks a finding — a chemistry bug reappearing as a selection bug, in a
place where it is even harder to notice because the picture still looks fine.

So the contract had to make the correct key the easy one.

## Decision

`presentation/scene.py` is the only surface between the backend and any
interface. Every residue in a `Scene` carries:

- `uid` — the structured `ResidueUID`, occurrence included
- `id` — its canonical string form, `model/chain/resseq[icode]#occurrence`

and **everything else joins on `id`**: atoms, diagnostics, proposals, the
original-to-prepared mapping, the backbone traces. `uid_key` always writes the
occurrence, even when it is 1, so that nothing is tempted to treat a shorter
form as equivalent. `parse_uid_key` is its inverse, which is what makes a
selection shareable as a URL.

Three supporting decisions came out of building it:

**Level of detail applies to the polymer only.** A tetramer is 22,000 atoms and
a browser does not need all of them to show a fold. But heteroatoms — ligands,
ions, structural waters — are the content the findings are *about*, and are
never decimated at any detail level. `test_heteroatoms_are_never_decimated`
holds that at all three settings.

**Connectivity is computed in the backend.** `TracePath` carries the alpha-carbon
polyline per chain *and the indices where it breaks*, using the same C–N
distance criterion the detectors use. A viewer left to infer connectivity would
draw a continuous line across a chain break — hiding the exact defect the
Inspector reports about that chain.

**Findings are bound to geometry, not to prose.** A `DiagnosticView` carries the
residue ids it concerns, resolved from the diagnostic's `location` and from the
residue labels named in its detail text. Clicking a finding lights the residues;
clicking a residue lists its findings. Neither side parses a sentence.

## Consequences

The scene is a snapshot, not a live connection. It is written as JSON and the
viewer loads it, which is enough for inspection and deliberately not enough for
editing — accepting a proposal from the interface will need a real command
channel, and that is where the Tauri shell earns its place.

Payload size is the honest cost: 3.5 MB at trace detail for the PfPK2 tetramer,
5.8 MB at backbone. Most of it is the repeated id strings that make the contract
readable. Indexing them would shrink it several-fold and is not yet done,
because a debuggable contract was worth more than a small one at this stage.
