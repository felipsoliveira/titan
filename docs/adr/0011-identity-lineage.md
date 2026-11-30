# ADR 0011 — One canonical lineage for every identity an entity carries

Status: accepted
Date: 2026-07-25

## Context

The same potassium ion is called five different things as it moves through the
pipeline:

| stage | identity |
| --- | --- |
| original PDB | `K 704` in chain A |
| prepared PDB | `K 683` in chain A |
| tleap unit | residue `2681` |
| topology | residue index `2680`, atom index `43964` |
| scene | atom index `22060` |

Every one of those is correct in its own frame of reference. Every translation
between them is a place where the wrong one can be used, and the failure mode is
always the same: **the join silently returns nothing, or returns the wrong
thing, and the result looks plausible.**

It has now happened four times, in four different modules:

1. **tleap** merged four K⁺ into one, because its PDB reader keys on
   `(name, resseq, icode)` and ignores the chain. Three ions were discarded with
   a warning, and the topology was three charge units wrong.
2. **Disulfide emission** was one step away from writing `bond mol.704.SG`,
   where `mol.N` means the Nth residue of the unit — not residue N.
3. **The restraint projection** joined a *prepared* structure view on *original*
   identities. Every ligand atom was lost — 108 ADP plus 40 PEP — while the
   polymer matched by accident, because polymer residues are not renumbered.
4. **A trajectory export** produced zero drawn atoms because the caller assumed
   `chain="A"`, and `savePdb` writes a **blank** chain identifier.

Each was found and fixed where it happened. That is the problem: there were four
places to fix, and there would have been a fifth.

## Decision

`structure/lineage.py` holds the translation, once.

`EntityLineage` carries all five residue identities; `AtomLineage` carries the
atom-level ones. `LineageIndex` is built once from a `PreparationMapping`,
optionally enriched with a topology and a scene, and every lookup is a dictionary
read. Nothing derives an identity from parts at the call site.

Two rules make it usable rather than merely present:

**`topology_atom_index` is the anchor for anything dynamic.** A trajectory frame
is an array of coordinates in topology order. The frame changes, the coordinate
changes, the chemical identity does not. Names and residue numbers stay in the
Inspector, where humans read them, and never enter the animation path.

**The view states which map to use.** `by_scene_key` takes the view's own
`label` — `original` or `prepared` — instead of guessing. The mismatched
combination returns `None` rather than the wrong residue.

`identity_mapping(snapshot)` covers the case where TITAN did not prepare
the structure, reading the chain from the file rather than assuming it.

## Consequences

`projection.py` lost its hand-written join and got shorter. `selection.py` and
`plan.py` now share one definition of the key instead of two copies.

Freezing it immediately exposed a defect the previous code had been hiding: an
`AtomLineage` holds its residue by value, so updating only the residue list left
every atom pointing at a stale copy without `scene_residue_id`. That made an
*undrawn* atom indistinguishable from an atom whose *residue was missing* — and
would have turned every reduced-detail scene into a hard failure. A test for the
"omitted by level of detail" path caught it; without the lineage there was no
single place where that path existed to test.

The cost is one more object to build. It is built once per scene and read
thousands of times, which is the right way round.
