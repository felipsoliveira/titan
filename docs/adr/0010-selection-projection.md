# ADR 0010 — A restraint is projected to atoms, never to residues

Status: accepted
Date: 2026-07-25

## Context

`solute_heavy_atoms` compiles to `:1-2668,2673,2676,2679-2680&!@H=`. The residue
part is only half of it: `&!@H=` excludes every hydrogen. A viewer that lit the
whole residue would show 44,052 atoms held where MD toolkit will hold 22,052 —
confidently wrong about exactly the thing a user opens the viewer to check.

Level of detail complicates the arithmetic. At `trace` detail the scene carries
2,852 of 22,092 atoms, so a selection of 22,052 cannot have 22,052 counterparts.
That is expected. Distinguishing it from a real divergence is the whole problem.

## Decision

`SelectionProjection` is computed at **atom granularity**, joining topology to
scene on `(tleap unit index, atom name)`. Position cannot be used: tleap builds
hydrogens from its own templates and places them where the template says, so
atom order inside a residue is not preserved between the prepared PDB and the
topology. The name is.

Three counts are carried, and they must reconcile:

```
scene_atom_count + omitted_by_detail == topology_atom_count
```

- **omitted by detail** — the residue is in the scene but marked `truncated`.
  Reported as info; the count shown to the user stays the topology's, because
  that is what MD toolkit will restrain.
- **anything else** — a selected atom whose residue is fully present and which
  still has no counterpart. **Critical, and blocking.** The scene and the
  topology are describing different systems, and a nearly-right highlight is
  worse than none.
- **no topology available** — falls back to residue granularity and says so,
  including that a mask with `&!@H=` selects fewer atoms than are lit.

Atom sets travel as **compressed index ranges** into `scene.atoms`, not as
identifiers. A contiguous selection of 22,052 atoms costs one pair; the real
`solute_heavy_atoms` selection costs four.

## Consequences

The blocking check earned its place immediately. The first run reported *148
selected atoms with no counterpart* — 108 ADP plus 40 PEP, every ligand atom.
The cause was joining the **prepared** structure view on the **original**
residue identity. The polymer matched by accident, because polymer residues are
not renumbered; the non-polymer residues, which are exactly the ones that were,
did not.

That is the same class of error as the four merged potassiums, appearing a third
time in a third place. `ResidueMappingEntry` now exposes `original_uid_key` and
`prepared_uid_key` as a single definition each, and the projection picks by
`view.label` instead of assuming.

The remaining cost is honest: at reduced detail a restraint cannot be shown in
full, and the interface says which fraction is drawn rather than implying the
picture is complete.
