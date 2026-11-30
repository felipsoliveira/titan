# ADR 0006 — Residue identity carries an occurrence counter

Status: accepted
Date: 2026-07-25

## Context

Every decision the Inspector records attaches to a residue: this histidine is
HIE, that cysteine joins a bridge, this alternate conformation is the one to
keep. The address used for that attachment has to survive the rest of the
pipeline, and PDB numbering does not — `pdb4amber` renumbers, tleap renumbers
again, and a decision about "HIS 247" would silently reattach to a different
residue.

The harder problem is that PDB identity is not unique *within a single file*.
In the PfPK2 tetramer the four K⁺ ions are all `K 704`, distinguished only by
chain. And tleap's PDB reader does not use the chain: it starts a new residue
when `(resName, resSeq, iCode)` changes from the previous record. Four adjacent
records with the same three fields become one residue, and three ions are
discarded with a generic warning.

So an identity scheme built on `chain + resseq + name` is not merely fragile —
it cannot even represent the situation that caused the bug, because it would
map the four distinct ions onto four equal keys the moment the chain is dropped.

## Decision

`ResidueUID` carries `(model, chain, resseq, icode, hetero, occurrence)`, where
`occurrence` is assigned in file order and disambiguates residues the PDB format
itself cannot tell apart.

It also exposes the two lossy views deliberately:

- `pdb_key` — what the PDB format can express
- `chainless_key` — **what tleap actually sees**

The merge detector is written against `chainless_key` plus adjacency, which is
the exact predicate. That precision matters: the eight Mg²⁺ ions also share
numbers across chains, and all eight survive, because their numbering alternates
so no two adjacent records collide. A detector keyed on collision alone would
have reported them as broken; one keyed on adjacency reports the truth.

Non-adjacent collisions are still reported, as warnings — harmless today, a
merge as soon as anything reorders the file.

Renumbering is proposed for non-polymer residues only. Polymer numbering is what
the user, the literature and every mask refer to, and in a homomultimer every
polymer residue legitimately shares its number across chains. Reporting those
produced 682 diagnostics on the first run, of which one was the real finding.

## Consequences

Preparation produces a `mapping.json` relating every prepared residue to its
original identity, and it carries the **tleap sequential index** as well —
because `bond mol.123.SG` addresses the 123rd residue of the unit, not residue
123 of the PDB. Emitting disulfides against PDB numbering bonds the wrong atoms,
silently.

Anything downstream that wants to relate a topology atom back to what the user
selected in a viewer goes through that mapping rather than guessing.
