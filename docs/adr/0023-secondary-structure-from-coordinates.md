# 0023 — Secondary structure is computed, not read

## Context

The polymer is drawn as a tube and the interface says so, because
`workspace/panels.py` reports `secondary_structure` as
`Known.unknown("secondary structure is not assigned at Inspect")`. A ribbon for
a helix and an arrow for a strand need that assignment, and without it the
honest drawing is a tube.

The reason it was never assigned is a wrong inference: the files carry no
`HELIX` or `SHEET` records — gemmi reads zero of each from every fixture in this
repository — and their absence was treated as the answer. It is not. Those
records are the depositor's annotation. The fold is in the coordinates whether
anyone annotated it or not, and most files a user opens will have no annotation
at all: anything that has been prepared, minimised, or come out of a
trajectory.

## Decision

**Compute secondary structure from coordinates, by DSSP** (Kabsch & Sander
1983), in `structure/secondary.py`.

A backbone hydrogen bond is decided by the electrostatic energy

    E = 0.084 · 332 · (1/r_ON + 1/r_CH − 1/r_OH − 1/r_CN)   kcal/mol

with partial charges −0.42 e on the carbonyl oxygen and +0.20 e on the amide
hydrogen, and a bond declared at **E < −0.5 kcal/mol** — the paper's threshold,
unmodified. Helices are repetitive n-turns (n+4 → α, n+3 → 3₁₀, n+5 → π);
strands are ladders of parallel or antiparallel bridges.

`HELIX`/`SHEET` records, where a file has them, are not yet consulted. When
that changes they become a *source* recorded in the provenance, not a
replacement for the computation — a file may carry both, and they may disagree.

### Why DSSP

- **φ/ψ heuristics** need no hydrogen bonds and are the cheapest, but they
  misplace the ends of every element — which is precisely where a cartoon is
  looked at, because that is where one shape becomes another.
- **STRIDE** agrees marginally better with crystallographers' own annotations,
  at the cost of a propensity table fitted to a dataset. This program would
  then be shipping that dataset's opinion inside a picture, with no way for a
  user to see it.
- **P-SEA** works from Cα alone. That is for coarse-grained models; we have
  full backbones.
- **DSSP** needs only N, CA, C and O, adds no dependency, and is the reference
  the others are compared against. "This is the Kabsch–Sander criterion" is a
  claim a user can check. "We guessed from the dihedrals" is not.

### The amide hydrogen is constructed

Crystal structures rarely carry backbone H. DSSP's own construction is used:
1 Å from N, antiparallel to the preceding residue's C=O. The first residue of
each chain has no preceding carbonyl and therefore no amide hydrogen — it
cannot donate, which is correct rather than a gap to fill.
`hydrogens_constructed` records this, so a later version that reads real
hydrogens is distinguishable from this one.

### Cost is a constraint, not an afterthought

Both halves are linear in residues. Hydrogen-bond partners come from a uniform
grid over the carbonyl oxygens; bridge candidates come from the bond graph
rather than from every pair.

The bridge search was written all-pairs first, and
`test_the_assignment_is_linear_in_residues` caught it immediately: 0.040 s for
400 residues against 0.640 s for 1600 — sixteen times the work for four times
the residues. That is the same shape as ADR 0021's bond proposal, which froze
the application for 67 seconds on a 17k-atom tetramer. After the fix: 0.004 s,
0.019 s, and 0.087 s for 400, 1600 and 6400 residues.

## Consequences

`Known.unknown("secondary structure is not assigned at Inspect")` becomes a
real value with provenance: algorithm, version, reference, and whether the
hydrogens were constructed.

The eight DSSP states are kept, and reduced to three shapes in one place. A
ribbon cannot say "3₁₀", but a panel can, and the renderer must not invent its
own reduction.

A residue with an incomplete backbone is *reported* in `incomplete_backbone`
rather than assigned a state by guesswork. The cartoon will have to decide what
to draw there; it must not be a silent loop.

This ADR covers the assignment only. The ribbon, helix, arrow and loop geometry
is a separate piece of work in the renderer, and so is depth cueing.

## Required invariants

- The threshold and the coupling constant are the paper's, unmodified.
- No element of secondary structure crosses a chain boundary or a numbering gap.
- Only polymer residues are offered to the assignment: a water carrying an atom
  named `O` must never accept a hydrogen bond for the protein.
- A pair that cannot be evaluated returns `None`, never `0.0` — "unknown" and
  "no bond" are different answers.
- The assignment stays linear in residues, and is measured.
