# ADR 0005 — Count what went in against what came out

Status: accepted
Date: 2026-07-24

## Context

Building the real PfPK2 holo tetramer from `tetraholo_fixed.pdb` produced a
topology tleap was satisfied with: exit 0, no errors, 44,045 atoms, correct
counts of ADP, PEP and Mg²⁺. The net charge was −19.008.

It should have been −16. Three of the four K⁺ ions were missing.

The cause is one warning, buried among thousands:

```
Atom names in each residue should be unique.
     (Same-name atoms are handled by using the first
      occurrence and by ignoring the rest.
```

All four potassium ions carried residue number **704** — one per chain, on
consecutive lines, differing only by chain ID. tleap's PDB reader merged them
into a single residue holding four atoms all named `K`, kept the first and
discarded the rest.

Two details make this worse than a normal bug.

**It is invisible to every other check.** The build succeeded. The topology is
internally consistent. ParmEd reads it happily. The charge is wrong by exactly
three units, which is not obviously wrong for a system that is legitimately
charged.

**It is luck-dependent.** The eight Mg²⁺ ions also share residue numbers across
chains, and all eight survived — because their numbering happens to alternate
(702, 703, 702, 703, …) so consecutive records differ. The same structure after
`assign_protonation.py`, which renumbers residues globally, builds all four K⁺
correctly. The production system was right by accident.

## Decision

After every build, compare the non-polymer residues in the input structure
against the residues in the topology. Any species with fewer copies out than in
is a **critical** finding that fails the build.

```
TOPOLOGY.RESIDUES_LOST  3 of 4 K residues are missing from the topology
```

Water is exempt, because solvation legitimately changes its count.

This is deliberately not implemented by parsing the log. The warning text is
generic, does not name the residue, and appears in builds that lose nothing.
Counting is ground truth, needs no pattern to be kept up to date across
MD toolkit versions, and catches the whole class: duplicate numbering, dropped
altlocs, residues that matched no template.

## Consequences

A second structure parse per build — negligible next to solvation.

Implementing it surfaced a related defect. Inputs were staged beside the build
outputs, so a structure named `system.pdb` was overwritten by the `system.pdb`
that `savePdb` writes, and reconciliation ended up comparing the output against
itself. Inputs now stage into `inputs/` inside the build directory, which
removes that class of collision entirely.
