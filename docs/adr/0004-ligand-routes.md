# ADR 0004 — Three ligand routes, and automatic GAFF2 is the last one

Status: accepted
Date: 2026-07-24

## Context

A structure's heteroatoms are not one kind of thing. The PfPK2 holo tetramer
that drove this work contains, per asymmetric unit: 4 ADP, 4 PEP, 8 Mg²⁺, 4 K⁺
and 28 crystallographic waters. Sending all of them down a single
"ligand → antechamber → parmchk2" path is wrong in three different ways:

* **Mg²⁺** has nothing for AM1-BCC to fit. GAFF would discard the Li/Merz
  parameters that already exist for it, in the exact water model being used.
* **ADP and PEP** are trivalent anions whose protonation state at physiological
  pH is a modelling decision. AM1-BCC is least reliable for exactly this class.
* **Water** belongs to the water model.

The project also had two parameter sets for the same two ligands, and they
disagree:

| | atoms | H | carbon types | bond orders | charge |
| --- | --- | --- | --- | --- | --- |
| `param/ADP` | 27 | **0** | `c1`, `c2` | all `1` | −2.999 |
| `param_Hfix/ADP` | 39 | 12 | `c3`, `ca`, `cd` | `1`, `2`, `ar` | −3.002 |

The first is ADP with no hydrogens and an sp-hybridised carbon in the ribose:
the signature of antechamber run on a PDB, which carries neither hydrogens nor
bond orders. **Both load in tleap without an error.**

## Decision

Three routes, chosen before anything runs.

1. **Pre-parameterised** — the preferred path. Files the user already trusts are
   validated, not regenerated.
2. **Ions and simple cofactors** — resolved against the installation's own
   `atomic_ions.lib`, which states element and formal charge authoritatively.
   `classify_residues()` runs first, so an ion can never reach antechamber.
3. **Automatic GAFF2** — last, and refused by default for the species in
   `CURATION_PREFERRED` (nucleotides, phosphates, cofactors) unless the user
   asks for it explicitly with a confirmed formal charge.

Validation is layered, because no single check is sufficient:

* **Chemistry** (`LIGAND.NO_HYDROGENS`, `FLAT_BOND_ORDERS`,
  `IMPLAUSIBLE_HYBRIDISATION`, `CONNECTIVITY_MISMATCH`, charge checks)
* **frcmod provenance** — `ATTN, need revision` is an **error**, not a warning.
  parmchk2 filled the gap with an invented number; tleap accepts it silently.
* **Mapping** — every copy of the residue in the structure, against the
  template's atom names, before any force field loads.
* **Isolated build** — the ligand alone in tleap, which is the only thing that
  finds a missing torsion term.

A note on what each layer does *not* do. The connectivity check catches the
broken PEP but **not** the broken ADP: antechamber assigned types that are
self-consistent with the hydrogen-free connectivity it saw. The mapping check
reports the broken ADP as a *perfect* match, because it is hydrogen-free just
like the PDB. Only the chemistry layer separates them. Each layer earns its
place by catching something the others miss.

## Consequences

The default path is slower and asks more of the user: a formal charge must be
stated, and a nucleotide will not parameterise itself. That is the intended
trade. The alternative is what the fixtures demonstrate — a complete-looking
parameter set for a molecule that is not the one being studied.

`RawCommand` and `BuildOptions` remain the escape hatches for users who need to
override, and every override is recorded in the manifest rather than assumed.
