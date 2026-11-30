# 0020 — Components are chemistry, not residue names

## Context

`ligands/strategy.py` decided how to parameterise a molecule like this:

```python
CURATION_PREFERRED = {"ADP", "ATP", "AMP", "GTP", ..., "G6P"}   # 26 names
...
if upper in CURATION_PREFERRED:
    kind = "needs_decision"
```

Twenty-six residue names were held back from automatic GAFF2, and **everything
else went automatically**. Both halves are wrong in the same way, and the way is
not that the list was too short.

A structure whose depositor called a nucleotide `LIG` went through
automatically. A structure whose depositor called something else `ADP` was
refused. A phosphosugar nobody had thought of went through automatically. The
property that actually decides whether AM1-BCC is appropriate — the net formal
charge, whether the bond orders are known, whether the elements are covered — was
never consulted, and none of it is visible in a residue name.

The same shape appeared elsewhere. `structure/components.py` inferred a
component's role partly from canonical name sets. The Inspector's
`classify_residue` keys on name and `hetero`. And `hetero` is not evidence
either: `tleap`'s `savePdb` writes every atom as `ATOM` — measured, 148 `ATOM`
and zero `HETATM` for two ligands — so a classifier reading that column gets
`unknown_nonpolymer` for the whole heteroatom content of a system.

TITAN is a tool for molecular systems, not for the ones it was developed
against. The difference between those two things is only ever visible in code.

## Decision

**A new package, `parameterize/`, in which no decision reads a residue name.**

The evidence a decision may use is the bond graph, the elements, the bond
orders, the formal charges, the covalent attachment, the metal coordination, the
prior role from lineage, and what the user declared. `graph.py` holds the graph;
everything above it is a function of the graph.

**Fifteen categories, with competing candidates kept.** A classification carries
the winning category, its confidence, the evidence for it, *and every other
category that fitted*. Two near-equal candidates is a fact the user needs —
`ligand` at 60% against `lipid` at 60% is a question, not an answer — and
collapsing it to one is how a glycan quietly becomes a GAFF ligand. Evidence is
weighted, and the best single piece decides rather than the sum, so three weak
signals cannot outvote one authoritative one.

**Bond orders are never invented from distance.** A geometry-derived graph
carries `order=None` on every edge and `BondEvidence.GEOMETRY`, and the router
refuses every route that needs orders. This is the whole point of the package:
antechamber accepts a PDB, guesses the orders, and produces a complete-looking
parameter set for a molecule with sp-hybridised carbons and no hydrogens,
reporting nothing.

**Equivalence is a verified atom correspondence, never a shared name.** Two
occurrences share parameters when `ChemicalIdentity.key` matches — graph,
charges, protonation, net charge, multiplicity, force field, atom typing, charge
method — *and* an explicit atom-by-atom mapping exists. The hash says "these look
the same"; the mapping says "here is which atom is which", and what gets shared
is per-atom. A graph with unknown orders is never reusable: it describes a
skeleton shared by every tautomer.

**Nine routes, five of which can only block.** Blocking is a result:

| route | decided by |
| --- | --- |
| polymer template | every residue matched a force field template |
| library component | identity matched a unit the installation ships |
| organic ligand | free, carbon-bearing, orders known, hydrogens present, elements covered |
| monoatomic ion | one atom, uncoordinated, in the ion library |
| metal centre | contains a metal in a larger component, or coordinated — **blocked** |
| covalent component | bonded into the polymer — **blocked**, never fragmented |
| carbohydrate | a pyranose/furanose ring signature |
| lipid | a long unbranched aliphatic chain |
| unidentified | nothing said what it is — **blocked** |

**Libraries come from the installation, not from this repository.** `libraries.py`
reads `dat/leap/lib/*.lib` and builds an index: measured on MD toolkit 25, 77
libraries and 424 units — 109 protein, 202 nucleic acid, 67 ion, 32 solvent, 16
lipid, 5 carbohydrate. That is versioned by the installation and changes between
releases. A name match against it is a *candidate*; the chemistry then confirms
or rejects it.

**Nothing is defaulted silently.** `ProjectForceFieldContext` starts empty and
`propose_context` fills only the fields the system needs, every one marked
`confirmed=False` with a reason. A category whose field is unset blocks.

## Consequences

Four defects surfaced while running this against real files, and each one is a
rule now:

**A metal contact is not a covalent bond.** A Mg²⁺ sits 1.9–2.1 Å from the
phosphate oxygens it coordinates, inside the covalent cutoff for Mg–O.
Proposing a bond there fused the metal and the nucleotide into one component,
which then classified as neither. Metal contacts are recorded separately by
`metal_coordination` and are what distinguishes a free ion from a coordinated
centre.

**A component is a connected set of residues, not of atoms.** Once metal
contacts stopped being bonds, four oxygens coordinating a zinc had no bonds at
all and became four single-atom components, each classified as a monoatomic ion.
Fragmentation happens at residue level.

**A library match on a multi-residue fragment is not a match.** A fragment
containing a residue named for a metal matched `atomic_ions.lib` at weight 0.95
and a 27-atom nucleotide came back classified as a monoatomic ion. A library
candidate is only consulted for a single-residue component and is checked
against the unit's own composition.

**A library unit describes the *free* species.** Zinc has ion parameters, and a
zinc holding four oxygens in its first shell is not the thing those parameters
describe. A coordinated metal rejects the ion-library match and blocks with
`PARAMETERIZATION.SPECIALIZED_METAL_MODEL_REQUIRED`.

Two smaller ones: a single atom now reports `has_bond_orders=True` — it has no
bonds to be uncertain about, and returning False stopped four identical
potassiums ever merging — and the parameter cache key excludes `component_id`,
which it originally included, making every component miss.

### What this costs

`ligands/strategy.py` no longer refuses anything by name. It is a name-level
scan with no chemistry, so it now concludes nothing: everything it does not
recognise as an ion, water, or already-parameterised becomes `needs_decision`.
That is strictly more conservative than before — nothing is automatically
parameterised that was not already — and it means the CLI's `build` path asks
about more things than it used to.

`Parameterize` now depends on `Prepare`. It consumes the prepared structure,
because the protonation states, the renumbering and the resolved alternate
locations are all things it has to see and all of them are decided by Prepare.
`current_inputs("parameterize")` used to hash the *raw* structure, which it does
not read.

### Limitations, stated

The motif recognisers are conservative and say so. `_looks_like_sugar_ring`
recognises the classic pyranose and furanose and will not recognise an
open-chain or heavily derivatised sugar. `_looks_like_lipid_tail` needs eight
unbranched aliphatic carbons. A negative from either is "no signature found",
not "not a carbohydrate" — which is why the residual `ligand` classification is
weighted below every motif and why competing candidates are shown.

The graph hash rests on Weisfeiler–Lehman refinement, which is an invariant
rather than a proof of isomorphism; regular graphs are the classic
counterexample. The gap is closed by requiring an explicit atom correspondence
before anything is shared, so a collision produces a refused match rather than a
silently wrong one.

SMILES and mmCIF chemical component dictionaries are recognised as chemistry
sources and are not read yet; `read_chemistry_file` refuses them by name rather
than falling through to a lossy reader. V3000 molfiles are refused explicitly,
because a V2000 parser applied to one reads the wrong columns without failing.

Covalent components — modified residues, PTMs, covalent inhibitors, crosslinks —
are detected and blocked. Generating parameters for them needs a fragment-and-cap
protocol this build does not have, and fragmenting one automatically would
produce parameters for a molecule that is not in the system.
