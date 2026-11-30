# ADR 0007 — Charge and tautomer are different questions with different evidence

Status: accepted
Date: 2026-07-25

## Context

Assigning a histidine means answering two questions that are routinely conflated:

1. **Is the ring charged at this pH?** — HIP, or one of the neutral tautomers.
2. **Which nitrogen carries the proton?** — HID or HIE.

The first is a pKa question. The second is a hydrogen-bond network question.
Neither method can answer the other's question, and a tool that pretends
otherwise gets histidines wrong in a way that never surfaces.

A first attempt here used heavy-atom geometry alone, counting N/O neighbours
within 3.5 Å of ND1 and NE2 and putting the proton where there were more. On the
PfPK2 tetramer it produced HID 24 / HIE 20 against a reference of HID 8 /
HIE 36 — wrong for 16 of 44 residues. The heuristic was also backwards in
principle: a nitrogen facing an *acceptor* should donate, and simply counting
neighbours does not distinguish acceptors from donors.

Both real tools were available on the machine the whole time.

## Decision

Each question is answered by the method suited to it, and the report says which
evidence was used for which:

- **Tautomer** — `reduce -build`, which optimises the hydrogen-bond network and
  tries both ring orientations. High confidence.
- **Charge** — `propka3`, whose predicted pKa is compared against the target pH.
- **Fallback** — heavy-atom geometry, explicitly labelled moderate or low
  confidence, when either tool is unavailable.

Where they disagree, **pKa decides the charge**. On PfPK2 reduce prefers HIP for
four histidines whose predicted pKa is 3.15 — far below pH 7 — and those are
assigned a neutral tautomer with the reasoning stated in the diagnostic. This
reproduces, independently, the judgement the project's hand-written script made
and documented as *"reduce→HIP! → HIE, pKa << 7.2, HIP overruled, crystal-contact
artifact"*.

Result on the acceptance case: **44 of 44 histidines matching the reference**,
derived rather than tabulated.

Two carve-outs:

- **A histidine coordinating a metal is never assigned automatically.** The
  coordinating nitrogen must be deprotonated, and which one that is follows from
  the geometry of the site, not from a general rule. It is escalated for review.
- **Side-chain protonation is a separate policy flag.** `--histidine-policy
  accept` does not silently protonate an aspartate. ASP/GLU/LYS variants are
  proposed only from a pKa prediction — geometry cannot answer that question —
  and accepting them is `--protonation-policy accept`.

## Consequences

The Inspector depends on two external tools it does not ship. Both are optional:
without them it still runs, with the confidence levels dropped and the method
named in every proposal's evidence. `test_without_reduce_the_tautomer_confidence_drops`
and `test_without_pka_no_side_chain_protonation_is_proposed` hold that behaviour
in place.

`reduce` exits **non-zero on success** — observed rc=1 on a completely normal
run. The adapter checks the output, never the exit code. That is the third tool
in this project whose exit status cannot be trusted.

Running both on a 22,000-atom tetramer costs roughly 30 seconds, which is why the
integration suite takes five minutes. Caching keyed on the structure hash is the
obvious optimisation and is not yet done.
