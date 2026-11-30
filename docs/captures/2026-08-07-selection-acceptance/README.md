# The selection grammar, run step for step

Fixture: `tests/fixtures/inspector/small_protein.pdb`. Representation:
ball-and-stick, so every atom the script names is drawn. Camera: yaw 0.000,
pitch 0.200, zoom 1.350 — chosen by search, not by hand, as the first angle at
which all four named atoms are the front-most thing at their own pixel.
Residues: ASN A/8 (8 atoms) and LYS A/21 (9 atoms), thirteen apart in sequence.

```
node tools/probe_selection_script.mjs --geometry <payload.json> --out /tmp/shots
```

Every input goes through `Input.dispatchMouseEvent` and
`Input.dispatchKeyEvent` — the browser's own input pipeline, with its own hit
testing and its own modifier state. Not `element.dispatchEvent`: both defects
this grammar has had were *upstream* of the listener, and a synthesized DOM
event cannot see either.

Atoms are clicked by name. `locateAtom` projects the atom, then refuses the
point unless the id buffer at that pixel is that atom (nothing in front of it)
and `document.elementFromPoint` is the canvas (no panel over it). The first run
failed honestly — the N of ASN A/8 was behind its own CB at that angle, which a
hand could not have clicked either.

## The script, and what happened

| # | Action | Result |
|---|--------|--------|
| — | start | badge `● ATOM`, Atom toggle active |
| 1 | click CA | only CA — panel `CA · ASN 8` |
| 2 | click O | only O — CA gone |
| 3 | Shift+click N | **2 atoms selected** — O and N |
| 4 | Shift+click N again | O alone |
| 5 | Ctrl+click CA | plain click. No promotion, level still ATOM |
| 6 | **Ctrl tap** | badge `● RESIDUE`, Residue toggle active |
| 7 | click CA of ASN A/8 | all 8 atoms |
| 8 | Shift+click LYS A/21 | **2 residues selected**, 17 atoms |
| 9 | Shift+click LYS A/21 again | back to ASN A/8, 8 atoms |
| 10 | **Ctrl tap** | badge `● ATOM`, selection carried, not cleared |
| — | Ctrl+C | level unchanged |
| — | Ctrl held across a click | level unchanged |

20 checks, all green, headed and headless.

## The defect this run found

The grammar was correct throughout. **The panel was not.** Every branch of
`renderSelection` described the *primary* — the atom or residue last clicked —
and nothing else. Shift-click a second residue and it swapped wholesale to the
new one: the viewport outlined both, the panel said `LYS A/21 · 9 atoms`, and
the only honest reading of that is that the first residue was dropped.

The count is the one part of a Shift-click the picture cannot give you, so it
is the part the panel owes the user. A multi-selection now reads
`2 residues selected / LYS A/21 and 1 other residue`, with `ATOMS 17 ·
RESIDUES 2 · CHAIN A`, and the same for atoms. The primary is still named,
because it is the one carrying the strong outline and the identity block below
refers to it.

Guarded by `test_the_acceptance_script_a_user_wrote` and
`test_a_multi_selection_says_how_many_things_are_in_it` in
`tests/test_selection_grammar.py`. The first reads the live DOM, so it fails if
the panel stops saying it whatever the reason.
