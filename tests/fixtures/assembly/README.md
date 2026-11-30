# Known-invalid assembly

`<PfPK2 tetramer project>/estruturas_iniciais/tetraholo_noconect.pdb` (found under `~/Documents/Pfpk2/` by its `*tetra` folder name)

**Not a happy path.** This tetramer's subunits interpenetrate: 746 heavy–heavy
overlaps, worst pair 0.21 Å, caused by a correct D2 operator set applied to a
subunit placed 34.2 Å from the axis intersection instead of ~54.5 Å.

Use it only as a negative fixture: it must produce a blocking diagnostic and
must not be repaired automatically. ADR 0018.

Expected, and asserted in `tests/test_overlaps.py` and `tests/test_assembly.py`:

    heavy–heavy overlaps          746 (solute subset) / 754 (with ions+HOH)
    bb–bb / bb–sc / sc–sc         100 / 367 / 287
    closest atom to a 2-fold      0.30 Å  (ARG 496 CZ)
    subunit centroid radius       34.2 Å
    D2 angles                     179.998 / 179.987 / 179.999
