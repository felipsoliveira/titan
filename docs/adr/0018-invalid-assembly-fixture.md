# 0018 — PfPK2 `tetramer` is a known-invalid assembly fixture

Status: accepted (investigation closed)
Date: 2026-07-26

## What was established

the PfPK2 tetramer project's `estruturas_iniciais/tetraholo_noconect.pdb` contains a tetramer whose
subunits interpenetrate. The investigation is closed with these conclusions,
each of which was measured rather than inferred:

- **746 heavy–heavy overlaps** are present in that file and are byte-for-byte
  identical through `prep_pdb.py`, `assign_protonation.py` and `tleap`. Reading
  the code agrees with the geometry: `prep_pdb.py` touches no coordinates and
  `assign_protonation.py` has no coordinate operations at all.
- **TITAN did not introduce the defect**, and neither did `reduce`,
  protonation, solvation, periodic imaging, or PDB column parsing. The parser is
  absolved: the 0.206 Å pair was confirmed straight from the raw file text.
- **The symmetry operators are correct.** An exact D2: 179.998°/179.987°/179.999°
  about mutually perpendicular concurrent axes, det +1.000000000, orthogonality
  error ~1e-16, no screw component, subunit fit rmsd 0.0007 Å.
- **The placement is wrong.** The subunit centroid sits 34.2 Å from the axis
  intersection where healthy assemblies of the same protein sit at ~54.5 Å, with
  the same 27.0 Å radius of gyration. ARG 496 CZ is 0.30 Å from a two-fold axis,
  so its own symmetry image is 0.60 Å away — an atom cannot be separated from
  itself by a rotation.
- **The 34 Å radius predates this project.** It is present in the earliest file
  and no script in the tetramer project performs centring, translation, superposition
  or symmetry generation. The producing tool left no script, log, matrix or
  session, and the file declares no `BIOMT`, `MTRIX` or `CRYST1`.
- **Rigid transfer into a clean frame is rejected.** Moving this monomer into the
  `apigenin.pdb` poses raised backbone–backbone overlaps from 100 to 197: the two
  monomer conformations differ by 2.21–2.55 Å, and a reference frame is the
  arrangement its *own* conformations adopted. See `structure/reconstruct.py`.
- **No local frame combines this conformation with a valid placement.** Every
  structure at 0.00 Å monomer rmsd carries ≥690 overlaps; every clean assembly
  differs by ≥2.55 Å.

## Decision

`tetraholo_noconect.pdb` is a **known-invalid assembly fixture**. It is used as a
negative test — a structure that must produce a blocking diagnostic and must not
advance, and must not be repaired automatically — and never as a happy path.

The investigation stops here. Finding the external tool that produced it would
prevent a recurrence in the user's own workflow but changes nothing about
TITAN, which already detects the condition and blocks on it.

## Not repaired, deliberately

No minimisation, no repacking, no D2 idealisation, no radial shift. A clash where
both atoms are restrained cannot be resolved by minimisation, and a clash between
an atom and its own symmetry image cannot be resolved without breaking the
symmetry. Repair is an assembly decision, not a geometry cleanup.

## Artifacts

`/tmp/assembly_candidates/` holds `assembly_supplied_broken.pdb`,
`assembly_reconstructed_empirical.pdb`, `assembly_comparison.json` and a
`REJECTED` note. `Reconstruction.status` is `unaudited | rejected | accepted`
with `promotion_allowed` False unless explicitly accepted; guarded by tests.
