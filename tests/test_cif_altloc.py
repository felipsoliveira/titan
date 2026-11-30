"""An mmCIF atom with no alternate location must read as *no* alternate location.

gemmi reports "no altloc" as the NUL character, and NUL is truthy and survives `str.strip()`. It used to reach
the snapshot as a one-character alternate-location code, so every structure fetched from RCSB (which is mmCIF)
claimed an alternate location called "\\x00": a phantom entry in the residue panel, a note on every atom
saying it "is alternate location \\x00", and an altloc finding that had nothing to find.
"""
from __future__ import annotations

from titan.structure.snapshot import read_snapshot
from titan.workspace.geometry import build_geometry

CIF = """data_t
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 ? 0.000 0.000 0.000 1.00 10.0 1 A 1
ATOM 2 C CA . ALA A 1 1 ? 1.450 0.000 0.000 1.00 10.0 1 A 1
ATOM 3 C C . ALA A 1 1 ? 2.000 1.400 0.000 1.00 10.0 1 A 1
ATOM 4 O O . ALA A 1 1 ? 1.300 2.400 0.000 1.00 10.0 1 A 1
ATOM 5 N N . GLY A 1 2 ? 3.300 1.400 0.000 1.00 10.0 2 A 1
ATOM 6 C CA . GLY A 1 2 ? 4.000 2.700 0.000 1.00 10.0 2 A 1
"""

CIF_WITH_ALTLOC = CIF.replace(
    "ATOM 2 C CA . ALA", "ATOM 2 C CA A ALA").replace(
    "ATOM 3 C C . ALA", "ATOM 3 C C B ALA")


def test_no_altloc_in_a_cif_is_no_altloc(tmp_path):
    path = tmp_path / "plain.cif"
    path.write_text(CIF)
    snapshot = read_snapshot(path)
    assert snapshot.source_format == "mmcif"
    assert all(atom.altloc == "" for residue in snapshot.residues for atom in residue.atoms)
    assert all(not residue.altlocs and not residue.has_altloc for residue in snapshot.residues)


def test_the_geometry_has_no_phantom_altloc_code(tmp_path):
    path = tmp_path / "plain.cif"
    path.write_text(CIF)
    payload = build_geometry(read_snapshot(path))
    assert payload.altlocs == [""]


def test_a_real_altloc_in_a_cif_is_still_read(tmp_path):
    path = tmp_path / "alt.cif"
    path.write_text(CIF_WITH_ALTLOC)
    snapshot = read_snapshot(path)
    first = snapshot.residues[0]
    assert first.altlocs == ["A", "B"]
