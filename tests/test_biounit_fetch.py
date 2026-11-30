"""Biological assemblies from RCSB (`{ID}-assembly{N}.cif`), next to the deposited asymmetric unit.

An asymmetric unit is what was in the crystal's repeating box; the biological assembly is what the molecule
is in life (a virus capsid is 60 copies of what was deposited, a haemoglobin crystal's box holds half a
tetramer). RCSB generates the assembly file and labels it `XXXX`, so the entry-id check cannot be the
usual one: the URL and the provenance carry the identity instead, and the two kinds never share a cache.
"""
import asyncio
import hashlib
import importlib
import io
import json
from urllib.error import HTTPError

import pytest

HEAD = "_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_symbol\n_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_site.label_asym_id\n_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.pdbx_PDB_ins_code\n_atom_site.Cartn_x\n_atom_site.Cartn_y\n_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.auth_seq_id\n_atom_site.auth_asym_id\n_atom_site.pdbx_PDB_model_num\n"


def cif(entry: str, chains: str) -> bytes:
    rows = []
    n = 0
    for chain in chains:
        for atom, x in (("N", 0.0), ("CA", 1.4)):
            n += 1
            rows.append(f"ATOM {n} {atom[0]} {atom} . ALA {chain} 1 1 ? {x + n} 0 0 1 10 1 {chain} 1")
    return f"data_{entry}\n_entry.id {entry}\nloop_\n{HEAD}" .encode() + "\n".join(rows).encode() + b"\n#\n"


AU = cif("1HHO", "AB")
ASM = cif("XXXX", "ABCD")          # RCSB's placeholder entry id, twice the chains
AU_URL = "https://files.rcsb.org/download/1HHO.cif"
ASM_URL = "https://files.rcsb.org/download/1HHO-assembly1.cif"


class Reply(io.BytesIO):
    def __init__(self, data, url):
        super().__init__(data)
        self.headers = {"Content-Type": "chemical/x-mmcif"}
        self.status = 200
        self._url = url

    def geturl(self):
        return self._url


def module():
    return importlib.import_module("titan.structure.fetch")


def remote(routes, calls=None):
    def opener(request, timeout):
        if calls is not None:
            calls.append(request.full_url)
        if request.full_url not in routes:
            raise HTTPError(request.full_url, 404, "not found", {}, None)
        return Reply(routes[request.full_url], request.full_url)
    return opener


ROUTES = {AU_URL: AU, ASM_URL: ASM}


def test_assembly_is_a_different_file_with_its_own_provenance(tmp_path, monkeypatch):
    m = module()
    calls = []
    monkeypatch.setattr(m, "urlopen", remote(ROUTES, calls))
    result = m.fetch_structure("1hho", assembly=1, cache_root=tmp_path)
    assert result.path.read_bytes() == ASM and result.path.name == "1HHO-assembly1.cif"
    p = result.provenance
    assert p["pdb_id"] == "1HHO" and p["assembly"] == 1 and p["coordinate_set"] == "biological_assembly"
    assert p["url"] == ASM_URL and p["sha256"] == hashlib.sha256(ASM).hexdigest()
    assert json.loads(result.path.with_suffix(".provenance.json").read_text()) == p
    assert calls == [ASM_URL]


def test_the_two_kinds_of_coordinates_never_share_a_cache_entry(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "urlopen", remote(ROUTES))
    au = m.fetch_structure("1hho", cache_root=tmp_path)
    asm = m.fetch_structure("1hho", assembly=1, cache_root=tmp_path)
    assert au.path != asm.path and au.path.read_bytes() == AU and asm.path.read_bytes() == ASM
    assert au.provenance["coordinate_set"] == "deposited_asymmetric_unit" and "assembly" not in au.provenance
    assert sorted(p.name for p in tmp_path.iterdir()) == ["1HHO", "1HHO-assembly1"]


def test_second_request_is_a_cache_hit_without_network(tmp_path, monkeypatch):
    m = module()
    calls = []
    monkeypatch.setattr(m, "urlopen", remote(ROUTES, calls))
    first = m.fetch_structure("1hho", assembly=1, cache_root=tmp_path)
    again = m.fetch_structure("1HHO", assembly=1, cache_root=tmp_path)
    assert not first.cache_hit and again.cache_hit and again.provenance == first.provenance
    assert len(calls) == 1


def test_the_placeholder_entry_id_is_accepted_only_for_assemblies(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "urlopen", remote({AU_URL: ASM}))        # an asymmetric-unit URL answered with an XXXX file
    with pytest.raises(ValueError, match="identifier"):
        m.fetch_structure("1hho", cache_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_an_assembly_with_some_other_entry_id_is_refused(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "urlopen", remote({ASM_URL: cif("2ABC", "AB")}))
    with pytest.raises(ValueError, match="identifier"):
        m.fetch_structure("1hho", assembly=1, cache_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_a_missing_assembly_names_the_assembly(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "urlopen", remote({}))
    with pytest.raises(ValueError, match=r"1HHO.*assembly 3|assembly 3.*1HHO"):
        m.fetch_structure("1hho", assembly=3, cache_root=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("bad", [0, -1, 1000, 1.5, "1", True, None.__class__])
def test_nonsense_assembly_numbers_never_touch_network_or_disk(bad, tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "urlopen", lambda *a, **k: pytest.fail("network reached"))
    with pytest.raises(ValueError, match="assembly"):
        m.fetch_structure("1hho", assembly=bad, cache_root=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_corrupt_assembly_cache_is_not_overwritten(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "urlopen", remote(ROUTES))
    result = m.fetch_structure("1hho", assembly=1, cache_root=tmp_path)
    result.path.write_bytes(b"original must not be overwritten")
    with pytest.raises(ValueError, match="cache"):
        m.fetch_structure("1hho", assembly=1, cache_root=tmp_path)
    assert result.path.read_bytes() == b"original must not be overwritten"


def test_an_au_cache_entry_cannot_masquerade_as_an_assembly(tmp_path, monkeypatch):
    """Copying the AU directory over the assembly one must be caught by the provenance, not trusted."""
    import shutil
    m = module()
    monkeypatch.setattr(m, "urlopen", remote(ROUTES))
    au = m.fetch_structure("1hho", cache_root=tmp_path)
    fake = tmp_path / "1HHO-assembly1"
    shutil.copytree(au.path.parent, fake)
    (fake / "1HHO.cif").rename(fake / "1HHO-assembly1.cif")
    (fake / "1HHO.provenance.json").rename(fake / "1HHO-assembly1.provenance.json")
    with pytest.raises(ValueError, match="cache"):
        m.fetch_structure("1hho", assembly=1, cache_root=tmp_path)


def test_sidecar_opens_the_assembly_and_says_which(tmp_path, monkeypatch):
    from titan.session.protocol import Request
    from titan.session.sidecar import Sidecar
    m = module()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(m, "urlopen", remote(ROUTES))
    sidecar = Sidecar(emit=lambda line: None)
    au = asyncio.run(sidecar.handle(Request(id="1", method="workspace.fetch", params={"pdb_id": "1hho"})))
    asm = asyncio.run(sidecar.handle(Request(id="2", method="workspace.fetch", params={"pdb_id": "1hho", "assembly": 1})))
    assert au.ok and asm.ok, (au.error, asm.error)
    assert au.result["geometry"]["atom_count"] == 4 and asm.result["geometry"]["atom_count"] == 8
    assert asm.result["provenance"]["coordinate_set"] == "biological_assembly" and asm.result["assembly"] == 1
    assert au.result["assembly"] is None
    bad = asyncio.run(sidecar.handle(Request(id="3", method="workspace.fetch", params={"pdb_id": "1hho", "assembly": "x"})))
    assert not bad.ok and "assembly" in bad.error.lower()


def test_assembly_is_not_available_for_predictions(tmp_path, monkeypatch):
    from titan.session.protocol import Request
    from titan.session.sidecar import Sidecar
    sidecar = Sidecar(emit=lambda line: None)
    reply = asyncio.run(sidecar.handle(Request(id="1", method="workspace.fetch", params={"pdb_id": "P69905", "assembly": 1})))
    assert not reply.ok and "assembly" in reply.error.lower() and "AlphaFold" in reply.error


def test_the_open_reply_says_which_coordinates_these_are(tmp_path, monkeypatch):
    from titan.session.protocol import Request
    from titan.session.sidecar import Sidecar
    m = module()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(m, "urlopen", remote(ROUTES))
    sidecar = Sidecar(emit=lambda line: None)
    asm = asyncio.run(sidecar.handle(Request(id="1", method="workspace.fetch", params={"pdb_id": "1hho", "assembly": 1})))
    assert asm.result["model"] == {"predicted": False, "source": "rcsb", "pdb_id": "1HHO", "assembly": 1,
                                   "coordinate_set": "biological_assembly"}
