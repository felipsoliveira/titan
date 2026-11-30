"""RCSB fetch: synthetic offline fixtures; opt-in real network smoke test."""
import hashlib
import importlib
import io
import json
from http.client import IncompleteRead
from urllib.error import HTTPError, URLError
import os

import pytest

# Deliberately synthetic two-atom mmCIF for offline transport/parser testing.
CIF = b'''data_1CRN
_entry.id 1CRN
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
ATOM 1 N N . ALA A 1 1 ? 0 0 0 1 10 1 A 1
ATOM 2 C CA . ALA A 1 1 ? 1.4 0 0 1 10 1 A 1
#
'''


class Reply(io.BytesIO):
    def __init__(self, data=CIF, headers=None):
        super().__init__(data)
        self.headers = headers or {"Content-Type": "chemical/x-mmcif"}
        self.status = 200

    def geturl(self):
        return "https://files.rcsb.org/download/1CRN.cif"


def fetch_module():
    return importlib.import_module("titan.structure.fetch")


def test_download_preserves_bytes_provenance_and_reuses_atomic_cache(tmp_path, monkeypatch):
    import titan.structure as structure
    assert hasattr(structure, "fetch_structure"), "structure.fetch_structure must exist"
    module = fetch_module()
    calls = []

    def remote(request, timeout):
        calls.append((request.full_url, timeout))
        return Reply()

    monkeypatch.setattr(module, "urlopen", remote)
    result = structure.fetch_structure("1crn", cache_root=tmp_path)
    assert result.path.read_bytes() == CIF
    assert result.provenance["pdb_id"] == "1CRN"
    assert result.provenance["sha256"] == hashlib.sha256(CIF).hexdigest()
    assert result.provenance["retrieved_at"].endswith("+00:00")
    assert result.provenance["coordinate_set"] == "deposited_asymmetric_unit"
    assert json.loads(result.path.with_suffix(".provenance.json").read_text()) == result.provenance
    assert not result.cache_hit
    cached = structure.fetch_structure("1CRN", cache_root=tmp_path)
    assert cached.cache_hit
    assert cached.provenance == result.provenance
    assert len(calls) == 1
    assert calls[0][0] == "https://files.rcsb.org/download/1CRN.cif"
    assert not list(tmp_path.glob(".fetch-*"))


@pytest.mark.parametrize("bad", ["", "../1crn", "1crn.cif", "https://rcsb.org/1crn", " 1crn", "1crn ", "0abc", "abcd", "１crn", None, 1234])
def test_invalid_identifier_never_touches_network_or_disk(bad, tmp_path, monkeypatch):
    module = fetch_module()
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: pytest.fail("network reached"))
    with pytest.raises(ValueError, match="PDB identifier"):
        module.fetch_structure(bad, cache_root=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("data,headers", [
    (b"<html>not a structure</html>", {}),
    (CIF, {"Content-Type": "text/html"}),
    (b"data_1CRN\n_entry.id 1CRN\n", {}),
    (CIF.replace(b"1.4 0 0", b"nan 0 0"), {}),
    (CIF.replace(b"_entry.id 1CRN", b"_entry.id 2CRN"), {}),
])
def test_rejects_invalid_structures_without_publishing(data, headers, tmp_path, monkeypatch):
    module = fetch_module()
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: Reply(data, headers))
    with pytest.raises(ValueError, match="mmCIF|coordinates|identifier"):
        module.fetch_structure("1crn", cache_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_oversized_download_is_bounded_and_discarded(tmp_path, monkeypatch):
    module = fetch_module()
    monkeypatch.setattr(module, "MAX_DOWNLOAD_BYTES", 100, raising=False)
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: Reply())
    with pytest.raises(ValueError, match="limit"):
        module.fetch_structure("1crn", cache_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_corrupt_cache_is_not_overwritten(tmp_path, monkeypatch):
    module = fetch_module()
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: Reply())
    result = module.fetch_structure("1crn", cache_root=tmp_path)
    result.path.write_bytes(b"original must not be overwritten")
    with pytest.raises(ValueError, match="cache"):
        module.fetch_structure("1crn", cache_root=tmp_path)
    assert result.path.read_bytes() == b"original must not be overwritten"


@pytest.mark.parametrize("with_project", [False, True])
def test_sidecar_fetch_opens_geometry_and_updates_project(tmp_path, monkeypatch, with_project):
    import asyncio
    from titan.session.sidecar import Sidecar
    from titan.session.protocol import Request
    from titan.session.project import Project
    module = fetch_module()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: Reply())
    sidecar = Sidecar(emit=lambda line: None)
    if with_project:
        sidecar.project = Project.create(tmp_path / "project", "Fetch test")
    response = asyncio.run(sidecar.handle(Request(id="fetch-1", method="workspace.fetch", params={"pdb_id": "1crn"})))
    assert response.ok, response.error
    result = response.result
    assert result["geometry"]["atom_count"] == 2
    assert result["pdb_id"] == "1CRN"
    assert result["timing"]["fetch_ms"] >= 0
    assert result["timing"]["total_ms"] >= result["timing"]["fetch_ms"]
    assert sidecar._workspace_service is not None
    assert result["path"].endswith("1CRN.cif")
    if with_project:
        reopened = Project.open(tmp_path / "project")
        assert str(reopened.structure_path) == result["path"]
        assert result["project"]["structure_path"] == result["path"]
    original = sidecar._workspace_service
    failed = asyncio.run(sidecar.handle(Request(id="fetch-2", method="workspace.fetch", params={"pdb_id": "../oops"})))
    assert not failed.ok
    assert failed.error_code == "InvalidPdbId"
    assert sidecar._workspace_service is original
    # Assemblies are supported now (tests/test_biounit_fetch.py); a nonsense assembly number is still refused.
    assembly = asyncio.run(sidecar.handle(Request(id="fetch-3", method="workspace.fetch", params={"pdb_id": "1crn", "assembly": 0})))
    assert not assembly.ok
    assert "assembly" in assembly.error.lower()


@pytest.mark.parametrize("error,expected", [
    (TimeoutError("slow"), "FetchTimeout"),
    (URLError("offline"), "StructureFetchError"),
    (HTTPError("https://files.rcsb.org/download/1CRN.cif", 404, "missing", {}, None), "StructureFetchError"),
    (IncompleteRead(b"data_", 100), "StructureFetchError"),
    (ConnectionResetError("reset"), "StructureFetchError"),
])
def test_network_errors_are_actionable_and_leave_no_cache(tmp_path, monkeypatch, error, expected):
    module = fetch_module()
    def remote(*args, **kwargs):
        raise error
    monkeypatch.setattr(module, "urlopen", remote)
    with pytest.raises(getattr(module, expected)):
        module.fetch_structure("1crn", cache_root=tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(__import__("os").environ.get("TITAN_TEST_RCSB_NETWORK") != "1", reason="explicit opt-in real RCSB download")
def test_real_rcsb_download_parse_geometry(tmp_path, monkeypatch):
    import asyncio
    from titan.session.sidecar import Sidecar
    from titan.session.protocol import Request
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    sidecar = Sidecar(emit=lambda line: None)
    response = asyncio.run(sidecar.handle(Request(id="real-fetch", method="workspace.fetch", params={"pdb_id": "1crn"})))
    assert response.ok, response.error
    result = response.result
    assert result["geometry"]["atom_count"] == 327
    from pathlib import Path
    assert hashlib.sha256(Path(result["path"]).read_bytes()).hexdigest() == result["provenance"]["sha256"]
    print(json.dumps({k: result[k] for k in ("path", "pdb_id", "timing", "provenance", "cache_hit")}, indent=2))
