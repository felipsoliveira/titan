"""AlphaFold DB fetch by UniProt accession: offline synthetic fixtures, same rules as the RCSB fetch.

The model is a prediction, not an observation. The provenance says so (`coordinate_set`), and the
download is held to the same limits: fixed HTTPS hosts, bounded bytes, an mmCIF whose entry id is
the one the API named, atomic cache publication, a corrupt cache is never overwritten.
"""
import asyncio
import hashlib
import importlib
import io
import json
from urllib.error import HTTPError

import pytest

ENTRY = "AF-P69905-F1"
CIF = f'''data_{ENTRY}
_entry.id {ENTRY}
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
ATOM 1 N N . ALA A 1 1 ? 0 0 0 1 98.1 1 A 1
ATOM 2 C CA . ALA A 1 1 ? 1.4 0 0 1 97.9 1 A 1
#
'''.encode()

API_URL = "https://alphafold.ebi.ac.uk/api/prediction/P69905"
CIF_URL = f"https://alphafold.ebi.ac.uk/files/{ENTRY}-model_v6.cif"


def api_reply(cif_url=CIF_URL, entry=ENTRY):
    return json.dumps([{
        "modelEntityId": entry, "uniprotAccession": "P69905", "latestVersion": 6, "cifUrl": cif_url,
        "uniprotDescription": "Hemoglobin subunit alpha", "organismScientificName": "Homo sapiens",
        "gene": "HBA1", "globalMetricValue": 98.06,
    }]).encode()


class Reply(io.BytesIO):
    def __init__(self, data, url, content_type="application/octet-stream"):
        super().__init__(data)
        self.headers = {"Content-Type": content_type}
        self.status = 200
        self._url = url

    def geturl(self):
        return self._url


def module():
    return importlib.import_module("titan.structure.fetch")


AGENTS = []


def remote(routes, calls=None):
    def opener(request, timeout):
        AGENTS.append(request.get_header("User-agent"))
        if calls is not None:
            calls.append(request.full_url)
        if request.full_url not in routes:
            raise HTTPError(request.full_url, 404, "not found", {}, None)
        data, ctype = routes[request.full_url]
        return Reply(data, request.full_url, ctype)
    return opener


ROUTES = {API_URL: (api_reply(), "application/json"), CIF_URL: (CIF, "application/octet-stream")}


def test_download_records_what_this_is_and_reuses_the_cache(tmp_path, monkeypatch):
    m = module()
    calls = []
    monkeypatch.setattr(m, "urlopen", remote(ROUTES, calls))
    result = m.fetch_alphafold("p69905", cache_root=tmp_path)
    assert result.path.read_bytes() == CIF
    p = result.provenance
    assert p["provider"] == "AlphaFold DB" and p["accession"] == "P69905" and p["pdb_id"] == ENTRY
    assert p["coordinate_set"] == "predicted_model"                  # not "deposited_asymmetric_unit"
    assert p["sha256"] == hashlib.sha256(CIF).hexdigest() and p["url"] == CIF_URL
    assert p["description"] == "Hemoglobin subunit alpha" and p["organism"] == "Homo sapiens"
    assert p["mean_plddt"] == 98.06 and p["model_version"] == 6
    assert not result.cache_hit
    again = m.fetch_alphafold("P69905", cache_root=tmp_path)
    assert again.cache_hit and again.provenance == p
    assert calls == [API_URL, CIF_URL]                                # the second call touched no network
    assert not list(tmp_path.glob(".fetch-*"))


@pytest.mark.parametrize("bad", ["", "1crn", "P6990", "p69905 ", " P69905", "../P69905", "P69905.cif", "ZZZZZZZ", None, 12345])
def test_bad_accession_never_touches_network_or_disk(bad, tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "urlopen", lambda *a, **k: pytest.fail("network reached"))
    with pytest.raises(ValueError, match="UniProt accession"):
        m.fetch_alphafold(bad, cache_root=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("accession", ["P69905", "Q8N158", "A0A024R161", "O43521", "P0DTD1"])
def test_real_accession_shapes_are_accepted(accession):
    assert module().validate_uniprot_accession(accession) == accession


def test_a_cif_url_on_another_host_is_refused(tmp_path, monkeypatch):
    m = module()
    routes = {API_URL: (api_reply("https://evil.example/AF-P69905-F1-model_v6.cif"), "application/json")}
    monkeypatch.setattr(m, "urlopen", remote(routes))
    with pytest.raises(ValueError, match="host"):
        m.fetch_alphafold("P69905", cache_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_entry_id_must_be_the_one_the_api_named(tmp_path, monkeypatch):
    m = module()
    wrong = CIF.replace(f"_entry.id {ENTRY}".encode(), b"_entry.id AF-Q00000-F1")
    monkeypatch.setattr(m, "urlopen", remote({API_URL: ROUTES[API_URL], CIF_URL: (wrong, "application/octet-stream")}))
    with pytest.raises(ValueError, match="identifier"):
        m.fetch_alphafold("P69905", cache_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_unknown_accession_says_so(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "urlopen", remote({}))
    with pytest.raises(ValueError, match="not .*AlphaFold"):
        m.fetch_alphafold("Q8N158", cache_root=tmp_path)
    assert not list(tmp_path.iterdir())


def test_corrupt_cache_is_not_overwritten(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "urlopen", remote(ROUTES))
    result = m.fetch_alphafold("P69905", cache_root=tmp_path)
    result.path.write_bytes(b"original must not be overwritten")
    with pytest.raises(ValueError, match="cache"):
        m.fetch_alphafold("P69905", cache_root=tmp_path)
    assert result.path.read_bytes() == b"original must not be overwritten"


def test_a_pdb_code_and_an_accession_never_collide():
    m = module()
    assert m.is_uniprot_accession("P69905") and not m.is_uniprot_accession("1crn") and not m.is_uniprot_accession("4hhb")


def test_sidecar_fetch_routes_an_accession_to_alphafold(tmp_path, monkeypatch):
    from titan.session.sidecar import Sidecar
    from titan.session.protocol import Request
    m = module()
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(m, "urlopen", remote(ROUTES))
    sidecar = Sidecar(emit=lambda line: None)
    response = asyncio.run(sidecar.handle(Request(id="af-1", method="workspace.fetch", params={"pdb_id": "P69905"})))
    assert response.ok, response.error
    result = response.result
    assert result["geometry"]["atom_count"] == 2
    assert result["pdb_id"] == ENTRY and result["provenance"]["coordinate_set"] == "predicted_model"


def test_requests_identify_the_app_with_a_contact_url(tmp_path, monkeypatch):
    """EBI's firewall answers a bare `TITAN/1.0` with 403 and a descriptive agent with 200; being polite is also required."""
    m = module()
    AGENTS.clear()
    monkeypatch.setattr(m, "urlopen", remote(ROUTES))
    m.fetch_alphafold("P69905", cache_root=tmp_path)
    assert len(AGENTS) == 2 and all("github.com/felipsoliveira/titan" in a for a in AGENTS), AGENTS
