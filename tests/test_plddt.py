"""pLDDT colouring for predicted models.

AlphaFold stores its per-residue confidence (pLDDT, 0-100) in the B-factor column. That makes
`color.bfactor` *wrong* for a model - it paints a gradient between the model's own min and max - and the
convention (AlphaFold DB, Mol*, ChimeraX) is four fixed bands. So:

* `color.plddt` exists in the catalogue, and is available only for a predicted model;
* a predicted model is recognised from the provenance the fetch wrote, or from the AF entry id in the file;
* the bands are fixed numbers, so the same residue is the same colour in every model.
"""
import asyncio
import json

import pytest

from titan.workspace.commands import BY_ID, CATALOGUE, CommandContext, availability

BANDS = [  # (pLDDT, band, rgb) — the AlphaFold DB palette
    (95.0, "very_high", (0, 83, 214)),
    (90.0, "very_high", (0, 83, 214)),
    (89.9, "confident", (101, 203, 243)),
    (70.0, "confident", (101, 203, 243)),
    (69.9, "low", (255, 219, 19)),
    (50.0, "low", (255, 219, 19)),
    (49.9, "very_low", (255, 125, 69)),
    (0.0, "very_low", (255, 125, 69)),
]

AF_CIF_HEAD = "data_AF-P69905-F1\n#\n_entry.id AF-P69905-F1\n#\n"


def test_plddt_is_a_colour_command_of_its_own():
    assert "color.plddt" in BY_ID
    command = BY_ID["color.plddt"]
    assert command.group == "color" and command.mutability == "renderer_only"
    assert "confidence" in command.description.lower()


def test_plddt_needs_a_predicted_model_and_says_why_not():
    context = CommandContext(atom_count=10, has_bfactors=True, is_predicted_model=False)
    verdict = availability(BY_ID["color.plddt"], context)
    assert not verdict.available
    assert "predicted" in verdict.reason.lower() and "AlphaFold" in verdict.reason
    assert availability(BY_ID["color.plddt"], CommandContext(atom_count=10, has_bfactors=True, is_predicted_model=True)).available


def test_bfactor_colouring_says_the_model_has_a_better_command():
    verdict = availability(BY_ID["color.bfactor"], CommandContext(atom_count=10, has_bfactors=True, is_predicted_model=True))
    assert verdict.available                       # still allowed; the description points to the right one
    assert "pLDDT" in BY_ID["color.bfactor"].description or "plddt" in BY_ID["color.plddt"].description.lower()


@pytest.mark.parametrize("value,band,rgb", BANDS)
def test_the_bands_are_the_alphafold_ones(value, band, rgb):
    from titan.workspace.confidence import plddt_band, plddt_rgb
    assert plddt_band(value) == band
    assert plddt_rgb(value) == rgb


def test_out_of_range_confidence_is_refused_not_clamped():
    from titan.workspace.confidence import plddt_band
    for bad in (-0.1, 100.1, float("nan")):
        with pytest.raises(ValueError, match="pLDDT"):
            plddt_band(bad)


def test_summary_counts_residues_by_band():
    from titan.workspace.confidence import summarise
    result = summarise([95, 91, 80, 72, 60, 55, 20, 10, 5])
    assert result["residues"] == 9
    assert result["bands"] == {"very_high": 2, "confident": 2, "low": 2, "very_low": 3}
    assert result["mean"] == pytest.approx(54.2222, abs=1e-3)


def test_summary_of_nothing_is_none_not_zero():
    from titan.workspace.confidence import summarise
    assert summarise([]) is None


def test_recognised_from_the_provenance_the_fetch_wrote(tmp_path):
    from titan.structure.fetch import is_predicted_model
    cif = tmp_path / "AF-P69905-F1.cif"
    cif.write_text("data_x\n")
    cif.with_suffix(".provenance.json").write_text(json.dumps({"coordinate_set": "predicted_model"}))
    assert is_predicted_model(cif)


def test_recognised_from_the_entry_id_when_there_is_no_provenance(tmp_path):
    from titan.structure.fetch import is_predicted_model
    cif = tmp_path / "downloaded-by-hand.cif"
    cif.write_text(AF_CIF_HEAD)
    assert is_predicted_model(cif)


def test_an_experimental_structure_is_not_predicted(tmp_path):
    from titan.structure.fetch import is_predicted_model
    cif = tmp_path / "1CRN.cif"
    cif.write_text("data_1CRN\n#\n_entry.id 1CRN\n#\n")
    cif.with_suffix(".provenance.json").write_text(json.dumps({"coordinate_set": "deposited_asymmetric_unit"}))
    assert not is_predicted_model(cif)
    pdb = tmp_path / "x.pdb"
    pdb.write_text("ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 98.00           N\n")
    assert not is_predicted_model(pdb)             # a high B-factor is not evidence of a prediction


def test_opening_a_model_tells_the_interface(tmp_path, monkeypatch):
    """The open reply carries `model` so the shell can colour by pLDDT and show the legend without guessing."""
    from titan.session.protocol import Request
    from titan.session.sidecar import Sidecar
    from titan.structure import fetch as m
    from test_alphafold_fetch import ROUTES, remote

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(m, "urlopen", remote(ROUTES))
    sidecar = Sidecar(emit=lambda line: None)
    reply = asyncio.run(sidecar.handle(Request(id="1", method="workspace.fetch", params={"pdb_id": "P69905"})))
    assert reply.ok, reply.error
    model = reply.result["model"]
    assert model["predicted"] is True and model["accession"] == "P69905"
    assert model["confidence"]["residues"] == 1 and model["confidence"]["bands"]["very_high"] == 1
    # and the catalogue now offers the colour for this structure
    service = sidecar._workspace()
    service.select("residue", residue_id=service.payload.residues[0].id)
    assert service.command("color.plddt").availability.available


def test_an_experimental_open_has_no_model_block(tmp_path, monkeypatch):
    from titan.session.protocol import Request
    from titan.session.sidecar import Sidecar
    from titan.structure import fetch as m
    from test_structure_fetch import Reply
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setattr(m, "urlopen", lambda *a, **k: Reply())
    sidecar = Sidecar(emit=lambda line: None)
    reply = asyncio.run(sidecar.handle(Request(id="1", method="workspace.fetch", params={"pdb_id": "1crn"})))
    assert reply.ok, reply.error
    model = reply.result["model"]
    assert model["predicted"] is False and "confidence" not in model
    # where the coordinates come from, so the shell can offer the biological assembly
    assert model["source"] == "rcsb" and model["pdb_id"] == "1CRN" and model["assembly"] is None
