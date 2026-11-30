"""Ions and routing — the guard that keeps Mg²⁺ out of antechamber."""

from __future__ import annotations

import pytest

from titan.ligands import IonParameterResolver, classify_residues, plan_routes
from titan.ligands.ions import ion_frcmod_candidates, read_ion_catalog
from titan.ligands.mapping import scan_structure

pytestmark = pytest.mark.toolkit


@pytest.fixture
def resolver(installation):
    return IonParameterResolver(installation.root, installation.capabilities, "tip3p")


def test_ion_catalog_is_read_from_the_installation(installation):
    catalog = read_ion_catalog(installation.root)
    assert len(catalog) > 30

    magnesium = catalog["MG"]
    assert magnesium.element == "Mg"
    assert magnesium.formal_charge == 2
    assert magnesium.valence_class == "divalent"

    potassium = catalog["K"]
    assert potassium.formal_charge == 1
    assert potassium.valence_class == "monovalent"


def test_ligands_are_not_mistaken_for_ions(resolver):
    assert resolver.is_ion("MG")
    assert resolver.is_ion("K")
    assert not resolver.is_ion("ADP")
    assert not resolver.is_ion("PEP")


def test_classification_separates_ions_from_everything_else(resolver):
    ions, others = classify_residues(["ADP", "MG", "PEP", "K", "HOH"], resolver)
    assert ions == ["MG", "K"]
    assert others == ["ADP", "PEP", "HOH"]


def test_magnesium_never_routes_to_automatic_parameterisation(installation, fixtures):
    resolver = IonParameterResolver(installation.root, installation.capabilities, "tip3p")
    plan = plan_routes(scan_structure(fixtures / "ligands_only.pdb"), resolver)

    magnesium = next(d for d in plan.decisions if d.residue_name == "MG")
    assert magnesium.kind == "ion"

    assert not [d for d in plan.decisions if d.kind == "gaff2_automatic" and
                d.residue_name in ("MG", "K")]


def test_anything_without_parameters_requires_a_decision(installation, fixtures):
    """A name-level scan may never conclude that automatic parameterisation is
    safe, whatever the residue is called.

    This used to assert `ROUTE.CURATION_PREFERRED` for two named cofactors, held
    back by a hardcoded set of two dozen residue names while everything else
    went through automatically. Both halves were wrong: a structure using a
    different name for one of those molecules went automatically, and a molecule
    genuinely unsuitable for AM1-BCC went through because nobody had listed it.

    The scan has no chemistry — no bond orders, no formal charges — so it now
    concludes nothing. Everything it does not recognise needs a decision, and
    the decision is made in `parameterize/router.py` where the graph is.
    """
    resolver = IonParameterResolver(installation.root, installation.capabilities, "tip3p")
    plan = plan_routes(scan_structure(fixtures / "ligands_only.pdb"), resolver)

    undecided = [d for d in plan.decisions if d.kind == "needs_decision"]
    assert undecided, "everything was routed without a decision"
    for decision in undecided:
        assert any(x.code == "ROUTE.NO_PARAMETERS" for x in decision.diagnostics)
    assert not plan.ready

    # And nothing is ever routed to automatic parameterisation from here.
    assert not [d for d in plan.decisions if d.kind == "gaff2_automatic"]


def test_supplying_parameters_unblocks_the_route(installation, fixtures):
    resolver = IonParameterResolver(installation.root, installation.capabilities, "tip3p")
    plan = plan_routes(
        scan_structure(fixtures / "ligands_only.pdb"),
        resolver,
        available_parameter_sets={"ADP": "param-0001", "PEP": "param-0002"},
    )
    assert plan.ready
    adp = next(d for d in plan.decisions if d.residue_name == "ADP")
    assert adp.kind == "preparameterized"
    assert adp.parameter_set_id == "param-0001"


def test_ion_set_naming_family_follows_the_water_model():
    assert ion_frcmod_candidates("tip3p", "iod") == [
        "frcmod.ions234lm_iod_tip3p",
        "frcmod.ions1lm_iod_tip3p",
    ]
    assert ion_frcmod_candidates("opc", "iod") == ["frcmod.ionslm_iod_opc"]


def test_default_tuning_needs_no_extra_frcmod(resolver):
    resolution = resolver.resolve(["MG", "K"])
    assert resolution.extra_frcmod == []
    assert resolution.covered_by_water_leaprc


def test_chosen_tuning_resolves_to_a_real_file(resolver):
    resolution = resolver.resolve(["MG"], tuning="iod", tuning_was_chosen=True)
    assert resolution.extra_frcmod == ["frcmod.ions234lm_iod_tip3p"]
    assert not resolution.covered_by_water_leaprc
    assert any(d.code == "ION.TUNING_SELECTED" for d in resolution.diagnostics)


def test_multivalent_ions_carry_a_model_caveat(resolver):
    resolution = resolver.resolve(["MG"])
    caveat = next(d for d in resolution.diagnostics if d.code == "ION.NONBONDED_MODEL")
    assert "Mg+2" in caveat.title
    assert "MCPB" in (caveat.hint or "")


def test_unrecognised_ion_is_an_error(resolver):
    resolution = resolver.resolve(["MG", "XYZ"])
    assert resolution.unrecognised == ["XYZ"]
    assert any(d.code == "ION.UNRECOGNISED" and d.blocking for d in resolution.diagnostics)
