"""Ligand Engine — file-level checks, no MD toolkit required.

The fixtures are two real parameter sets for the same two ligands, one sound and
one not, taken from a production PfPK2 project:

    ligands/broken/   antechamber run on a PDB: no hydrogens, sp1 carbons
    ligands/curated/  the corrected set: explicit hydrogens, real bond orders

Both load in tleap without an error. Telling them apart is the point.
"""

from __future__ import annotations

import pytest

from titan.ligands import (
    check_chemistry,
    check_frcmod,
    check_mapping,
    check_residue_name_collisions,
    read_frcmod,
    read_mol2,
    scan_structure,
    summarise,
)


@pytest.fixture
def broken(fixtures):
    return fixtures / "ligands" / "broken"


@pytest.fixture
def curated(fixtures):
    return fixtures / "ligands" / "curated"


def codes(diagnostics) -> set[str]:
    return {d.code for d in diagnostics}


# ------------------------------------------------------------------ mol2 facts


def test_curated_adp_is_chemically_complete(curated):
    facts = summarise(read_mol2(curated / "ADP.mol2"))
    assert facts.residue_name == "ADP"
    assert facts.formula == "C10H12N5O10P2"  # ADP(3-)
    assert facts.hydrogen_count == 12
    assert facts.nearest_integer_charge == -3
    assert facts.fragment_count == 1
    assert set(facts.bond_orders) == {"1", "2", "ar"}


def test_broken_adp_lost_its_hydrogens_and_bond_orders(broken):
    facts = summarise(read_mol2(broken / "ADP.mol2"))
    assert facts.hydrogen_count == 0
    assert facts.formula == "C10N5O10P2"
    assert facts.bond_orders == ["1"]
    assert facts.nearest_integer_charge == -3  # the charge alone looks fine


# ------------------------------------------------------------------- chemistry


@pytest.mark.parametrize("ligand", ["ADP", "PEP"])
def test_broken_sets_are_blocked(broken, ligand):
    found = check_chemistry(read_mol2(broken / f"{ligand}.mol2"), declared_charge=-3)
    assert "LIGAND.NO_HYDROGENS" in codes(found)
    assert any(d.severity == "critical" for d in found)


@pytest.mark.parametrize("ligand", ["ADP", "PEP"])
def test_curated_sets_pass(curated, ligand):
    found = check_chemistry(read_mol2(curated / f"{ligand}.mol2"), declared_charge=-3)
    assert not [d for d in found if d.blocking], [d.title for d in found]


def test_flat_bond_orders_are_reported(broken):
    found = check_chemistry(read_mol2(broken / "ADP.mol2"))
    assert "LIGAND.FLAT_BOND_ORDERS" in codes(found)


def test_sp1_carbon_without_a_triple_bond_is_reported(broken):
    found = check_chemistry(read_mol2(broken / "ADP.mol2"))
    assert "LIGAND.IMPLAUSIBLE_HYBRIDISATION" in codes(found)


def test_connectivity_mismatch_catches_broken_pep(broken):
    """This check catches PEP but not ADP — antechamber typed ADP
    self-consistently for the connectivity it saw. Documented, not aspirational.
    """
    assert "LIGAND.CONNECTIVITY_MISMATCH" in codes(
        check_chemistry(read_mol2(broken / "PEP.mol2"))
    )
    assert "LIGAND.CONNECTIVITY_MISMATCH" not in codes(
        check_chemistry(read_mol2(broken / "ADP.mol2"))
    )


def test_declared_charge_must_agree(curated):
    found = check_chemistry(read_mol2(curated / "ADP.mol2"), declared_charge=-2)
    mismatch = next(d for d in found if d.code == "LIGAND.CHARGE_MISMATCH")
    assert mismatch.severity == "error"


def test_charge_rounding_within_tolerance_is_quiet(curated):
    # The curated ADP sums to -3.002; that is MOL2 rounding, not an error.
    found = check_chemistry(read_mol2(curated / "ADP.mol2"), declared_charge=-3)
    assert "LIGAND.NON_INTEGRAL_CHARGE" not in codes(found)
    assert "LIGAND.CHARGE_ROUNDING" not in codes(found)


# ---------------------------------------------------------------------- frcmod


def test_attn_lines_are_an_error(fixtures):
    frcmod = read_frcmod(fixtures / "ligands" / "with_attn.frcmod")
    assert not frcmod.complete
    assert len(frcmod.needs_revision) == 2

    found = check_frcmod(frcmod)
    revision = next(d for d in found if d.code == "FRCMOD.NEEDS_REVISION")
    assert revision.severity == "error"
    assert revision.blocking


def test_penalty_scores_are_extracted(curated):
    frcmod = read_frcmod(curated / "ADP.frcmod")
    assert frcmod.complete
    assert frcmod.max_penalty is not None and frcmod.max_penalty > 0
    assert "FRCMOD.HIGH_PENALTY" in codes(check_frcmod(frcmod))


def test_empirical_parameters_are_informational(broken):
    found = check_frcmod(read_frcmod(broken / "ADP.frcmod"))
    empirical = next(d for d in found if d.code == "FRCMOD.EMPIRICAL")
    assert empirical.severity == "info"


# --------------------------------------------------------------------- mapping


def test_structure_scan_finds_every_copy(fixtures):
    scan = scan_structure(fixtures / "ligands_only.pdb")
    counts = {name: len(items) for name, items in scan.by_name().items()}
    assert counts == {"ADP": 1, "PEP": 1, "MG": 2, "K": 1}


def test_curated_template_needs_hydrogens_built(fixtures, curated):
    scan = scan_structure(fixtures / "ligands_only.pdb")
    found = check_mapping(
        read_mol2(curated / "ADP.mol2"), scan.by_name()["ADP"], label="ADP"
    )
    build = next(d for d in found if d.code == "MAPPING.HYDROGENS_TO_BUILD")
    assert build.severity == "info"
    assert not [d for d in found if d.blocking]


def test_unknown_atom_names_block(fixtures, curated, tmp_path):
    scan = scan_structure(fixtures / "ligands_only.pdb")
    instance = scan.by_name()["ADP"][0].model_copy()
    instance.atom_names = [*instance.atom_names, "XX9"]
    instance.elements = [*instance.elements, "C"]
    found = check_mapping(read_mol2(curated / "ADP.mol2"), [instance], label="ADP")
    assert "MAPPING.UNKNOWN_ATOMS" in codes(found)


def test_missing_heavy_atoms_block(fixtures, curated):
    scan = scan_structure(fixtures / "ligands_only.pdb")
    instance = scan.by_name()["ADP"][0].model_copy()
    instance.atom_names = instance.atom_names[:-3]
    instance.elements = instance.elements[:-3]
    found = check_mapping(read_mol2(curated / "ADP.mol2"), [instance], label="ADP")
    assert "MAPPING.MISSING_HEAVY_ATOMS" in codes(found)


def test_two_sets_claiming_one_residue_name_collide(broken, curated):
    found = check_residue_name_collisions(
        {"param-0001": read_mol2(broken / "ADP.mol2"),
         "param-0002": read_mol2(curated / "ADP.mol2")}
    )
    collision = next(d for d in found if d.code == "MAPPING.RESIDUE_NAME_COLLISION")
    assert collision.severity == "error"
    assert "ADP" in collision.title


def test_distinct_residue_names_do_not_collide(curated):
    assert not check_residue_name_collisions(
        {"a": read_mol2(curated / "ADP.mol2"), "b": read_mol2(curated / "PEP.mol2")}
    )
