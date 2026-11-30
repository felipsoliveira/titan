"""The compiler and renderer are pure functions; they are tested without MD toolkit."""

from __future__ import annotations

import pytest

from titan.domain.system import (
    ForceFieldSelection,
    IonizationSpec,
    SolvationSpec,
    SystemRecipe,
    check_compatibility,
)
from titan.environment.discovery import Capabilities, ForceFieldEntry
from titan.tleap import BuildInputs, LigandInput, compile_program, render
from titan.tleap.compiler import compile_probe_program
from titan.tleap.ir import LoadMol2, LoadPdb, Solvate, SourceLeaprc


def make_recipe(**overrides) -> SystemRecipe:
    base = dict(
        structure_revision_id="structure-0001",
        force_fields=ForceFieldSelection(small_molecule=None),
        solvation=SolvationSpec(),
        ionization=IonizationSpec(),
    )
    base.update(overrides)
    return SystemRecipe(**base)


def test_rendering_is_deterministic():
    recipe = make_recipe()
    inputs = BuildInputs(structure_pdb="protein.pdb")
    first = render(compile_program(recipe, inputs))
    second = render(compile_program(recipe, inputs))
    assert first == second


def test_force_fields_are_sourced_before_units():
    program = compile_program(make_recipe(), BuildInputs(structure_pdb="protein.pdb"))
    ordered = program.ordered()
    last_source = max(i for i, c in enumerate(ordered) if isinstance(c, SourceLeaprc))
    first_unit = min(i for i, c in enumerate(ordered) if isinstance(c, LoadPdb))
    assert last_source < first_unit


def test_ligand_parameters_load_before_the_structure():
    inputs = BuildInputs(
        structure_pdb="protein.pdb",
        ligands=[LigandInput(residue_name="ADP", mol2_path="ADP.mol2", frcmod_path="ADP.frcmod")],
    )
    ordered = compile_program(make_recipe(), inputs).ordered()
    mol2_index = next(i for i, c in enumerate(ordered) if isinstance(c, LoadMol2))
    pdb_index = next(i for i, c in enumerate(ordered) if isinstance(c, LoadPdb))
    assert mol2_index < pdb_index


def test_solvent_box_follows_the_water_model():
    recipe = make_recipe(force_fields=ForceFieldSelection(water="leaprc.water.tip3p"))
    program = compile_program(recipe, BuildInputs(structure_pdb="p.pdb"))
    solvate = next(c for c in program.ordered() if isinstance(c, Solvate))
    assert solvate.solvent_box == "TIP3PBOX"
    assert solvate.to_tleap().startswith("solvateOct")


def test_cubic_shape_uses_solvate_box():
    recipe = make_recipe(solvation=SolvationSpec(shape="cubic"))
    program = compile_program(recipe, BuildInputs(structure_pdb="p.pdb"))
    solvate = next(c for c in program.ordered() if isinstance(c, Solvate))
    assert solvate.to_tleap().startswith("solvateBox")


def test_salt_is_omitted_until_the_probe_resolves_a_count():
    recipe = make_recipe(ionization=IonizationSpec(salt_concentration_molar=0.15))
    text = render(compile_program(recipe, BuildInputs(structure_pdb="p.pdb")))
    assert "Na+ 0" in text
    assert "Na+ 10" not in text

    resolved = BuildInputs(structure_pdb="p.pdb", resolved_salt_pairs=10, probe_water_count=3767)
    text = render(compile_program(recipe, resolved))
    assert "addIons mol Na+ 10 Cl- 10" in text


def test_probe_program_writes_no_topology():
    recipe = make_recipe(ionization=IonizationSpec(salt_concentration_molar=0.15))
    text = render(compile_probe_program(recipe, BuildInputs(structure_pdb="p.pdb")))
    assert "saveAmberParm" not in text
    assert "solvateOct" in text


def test_salt_pair_arithmetic():
    ionization = IonizationSpec(salt_concentration_molar=0.15)
    assert ionization.pairs_for(3767) == 10
    assert ionization.pairs_for(0) == 0
    assert IonizationSpec(salt_concentration_molar=0.0).pairs_for(50_000) == 0


def test_program_validation_catches_paths_with_spaces():
    inputs = BuildInputs(structure_pdb="my project/protein.pdb")
    diagnostics = compile_program(make_recipe(), inputs).validate_program()
    assert any(d.code == "TLEAP.PATH_WITH_SPACE" for d in diagnostics)


def test_pb_radii_is_not_mistaken_for_a_unit():
    diagnostics = compile_program(
        make_recipe(), BuildInputs(structure_pdb="p.pdb")
    ).validate_program()
    assert not any(d.code == "TLEAP.UNDEFINED_UNIT" for d in diagnostics)


def test_pb_radii_precedes_save():
    # Compare emitted commands, not raw text: the comments mention saveAmberParm.
    commands = [c.to_tleap() for c in compile_program(
        make_recipe(), BuildInputs(structure_pdb="p.pdb")
    ).ordered()]
    radii = next(i for i, c in enumerate(commands) if c.startswith("set default PBRadii"))
    save = next(i for i, c in enumerate(commands) if c.startswith("saveAmberParm"))
    assert radii < save


# ------------------------------------------------------------- compatibility


def _capabilities(*leaprc: str, boxes: tuple[str, ...] = ("OPCBOX", "TIP3PBOX")) -> Capabilities:
    return Capabilities(
        force_fields=[
            ForceFieldEntry(leaprc=name, label=name, category="other") for name in leaprc
        ],
        solvent_boxes=list(boxes),
    )


def test_missing_leaprc_is_an_error():
    recipe = make_recipe()
    diagnostics = check_compatibility(recipe, _capabilities("leaprc.water.opc"))
    assert any(
        d.code == "RECIPE.LEAPRC_UNAVAILABLE" and "ff19SB" in d.title for d in diagnostics
    )


def test_ff19sb_with_tip3p_warns():
    recipe = make_recipe(
        force_fields=ForceFieldSelection(
            protein="leaprc.protein.ff19SB", water="leaprc.water.tip3p", small_molecule=None
        )
    )
    caps = _capabilities("leaprc.protein.ff19SB", "leaprc.water.tip3p")
    diagnostics = check_compatibility(recipe, caps)
    assert any(d.code == "RECIPE.FF_WATER_MISMATCH" for d in diagnostics)


def test_tight_clearance_warns():
    recipe = make_recipe(solvation=SolvationSpec(clearance_angstrom=6.0))
    caps = _capabilities("leaprc.protein.ff19SB", "leaprc.water.opc")
    assert any(d.code == "RECIPE.SMALL_CLEARANCE" for d in check_compatibility(recipe, caps))


def test_solvation_shape_none_conflicts_with_enabled():
    with pytest.raises(ValueError):
        make_recipe(solvation=SolvationSpec(enabled=True, shape="none"))
