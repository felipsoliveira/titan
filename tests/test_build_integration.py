"""Integration: a real tleap run producing a real, verified topology."""

from __future__ import annotations

import shutil

import pytest

from titan.application import BuildSystemService
from titan.domain.system import (
    ForceFieldSelection,
    IonizationSpec,
    SolvationSpec,
    SystemRecipe,
)
from titan.tleap import BuildInputs

pytestmark = [pytest.mark.toolkit, pytest.mark.slow]


@pytest.fixture
def project(tmp_path, fixtures):
    (tmp_path / "inputs").mkdir()
    shutil.copy2(fixtures / "charged_peptide.pdb", tmp_path / "inputs" / "peptide.pdb")
    return tmp_path


def recipe(**overrides) -> SystemRecipe:
    base = dict(
        structure_revision_id="structure-0001",
        force_fields=ForceFieldSelection(
            protein="leaprc.protein.ff19SB",
            water="leaprc.water.opc",
            small_molecule=None,
        ),
        solvation=SolvationSpec(shape="truncated_octahedron", clearance_angstrom=10.0),
        ionization=IonizationSpec(salt_concentration_molar=0.15),
    )
    base.update(overrides)
    return SystemRecipe(**base)


async def test_solvated_build_produces_a_verified_topology(installation, project):
    service = BuildSystemService(installation, project)
    build = await service.build(
        recipe(),
        BuildInputs(structure_pdb="inputs/peptide.pdb"),
        build_id="build-0001",
    )

    assert build.succeeded, [d.title for d in build.errors]

    topology = build.topology
    assert topology is not None and topology.validated
    assert build.coordinates is not None and build.coordinates.validated

    metrics = build.metrics
    assert metrics.solute_charge == pytest.approx(4.0)
    assert metrics.neutral, f"system is not neutral: {metrics.final_charge}"
    assert metrics.water_count and metrics.water_count > 1000
    assert metrics.box_angles is not None
    assert metrics.box_angles[0] == pytest.approx(109.471, abs=0.01)


async def test_salt_count_matches_the_measured_water_count(installation, project):
    service = BuildSystemService(installation, project)
    build = await service.build(
        recipe(),
        BuildInputs(structure_pdb="inputs/peptide.pdb"),
        build_id="build-0001",
    )
    assert build.succeeded

    # The +4 solute needs 4 Cl- to neutralise; the rest are salt pairs.
    ions = build.metrics.ions_added
    sodium = ions.get("Na+", 0)
    chloride = ions.get("Cl-", 0)
    assert chloride - sodium == 4
    assert sodium == IonizationSpec(salt_concentration_molar=0.15).pairs_for(
        build.metrics.water_count + sodium + chloride
    )


async def test_unavailable_force_field_fails_before_running_tleap(installation, project):
    service = BuildSystemService(installation, project)
    build = await service.build(
        recipe(
            force_fields=ForceFieldSelection(
                protein="leaprc.protein.ff99SB_does_not_exist",
                water="leaprc.water.opc",
                small_molecule=None,
            )
        ),
        BuildInputs(structure_pdb="inputs/peptide.pdb"),
        build_id="build-0002",
    )

    assert build.status == "failed"
    assert any(d.code == "RECIPE.LEAPRC_UNAVAILABLE" for d in build.diagnostics)
    assert build.duration_seconds < 5, "preflight must fail fast, before solvation"
    assert not (project / "builds" / "build-0002").exists()


async def test_missing_input_is_reported_not_crashed(installation, project):
    service = BuildSystemService(installation, project)
    build = await service.build(
        recipe(ionization=IonizationSpec(salt_concentration_molar=0.0)),
        BuildInputs(structure_pdb="inputs/does_not_exist.pdb"),
        build_id="build-0003",
    )
    assert build.status == "failed"
    assert any(d.code == "BUILD.INPUT_MISSING" for d in build.diagnostics)


async def test_vacuum_build_has_no_box(installation, project):
    service = BuildSystemService(installation, project)
    build = await service.build(
        recipe(
            solvation=SolvationSpec(enabled=False, shape="none"),
            ionization=IonizationSpec(neutralize=False),
        ),
        BuildInputs(structure_pdb="inputs/peptide.pdb"),
        build_id="build-0004",
    )
    assert build.succeeded, [d.title for d in build.errors]
    assert not build.metrics.water_count
    assert build.metrics.final_charge == pytest.approx(4.0, abs=1e-3)
