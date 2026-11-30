"""Integration: real antechamber, parmchk2 and tleap runs on real ligands."""

from __future__ import annotations

import shutil

import pytest

from titan.adapters.mdtools.antechamber import ParameterizationRequest
from titan.application import BuildSystemService, LigandService
from titan.domain.system import (
    ForceFieldSelection,
    IonizationSpec,
    SolvationSpec,
    SystemRecipe,
)
from titan.ligands import read_mol2, scan_structure
from titan.tleap import BuildInputs, LigandInput

pytestmark = [pytest.mark.toolkit, pytest.mark.slow]


def vacuum_recipe(**overrides) -> SystemRecipe:
    base = dict(
        structure_revision_id="structure-0001",
        force_fields=ForceFieldSelection(
            protein="leaprc.protein.ff19SB",
            water="leaprc.water.tip3p",
            small_molecule="leaprc.gaff2",
        ),
        solvation=SolvationSpec(enabled=False, shape="none"),
        ionization=IonizationSpec(neutralize=False),
    )
    base.update(overrides)
    return SystemRecipe(**base)


def ligand_inputs(fixtures, directory="curated") -> list[LigandInput]:
    base = fixtures / "ligands" / directory
    return [
        LigandInput(
            residue_name=name,
            mol2_path=str(base / f"{name}.mol2"),
            frcmod_path=str(base / f"{name}.frcmod"),
            label=name,
        )
        for name in ("ADP", "PEP")
    ]


# ------------------------------------------------------- route 1: curated sets


@pytest.mark.parametrize("ligand,charge", [("ADP", -3), ("PEP", -3)])
async def test_curated_ligand_builds_alone(installation, fixtures, tmp_path, ligand, charge):
    base = fixtures / "ligands" / "curated"
    service = LigandService(installation, tmp_path)
    report = await service.validate_existing(
        base / f"{ligand}.mol2",
        base / f"{ligand}.frcmod",
        workdir=tmp_path / "check" / ligand,
        declared_charge=charge,
    )

    assert report.usable, [d.title for d in report.errors]
    check = report.isolated_check
    assert check is not None and check.ok
    assert check.charge_from_topology == pytest.approx(charge, abs=0.01)
    assert not any(d.code == "LEAP.MISSING_BOND_PARAM" for d in report.diagnostics)


async def test_broken_ligand_is_rejected_before_tleap(installation, fixtures, tmp_path):
    base = fixtures / "ligands" / "broken"
    service = LigandService(installation, tmp_path)
    report = await service.validate_existing(
        base / "ADP.mol2",
        base / "ADP.frcmod",
        workdir=tmp_path / "check",
        declared_charge=-3,
        run_isolated_build=False,
    )
    assert not report.usable
    assert any(d.code == "LIGAND.NO_HYDROGENS" for d in report.errors)


async def test_ligand_only_build_has_no_neutrality_noise(installation, fixtures, tmp_path):
    """A lone ADP(3-) is meant to be charged; that is not a finding."""
    base = fixtures / "ligands" / "curated"
    service = LigandService(installation, tmp_path)
    report = await service.validate_existing(
        base / "ADP.mol2",
        base / "ADP.frcmod",
        workdir=tmp_path / "check",
        declared_charge=-3,
    )
    codes = {d.code for d in report.diagnostics}
    assert "LEAP.RESIDUAL_CHARGE" not in codes
    assert "TOPOLOGY.NET_CHARGE" not in codes
    assert "LIGAND.BUILT_ALONE" in codes


# --------------------------------------------------- route 2: automatic GAFF2


async def test_neutral_ligand_parameterises_automatically(installation, fixtures, tmp_path):
    service = LigandService(installation, tmp_path)
    report = await service.parameterize(
        ParameterizationRequest(
            input_path=fixtures / "ligands" / "phenol.sdf",
            residue_name="PHN",
            formal_charge=0,
        ),
        workdir=tmp_path / "phenol",
    )

    assert report.usable, [d.title for d in report.errors]
    assert report.mol2_path is not None and report.mol2_path.is_file()
    assert report.frcmod_path is not None and report.frcmod_path.is_file()

    facts = report.facts
    assert facts is not None
    assert facts.hydrogen_count == 6  # phenol keeps its hydrogens
    assert facts.nearest_integer_charge == 0


async def test_charged_ligand_uses_the_charge_it_was_given(installation, fixtures, tmp_path):
    service = LigandService(installation, tmp_path)
    report = await service.parameterize(
        ParameterizationRequest(
            input_path=fixtures / "ligands" / "acetate.sdf",
            residue_name="ACT",
            formal_charge=-1,
        ),
        workdir=tmp_path / "acetate",
    )
    assert report.usable, [d.title for d in report.errors]
    assert report.facts is not None
    assert report.facts.nearest_integer_charge == -1


def test_formal_charge_is_mandatory(fixtures):
    """The request cannot be constructed without stating the charge."""
    with pytest.raises(Exception):
        ParameterizationRequest(  # type: ignore[call-arg]
            input_path=fixtures / "ligands" / "acetate.sdf",
            residue_name="ACT",
        )


def test_pdb_input_is_flagged_as_lossy(fixtures):
    request = ParameterizationRequest(
        input_path=fixtures / "ligands_only.pdb",
        residue_name="LIG",
        formal_charge=0,
    )
    codes = {d.code for d in request.preflight()}
    assert "ANTECHMD toolkit.LOSSY_INPUT" in codes


def test_highly_charged_species_warns_about_am1bcc(fixtures):
    request = ParameterizationRequest(
        input_path=fixtures / "ligands" / "acetate.sdf",
        residue_name="ADP",
        formal_charge=-3,
    )
    codes = {d.code for d in request.preflight()}
    assert "ANTECHMD toolkit.HIGHLY_CHARGED" in codes


# ------------------------------------------------------------ system assembly


async def test_ligands_and_ions_build_together(installation, fixtures, tmp_path):
    (tmp_path / "inputs").mkdir()
    shutil.copy2(fixtures / "ligands_only.pdb", tmp_path / "inputs" / "system.pdb")

    service = BuildSystemService(installation, tmp_path)
    build = await service.build(
        vacuum_recipe(),
        BuildInputs(
            structure_pdb="inputs/system.pdb",
            ligands=ligand_inputs(fixtures),
        ),
        build_id="build-0001",
    )

    assert build.succeeded, [d.title for d in build.errors]
    # 1 ADP(-3) + 1 PEP(-3) + 2 Mg(+2) + 1 K(+1) = -1
    assert build.metrics.final_charge == pytest.approx(-1.0, abs=0.01)
    assert build.metrics.ions_added.get("MG") == 2
    assert build.metrics.ions_added.get("K") == 1


async def test_attn_parameters_block_the_build(installation, fixtures, tmp_path):
    (tmp_path / "inputs").mkdir()
    shutil.copy2(fixtures / "ligands_only.pdb", tmp_path / "inputs" / "system.pdb")

    service = BuildSystemService(installation, tmp_path)
    build = await service.build(
        vacuum_recipe(),
        BuildInputs(
            structure_pdb="inputs/system.pdb",
            ligands=[
                LigandInput(
                    residue_name="ADP",
                    mol2_path=str(fixtures / "ligands" / "curated" / "ADP.mol2"),
                    frcmod_path=str(fixtures / "ligands" / "with_attn.frcmod"),
                    label="ADP",
                )
            ],
        ),
        build_id="build-0002",
    )

    assert build.status == "failed"
    assert any(d.code == "FRCMOD.NEEDS_REVISION" for d in build.errors)
    assert build.duration_seconds < 5, "must fail in preflight, before tleap runs"


async def test_broken_ligand_blocks_the_build(installation, fixtures, tmp_path):
    (tmp_path / "inputs").mkdir()
    shutil.copy2(fixtures / "ligands_only.pdb", tmp_path / "inputs" / "system.pdb")

    service = BuildSystemService(installation, tmp_path)
    build = await service.build(
        vacuum_recipe(),
        BuildInputs(
            structure_pdb="inputs/system.pdb",
            ligands=ligand_inputs(fixtures, "broken"),
        ),
        build_id="build-0003",
    )
    assert build.status == "failed"
    assert any(d.code == "LIGAND.NO_HYDROGENS" for d in build.errors)


async def test_silently_dropped_ions_are_caught(installation, fixtures, tmp_path):
    """Four K⁺ sharing residue number 704 — tleap keeps one and warns only.

    Reproduced from a real structure. Without composition reconciliation the
    build succeeds, three ions and three charge units short.
    """
    (tmp_path / "inputs").mkdir()
    shutil.copy2(
        fixtures / "duplicate_ion_numbering.pdb", tmp_path / "inputs" / "system.pdb"
    )

    scan = scan_structure(tmp_path / "inputs" / "system.pdb")
    assert len(scan.by_name()["K"]) == 4, "the fixture must contain four potassium ions"

    service = BuildSystemService(installation, tmp_path)
    build = await service.build(
        vacuum_recipe(),
        BuildInputs(
            structure_pdb="inputs/system.pdb",
            ligands=ligand_inputs(fixtures),
        ),
        build_id="build-0004",
    )

    lost = [d for d in build.diagnostics if d.code == "TOPOLOGY.RESIDUES_LOST"]
    assert lost, [d.code for d in build.diagnostics]
    assert lost[0].severity == "critical"
    assert "3 of 4 K" in lost[0].title
    assert build.status == "failed"


async def test_provenance_records_command_executable_and_environment(
    installation, fixtures, tmp_path
):
    (tmp_path / "inputs").mkdir()
    shutil.copy2(fixtures / "ligands_only.pdb", tmp_path / "inputs" / "system.pdb")

    service = BuildSystemService(installation, tmp_path)
    build = await service.build(
        vacuum_recipe(),
        BuildInputs(structure_pdb="inputs/system.pdb", ligands=ligand_inputs(fixtures)),
        build_id="build-0005",
    )
    assert build.succeeded

    topology = build.topology
    assert topology is not None
    assert len(topology.sha256) == 64
    assert topology.validated

    invocation = topology.produced_by
    assert invocation is not None
    assert invocation.tool == "tleap"
    assert invocation.executable is not None
    assert str(installation.root) in str(invocation.executable)
    assert invocation.installation_id == installation.id
    assert invocation.environment["AMBERHOME"] == str(installation.root)
    assert "PYTHONPATH" not in invocation.environment
    assert "tleap.in" in invocation.command_line


async def test_same_inputs_produce_the_same_script(installation, fixtures, tmp_path):
    (tmp_path / "inputs").mkdir()
    shutil.copy2(fixtures / "ligands_only.pdb", tmp_path / "inputs" / "system.pdb")
    service = BuildSystemService(installation, tmp_path)

    scripts = []
    for index in (1, 2):
        build = await service.build(
            vacuum_recipe(),
            BuildInputs(
                structure_pdb="inputs/system.pdb", ligands=ligand_inputs(fixtures)
            ),
            build_id=f"build-100{index}",
        )
        assert build.succeeded
        script = (build.workdir / "tleap.in").read_text()
        # The header carries a timestamp; the program itself must not vary.
        scripts.append(
            "\n".join(l for l in script.splitlines() if not l.startswith("# Generated at"))
        )

    assert scripts[0] == scripts[1]


async def test_residue_name_in_recipe_must_match_the_mol2(installation, fixtures, tmp_path):
    (tmp_path / "inputs").mkdir()
    shutil.copy2(fixtures / "ligands_only.pdb", tmp_path / "inputs" / "system.pdb")

    template = read_mol2(fixtures / "ligands" / "curated" / "ADP.mol2")
    assert template.residue_names == ["ADP"]

    service = BuildSystemService(installation, tmp_path)
    build = await service.build(
        vacuum_recipe(),
        BuildInputs(
            structure_pdb="inputs/system.pdb",
            ligands=[
                LigandInput(
                    residue_name="ADQ",  # deliberately wrong
                    mol2_path=str(fixtures / "ligands" / "curated" / "ADP.mol2"),
                    frcmod_path=str(fixtures / "ligands" / "curated" / "ADP.frcmod"),
                )
            ],
        ),
        build_id="build-0006",
    )
    assert build.status == "failed"
    assert any(d.code == "BUILD.LIGAND_NAME_MISMATCH" for d in build.errors)
