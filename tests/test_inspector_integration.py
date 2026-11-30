"""Inspector integration: real reduce, real propka, real tleap.

The acceptance case is the PfPK2 holo tetramer. `tetraholo_fixed.pdb` is the
structure that silently loses three K⁺ ions, and `assign_protonation.py` is the
hand-written script that turned it into a usable input. The Inspector has to
reach the same answer by deriving it — and to say where it does not.
"""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import pytest

from titan.application import (
    BuildSystemService,
    InspectionPolicy,
    InspectorService,
)
from titan.domain.system import (
    ForceFieldSelection,
    IonizationSpec,
    SolvationSpec,
    SystemRecipe,
)
from titan.structure import AssignHistidineState, RenameResidue, read_snapshot
from titan.tleap import BuildInputs, LigandInput

pytestmark = [pytest.mark.toolkit, pytest.mark.slow]

_PF = Path("/home/girias/Documents/Pfpk2")
PFPK2 = next(iter(sorted(_PF.glob("*tetra"))), _PF / "not-here")    # the tetramer project, found by its suffix
RAW = PFPK2 / "estruturas_iniciais" / "tetraholo_fixed.pdb"
REFERENCE = PFPK2 / "estruturas_iniciais" / "tetraholo_protonated.pdb"
PARAMS = PFPK2 / "param_Hfix"

needs_pfpk2 = pytest.mark.skipif(
    not RAW.is_file(), reason="the PfPK2 project files are not on this machine"
)


@pytest.fixture(scope="module")
def protonation_reference() -> dict[tuple[str, int], str]:
    """HIS and ASP states from the hand-written script's output."""
    states: dict[tuple[str, int], str] = {}
    for line in REFERENCE.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        name = line[17:20].strip()
        if name in ("HID", "HIE", "HIP", "ASH", "GLH", "LYN"):
            states[(line[21], int(line[22:26]))] = name
    return states


@pytest.fixture(scope="module")
def full_policy() -> InspectionPolicy:
    return InspectionPolicy(
        histidine_policy="accept",
        ionisable_policy="accept",
        auto_disulfides=True,
        preserve_ions=["MG", "K"],
        ph=7.0,
    )


@pytest.fixture(scope="module")
def hydrogen_capable(installation):
    if "reduce" not in installation.tools:
        pytest.skip("reduce is not available")
    if "propka3" not in installation.tools:
        pytest.skip("propka3 is not available")
    return installation


# ------------------------------------------------------------------- offline


async def test_inspecting_the_raw_structure_finds_the_ion_hazard(installation, tmp_path):
    report = InspectorService(installation, tmp_path).inspect_offline(
        _small_fixture(tmp_path)
    )
    assert any(d.code == "INSPECT.RESIDUES_WILL_MERGE" for d in report.blocking)


def _small_fixture(tmp_path: Path) -> Path:
    source = Path(__file__).parent / "fixtures" / "duplicate_ion_numbering.pdb"
    target = tmp_path / "input.pdb"
    shutil.copy2(source, target)
    return target


# ---------------------------------------------------- PfPK2 acceptance case


@needs_pfpk2
async def test_histidine_states_match_the_reference_script(
    hydrogen_capable, tmp_path, protonation_reference
):
    """44 histidines, derived from reduce plus propka, against a hand-built table."""
    report = await InspectorService(hydrogen_capable, tmp_path).inspect(RAW)
    proposed = {
        (op.target.chain, op.target.resseq): op.state for op in report.histidines()
    }

    expected = {
        key: state
        for key, state in protonation_reference.items()
        if state in ("HID", "HIE", "HIP")
    }
    assert len(expected) == 44
    assert proposed == expected


@needs_pfpk2
async def test_histidine_counts_and_confidence(hydrogen_capable, tmp_path):
    report = await InspectorService(hydrogen_capable, tmp_path).inspect(RAW)
    states = Counter(op.state for op in report.histidines())

    assert states == {"HIE": 36, "HID": 8}

    # The four that reduce called HIP and propka overruled are the moderate ones.
    moderate = [op for op in report.histidines() if op.confidence == "moderate"]
    assert len(moderate) == 4
    assert all("pKa" in op.reason and "neutral" in op.reason for op in moderate)


@needs_pfpk2
async def test_buried_aspartate_is_protonated_from_its_pka(
    hydrogen_capable, tmp_path, protonation_reference
):
    """ASP 516 has a predicted pKa near 9 in all four chains."""
    report = await InspectorService(hydrogen_capable, tmp_path).inspect(RAW)
    renames = [
        op
        for op in report.plan.operations
        if isinstance(op, RenameResidue) and not isinstance(op, AssignHistidineState)
    ]

    assert len(renames) == 4
    assert all(op.to_name == "ASH" and op.target.resseq == 516 for op in renames)
    assert {op.target.chain for op in renames} == {"A", "B", "C", "D"}
    assert all(float(op.evidence["predicted_pka"]) > 9.0 for op in renames)

    expected = {k for k, v in protonation_reference.items() if v == "ASH"}
    assert {(op.target.chain, op.target.resseq) for op in renames} == expected


@needs_pfpk2
async def test_diagnostics_stay_readable_on_a_tetramer(hydrogen_capable, tmp_path):
    """22,000 atoms and four chains must not produce hundreds of findings."""
    report = await InspectorService(hydrogen_capable, tmp_path).inspect(RAW)
    assert len(report.diagnostics) < 25, [d.title for d in report.diagnostics]

    # In a homotetramer every polymer residue repeats its number across chains.
    # Only non-polymer residues may be reported, or the finding that matters
    # drowns in one warning per residue per chain.
    ambiguous = [
        d for d in report.diagnostics if d.code == "INSPECT.AMBIGUOUS_RESIDUE_IDENTITY"
    ]
    assert ambiguous
    non_polymer = {"ADP", "PEP", "MG", "K", "HOH"}
    for diagnostic in ambiguous:
        assert any(name in diagnostic.title for name in non_polymer), diagnostic.title


@needs_pfpk2
async def test_preparation_preserves_composition(hydrogen_capable, tmp_path, full_policy):
    service = InspectorService(hydrogen_capable, tmp_path)
    report = await service.inspect(RAW, policy=full_policy)
    assert not report.plan.pending

    prepared = service.prepare_from_path(
        RAW, report.plan, output=tmp_path / "prepared.pdb"
    )
    original = read_snapshot(RAW)

    assert prepared.snapshot.composition() == original.composition()
    assert prepared.snapshot.composition() == {
        "ADP": 4, "PEP": 4, "MG": 8, "K": 4, "HOH": 28
    }
    assert prepared.mapping.discarded_atoms == 0


@needs_pfpk2
async def test_prepared_structure_builds_without_losing_residues(
    hydrogen_capable, tmp_path, full_policy
):
    """The whole point: raw structure in, correct topology out."""
    service = InspectorService(hydrogen_capable, tmp_path)
    report = await service.inspect(RAW, policy=full_policy)
    prepared_path = tmp_path / "prepared.pdb"
    service.prepare_from_path(RAW, report.plan, output=prepared_path)

    build = await BuildSystemService(hydrogen_capable, tmp_path).build(
        _vacuum_recipe(),
        BuildInputs(
            structure_pdb=str(prepared_path),
            ligands=[
                LigandInput(
                    residue_name=name,
                    mol2_path=str(PARAMS / name / f"{name}.mol2"),
                    frcmod_path=str(PARAMS / name / f"{name}.frcmod"),
                    label=name,
                )
                for name in ("ADP", "PEP")
            ],
        ),
        build_id="build-prepared",
    )

    assert build.succeeded, [d.title for d in build.errors]
    assert not [d for d in build.diagnostics if d.code == "TOPOLOGY.RESIDUES_LOST"]
    assert build.metrics.ions_added.get("K") == 4
    assert build.metrics.ions_added.get("MG") == 8

    # Protein -12, four ASH +4, 4 ADP and 4 PEP at -3, 8 Mg +16, 4 K +4.
    assert build.metrics.final_charge == pytest.approx(-12.008, abs=0.01)
    assert build.metrics.atom_count == 44052


@needs_pfpk2
async def test_raw_structure_still_fails_without_preparation(hydrogen_capable, tmp_path):
    """The control: the same build from the unprepared file loses three ions."""
    build = await BuildSystemService(hydrogen_capable, tmp_path).build(
        _vacuum_recipe(),
        BuildInputs(
            structure_pdb=str(RAW),
            ligands=[
                LigandInput(
                    residue_name=name,
                    mol2_path=str(PARAMS / name / f"{name}.mol2"),
                    frcmod_path=str(PARAMS / name / f"{name}.frcmod"),
                    label=name,
                )
                for name in ("ADP", "PEP")
            ],
        ),
        build_id="build-raw",
    )

    lost = [d for d in build.diagnostics if d.code == "TOPOLOGY.RESIDUES_LOST"]
    assert lost and "3 of 4 K" in lost[0].title
    assert build.status == "failed"


def _vacuum_recipe() -> SystemRecipe:
    return SystemRecipe(
        structure_revision_id="structure-0001",
        force_fields=ForceFieldSelection(
            protein="leaprc.protein.ff19SB",
            water="leaprc.water.tip3p",
            small_molecule="leaprc.gaff2",
        ),
        solvation=SolvationSpec(enabled=False, shape="none"),
        ionization=IonizationSpec(neutralize=False),
    )


# ------------------------------------------------------------- degraded modes


@needs_pfpk2
async def test_without_reduce_the_tautomer_confidence_drops(hydrogen_capable, tmp_path):
    """Geometry alone is a weaker signal, and the report has to say so."""
    policy = InspectionPolicy(use_network=False, use_pka=True)
    report = await InspectorService(hydrogen_capable, tmp_path).inspect(
        RAW, policy=policy
    )
    histidines = report.histidines()
    assert histidines
    assert not [op for op in histidines if op.confidence == "high"]
    assert all(
        "heavy-atom geometry" in op.evidence["method"] for op in histidines
    )


@needs_pfpk2
async def test_without_pka_no_side_chain_protonation_is_proposed(
    hydrogen_capable, tmp_path
):
    """ASH is a pKa claim. With no pKa there is nothing to claim it from."""
    policy = InspectionPolicy(use_pka=False, use_network=True)
    report = await InspectorService(hydrogen_capable, tmp_path).inspect(
        RAW, policy=policy
    )
    renames = [
        op
        for op in report.plan.operations
        if isinstance(op, RenameResidue) and not isinstance(op, AssignHistidineState)
    ]
    assert not renames
