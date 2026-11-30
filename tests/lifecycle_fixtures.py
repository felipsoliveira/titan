"""Real artifacts for lifecycle tests, produced once and reused.

The invalidation tests used to reach `passed` by calling
`finish_run(run_id, diagnostics=[])` on a run that had produced nothing. That
was possible because nothing checked, which is the defect this slice removes —
so the tests cannot keep doing it.

They also must not each run a full inspection: the point of
`test_staleness_propagates_downstream` is the dependency graph, not the
Inspector, and paying for propka in that test would make it slow enough to be
skipped. So a real inspection and a real preparation are produced *once* per
session against a small fixture, and each test copies the bytes into its own
project.

The files are genuine — written by `InspectorService` and `PreparationService`,
parsed by the same loaders the contract uses. Only the hashing and the run
bookkeeping happen per test, which is what those tests are about.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from titan.application.inspection_artifact import load_inspection_artifact
from titan.application.inspector import InspectionPolicy, InspectorService
from titan.application.preparation import PreparationService
from titan.presentation.scene import build_scene
from titan.session.contracts import artifact_record
from titan.session.project import Project, hash_file
from titan.session.protocol import ArtifactKind, RunRecord
from titan.structure import read_snapshot

#: What each step's contract requires, as (kind, filename) pairs. Named here so
#: a test that stages artifacts and the contract that checks them cannot drift.
STAGE_FILES: dict[str, list[tuple[ArtifactKind, str]]] = {
    "inspect": [
        (ArtifactKind.INSPECTION_REPORT, "inspection.json"),
        (ArtifactKind.INSPECTION_SCENE, "scene.json"),
    ],
    "prepare": [
        (ArtifactKind.PREPARED_STRUCTURE, "prepared.pdb"),
        (ArtifactKind.PREPARATION_MAPPING, "prepared.mapping.json"),
        (ArtifactKind.APPLIED_OPERATIONS, "applied_operations.json"),
        (ArtifactKind.PREPARATION_PROVENANCE, "preparation.provenance.json"),
    ],
}


@pytest.fixture(scope="session")
def artifact_bank(tmp_path_factory, fixtures) -> Path:
    """A directory holding one real copy of every artifact the contracts want.

    Built offline — `inspect_offline` runs no subprocess — so this costs a PDB
    parse and a plan, not a propka run.
    """
    bank = tmp_path_factory.mktemp("artifact-bank")
    structure = bank / "source.pdb"
    structure.write_text((fixtures / "charged_peptide.pdb").read_text())

    service = InspectorService(cache_enabled=False, project_root=bank)
    report = service.inspect_offline(
        structure, policy=InspectionPolicy(use_pka=False, use_network=False)
    )
    (bank / "inspection.json").write_text(report.model_dump_json(indent=2))

    snapshot = read_snapshot(structure)
    scene = build_scene(
        snapshot, report.diagnostics, report.plan,
        detail="backbone", source=structure,
    )
    (bank / "scene.json").write_text(scene.model_dump_json())

    artifact = load_inspection_artifact(bank / "inspection.json")
    PreparationService().execute(
        run_id="bank",
        snapshot=snapshot,
        artifact=artifact,
        accepted=artifact.optional_ids(),
        rejected=[],
        directory=bank,
        structure_hash=hash_file(structure),
    )
    return bank


def stage_artifacts(
    project: Project, record: RunRecord, bank: Path
) -> list:
    """Copy the artifacts `record.step` owes into its run directory.

    Returns the records, already appended to the run through the project's own
    mutation API — there is no other way to put an artifact on a run.
    """
    wanted = STAGE_FILES.get(record.step, [])
    if not wanted:
        return []

    directory = project.root / "runs" / record.run_id
    directory.mkdir(parents=True, exist_ok=True)

    records = []
    for kind, name in wanted:
        shutil.copy2(bank / name, directory / name)
        records.append(
            artifact_record(
                kind=kind, path=directory / name, stage=record.step,
                run_id=record.run_id, description=f"staged {kind.value}",
                input_hashes=dict(record.input_hashes),
            )
        )
    project.extend_artifacts(record.run_id, records)
    return records


def complete_run(
    project: Project, step: str, bank: Path, *, diagnostics=(), **start
) -> RunRecord:
    """Open a run, give it the artifacts its contract requires, and finish it.

    The shape every migrated test now uses: mutate the canonical record, then
    `finish_run(run_id)` with nothing else. Nothing here passes a list of
    diagnostics or artifacts into `finish_run`, because it no longer accepts
    one.
    """
    record = project.start_run(step, **start)
    stage_artifacts(project, record, bank)
    if diagnostics:
        project.extend_diagnostics(record.run_id, diagnostics)
    return project.finish_run(record.run_id)
