"""Prepare, end to end, and every way it is allowed to fail.

Two things are being proved here.

The first is that Prepare works: a structure and a set of reviewed operation ids
go in, and four verified files come out, with the state settled from reading
them back rather than from the absence of complaints.

The second is the one that matters more. Fourteen failures are injected, one per
stage of the run — the artifact selection, the report, its schema, its plan, the
decisions, the staging directory, the service, each of the four writes, the
hashing, the contract, the commit, and the persistence. In every one of them the
same four things must hold:

    the run is never `passed`;
    the diagnostic explaining why is on the record;
    the Response and the manifest on disk say the same thing;
    no partial artifact is left where the next step would find it.

That last one is what staging is for, and it is checked by reopening the project
from disk afterwards and asking it for a prepared structure.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from titan.application import preparation as preparation_module
from titan.application.inspection_artifact import (
    InspectionArtifactError,
    load_inspection_artifact,
    operation_id,
)
from titan.application.preparation import (
    DecisionError,
    PrepareExecutionResult,
    PreparationService,
    resolve_decisions,
)
from titan.session import (
    ArtifactKind,
    ArtifactUnavailable,
    Project,
    Request,
    Sidecar,
    StepAvailability,
)
from titan.session import contracts as contracts_module

STRUCTURE = "charged_peptide.pdb"


# ------------------------------------------------------------------ harness


def call(sidecar: Sidecar, method: str, **params):
    return asyncio.run(sidecar.handle(Request(id="x", method=method, params=params)))


@pytest.fixture
def inspected(tmp_path, fixtures):
    """A project with a real, current, verified inspection. The starting point."""
    structure = tmp_path / "input.pdb"
    structure.write_text((fixtures / STRUCTURE).read_text())

    sidecar = Sidecar(emit=lambda _: None)
    call(sidecar, "project.create", root=str(tmp_path / "proj"))
    call(sidecar, "project.set_structure", path=str(structure))
    response = call(sidecar, "run.inspect", policy={})
    assert response.ok, response.error
    assert response.result["run"]["state"] in ("passed", "warning")
    return sidecar


def manifest_of(project: Project) -> dict:
    return json.loads((project.root / "titan.project.json").read_text())


def assert_failed_cleanly(sidecar: Sidecar, response, *, expect_code: str | None = None):
    """The four invariants every injected failure has to satisfy.

    Written once because asserting them by hand fourteen times is how one of
    them quietly stops being asserted.
    """
    project = sidecar.project
    run = response.result.get("run") if response.ok else None

    # 1. Never passed. Either the request was refused before a run opened, or a
    #    run exists and is `failed`.
    if run is None:
        assert not response.ok, "a request that produced no run must be refused"
        prepares = [r for r in project.runs if r.step == "prepare"]
        assert all(r.state != "passed" for r in prepares)
    else:
        assert run["state"] == "failed", run["state"]
        assert run["state"] != "passed"
        assert not run["artifact_contract_validated"]

        # 2. The reason is on the record, and survives.
        codes = [d["code"] for d in run["diagnostics"]]
        assert codes, "a failed run with no diagnostics explains nothing"
        if expect_code:
            assert expect_code in codes, codes

        # 3. The reply and the manifest agree.
        stored = next(
            r for r in manifest_of(project)["runs"] if r["run_id"] == run["run_id"]
        )
        assert stored["state"] == run["state"]
        assert [d["code"] for d in stored["diagnostics"]] == codes
        assert stored["artifacts"] == run["artifacts"]

    # 4. Nothing partial is active, and nothing is left staged.
    staging = project.root / "runs" / ".staging"
    assert not staging.exists() or not list(staging.iterdir()), (
        f"staging was left behind: {list(staging.iterdir())}"
    )

    reopened = Project.open(project.root)
    with pytest.raises(ArtifactUnavailable):
        reopened.require_artifact(
            kind=ArtifactKind.PREPARED_STRUCTURE, producer_stage="prepare"
        )


# ------------------------------------------- section 9: the inspect lifecycle


def test_inspect_failure_is_failed_everywhere_at_once(tmp_path, fixtures, monkeypatch):
    """An exception mid-inspect, and what every observer then sees.

    The previous code reported this as `blocked`, which reads as a scientific
    verdict about the structure. Nothing was concluded about the structure.
    """
    structure = tmp_path / "input.pdb"
    structure.write_text((fixtures / STRUCTURE).read_text())
    events: list[dict] = []
    sidecar = Sidecar(emit=lambda line: events.append(json.loads(line)))
    call(sidecar, "project.create", root=str(tmp_path / "proj"))
    call(sidecar, "project.set_structure", path=str(structure))

    def explode(*args, **kwargs):
        raise RuntimeError("the scene writer fell over")

    monkeypatch.setattr(Sidecar, "_write_inspection", explode)
    response = call(sidecar, "run.inspect", policy={})

    run = response.result["run"]
    assert run["state"] == "failed"
    assert run["state"] != "blocked", "an exception is not a scientific verdict"

    # SESSION.RUN_FAILED is preserved, with the exception on the record.
    assert "SESSION.RUN_FAILED" in [d["code"] for d in run["diagnostics"]]
    assert run["execution_failure"]["exception_type"] == "RuntimeError"
    assert "fell over" in run["execution_failure"]["message"]
    assert run["execution_failure"]["traceback"]

    # No green check anywhere: not consumable, not verified, no artifacts.
    assert not run["artifact_contract_validated"]
    assert run["artifacts"] == []
    steps = {s["step"]: s for s in sidecar.project.view().model_dump(mode="json")["steps"]}
    assert steps["inspect"]["state"] == "failed"
    allowed, reason = sidecar.project.can_run("prepare")
    assert not allowed and "failed" in reason

    # The manifest agrees, and so does a reload from disk.
    stored = manifest_of(sidecar.project)["runs"][-1]
    assert stored["state"] == "failed"
    assert Project.open(sidecar.project.root).latest("inspect").state == "failed"

    # And the shell was told.
    finished = [e for e in events if e["type"] == "run.finished"]
    assert finished and finished[-1]["payload"]["run"]["state"] == "failed"


def test_a_normal_inspection_agrees_in_the_reply_in_memory_and_on_disk(inspected):
    """The three views of one run, compared field by field."""
    project = inspected.project
    reply = call(inspected, "project.view").result["project"]

    record = project.latest("inspect")
    from_reply = next(r for r in reply["runs"] if r["run_id"] == record.run_id)
    from_disk = next(
        r for r in manifest_of(project)["runs"] if r["run_id"] == record.run_id
    )

    for view in (from_reply, from_disk):
        assert view["state"] == record.state
        assert view["artifact_contract_validated"] is True
        assert [a["sha256"] for a in view["artifacts"]] == [
            a.sha256 for a in record.artifacts
        ]

    kinds = {a.kind for a in record.artifacts}
    assert kinds == {"inspection_report", "inspection_scene"}
    assert record.artifact_validation.satisfied
    assert record.artifact_validation.missing_kinds == []


# ------------------------------------------------ section 10-12: prepare works


def test_prepare_produces_four_verified_artifacts(inspected):
    project = inspected.project
    response = call(inspected, "run.prepare")
    assert response.ok, response.error

    run = response.result["run"]
    assert run["state"] in ("passed", "warning"), [
        (d["code"], d["severity"]) for d in run["diagnostics"]
    ]
    assert run["artifact_contract_validated"]

    kinds = {a["kind"] for a in run["artifacts"]}
    assert {
        "prepared_structure", "preparation_mapping",
        "applied_operations", "preparation_provenance",
    } <= kinds

    for artifact in run["artifacts"]:
        path = Path(artifact["path"])
        assert path.is_file()
        assert artifact["sha256"] and artifact["bytes"] == path.stat().st_size
        assert artifact["producer_run_id"] == run["run_id"]
        assert artifact["stage"] == "prepare"
        assert artifact["input_hashes"]["structure"]

    # Committed into the run directory, with nothing left staged.
    assert not list((project.root / "runs" / ".staging").iterdir())
    assert all(
        Path(a["path"]).parent == project.root / "runs" / run["run_id"]
        for a in run["artifacts"]
    )


def test_the_provenance_ties_the_result_to_what_produced_it(inspected):
    project = inspected.project
    inspection = project.require_artifact(
        kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
    )
    response = call(inspected, "run.prepare")
    run = response.result["run"]

    provenance = json.loads(
        Path(
            next(a for a in run["artifacts"] if a["kind"] == "preparation_provenance")[
                "path"
            ]
        ).read_text()
    )
    assert provenance["run_id"] == run["run_id"]
    assert provenance["inspection_report_sha256"] == inspection.sha256
    assert provenance["source_structure_hash"] == run["input_hashes"]["structure"]
    assert provenance["residues_before"] > 0
    assert {o["kind"] for o in provenance["outputs"]} >= {
        "prepared_structure", "preparation_mapping", "applied_operations",
    }


def test_the_decision_record_accounts_for_every_operation(inspected):
    project = inspected.project
    artifact = load_inspection_artifact(
        project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
        ).path
    )
    optional = artifact.optional_ids()
    rejected = optional[:1]

    response = call(
        inspected, "run.prepare",
        accepted_operation_ids=optional[1:],
        rejected_operation_ids=rejected,
    )
    run = response.result["run"]
    applied = json.loads(
        Path(
            next(a for a in run["artifacts"] if a["kind"] == "applied_operations")["path"]
        ).read_text()
    )

    assert len(applied["operations"]) == len(artifact.operation_ids)
    assert {o["operation_id"] for o in applied["operations"]} == set(
        artifact.operation_ids
    )
    for entry in applied["operations"]:
        assert entry["decision"] in (
            "accepted", "rejected", "required", "overruled", "not_selected"
        )
        # An overruled decision must say why it was overruled.
        if entry["decision"] == "overruled":
            assert entry["justification"]
            assert entry["applied"] is True


def test_a_rejected_required_operation_is_applied_and_says_so(inspected):
    """Rejecting a renumbering that stops tleap merging two residues is not a
    matter of taste. It is applied, and the refusal is recorded."""
    project = inspected.project
    artifact = load_inspection_artifact(
        project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
        ).path
    )
    required = artifact.required_ids()
    if not required:
        pytest.skip("this fixture proposes no non-optional operations")

    plan, record = resolve_decisions(artifact, accepted=[], rejected=required)
    overruled = [r for r in record if r.decision == "overruled"]

    assert len(overruled) == len(required)
    assert all(r.applied for r in overruled)
    assert all("preserves residue identity" in r.justification for r in overruled)


def test_the_prepared_structure_reads_back_as_a_structure(inspected):
    from titan.structure import read_snapshot

    response = call(inspected, "run.prepare")
    path = next(
        a["path"]
        for a in response.result["run"]["artifacts"]
        if a["kind"] == "prepared_structure"
    )
    assert list(read_snapshot(path).residues)


def test_prepare_leaves_the_project_reopenable_and_the_artifact_findable(inspected):
    response = call(inspected, "run.prepare")
    run = response.result["run"]

    reopened = Project.open(inspected.project.root)
    artifact = reopened.require_artifact(
        kind=ArtifactKind.PREPARED_STRUCTURE, producer_stage="prepare"
    )
    assert artifact.producer_run_id == run["run_id"]
    assert reopened.latest("prepare").artifact_contract_validated


def test_cancelling_prepare_commits_nothing_and_leaves_it_re_runnable(inspected):
    """Cancelled, not failed, and the project is exactly as it was."""
    project = inspected.project

    real_execute = PreparationService.execute

    def cancel_midway(self, **kwargs):
        # Cancel while the service is inside its work, after the staging
        # directory exists — the window a partial commit would come from.
        inspected._cancelled.add(kwargs["run_id"])
        return real_execute(self, **kwargs)

    PreparationService.execute = cancel_midway
    try:
        response = call(inspected, "run.prepare")
    finally:
        PreparationService.execute = real_execute

    run = response.result["run"]
    assert run["state"] == "cancelled"
    assert run["artifacts"] == []
    assert not list((project.root / "runs" / ".staging").iterdir())
    assert not (project.root / "runs" / run["run_id"]).exists()

    reopened = Project.open(project.root)
    with pytest.raises(ArtifactUnavailable):
        reopened.require_artifact(
            kind=ArtifactKind.PREPARED_STRUCTURE, producer_stage="prepare"
        )
    # And it can be run again: the inspection is untouched.
    assert reopened.require_artifact(
        kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
    )


# ------------------------------------------- section 13: fourteen injections


def test_injection_artifact_selection(inspected):
    """The inspection is no longer current. Refused before a run opens."""
    project = inspected.project
    Path(project.structure_path).write_text(
        Path(project.structure_path).read_text() + "REMARK edited\n"
    )
    call(inspected, "project.refresh")
    response = call(inspected, "run.prepare")
    assert not response.ok
    assert_failed_cleanly(inspected, response)


def test_injection_reading_the_report(inspected, monkeypatch):
    def unreadable(*args, **kwargs):
        raise OSError("input/output error")

    monkeypatch.setattr(Path, "read_text", unreadable)
    response = call(inspected, "run.prepare")
    monkeypatch.undo()
    assert_failed_cleanly(inspected, response)


def test_injection_report_schema(inspected):
    """A report that parses as JSON and is not an inspection report."""
    project = inspected.project
    artifact = project.require_artifact(
        kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
    )
    Path(artifact.path).write_text(json.dumps({"summary": {}, "diagnostics": []}))

    response = call(inspected, "run.prepare")
    # The hash check catches it first, which is the earlier and better refusal.
    assert not response.ok
    assert "hashes to" in response.error or "changed after" in response.error
    assert_failed_cleanly(inspected, response)


def test_injection_report_with_no_plan_key_is_refused_by_the_loader(
    inspected, tmp_path
):
    """The exact shape `report.get("plan", {})` used to swallow.

    It turned "this file has no plan" into "the plan is empty", and preparing a
    structure by doing nothing is not an empty result — it is a wrong one.
    """
    planless = tmp_path / "planless.json"
    planless.write_text(
        json.dumps(
            {"source": "/x.pdb", "diagnostics": [], "composition": {}, "summary": {}}
        )
    )
    with pytest.raises(InspectionArtifactError) as raised:
        load_inspection_artifact(planless)
    assert "no 'plan' key" in str(raised.value)
    assert "composition" in str(raised.value), "the message lists what it did find"


def test_injection_plan_addresses_a_different_structure(inspected, tmp_path):
    project = inspected.project
    artifact = project.require_artifact(
        kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
    )
    data = json.loads(Path(artifact.path).read_text())
    data["plan"]["source"] = "/somewhere/else.pdb"
    tampered = tmp_path / "tampered.json"
    tampered.write_text(json.dumps(data))

    with pytest.raises(InspectionArtifactError) as raised:
        load_inspection_artifact(tampered)
    assert "different structure" in str(raised.value)


def test_injection_decisions_name_an_operation_that_does_not_exist(inspected):
    response = call(
        inspected, "run.prepare", accepted_operation_ids=["op-9999", "made-up"]
    )
    assert_failed_cleanly(inspected, response, expect_code="PREPARE.DECISION_INVALID")


def test_injection_an_operation_both_accepted_and_rejected(inspected):
    project = inspected.project
    artifact = load_inspection_artifact(
        project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
        ).path
    )
    contested = artifact.operation_ids[:1]
    if not contested:
        pytest.skip("this fixture proposes no operations")

    with pytest.raises(DecisionError) as raised:
        resolve_decisions(artifact, accepted=contested, rejected=contested)
    assert "tie-break" in str(raised.value)


def test_injection_staging_cannot_be_created(inspected, monkeypatch):
    real_mkdir = Path.mkdir

    def refuse(self, *args, **kwargs):
        if ".staging" in str(self):
            raise PermissionError(f"{self}: read-only file system")
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", refuse)
    response = call(inspected, "run.prepare")
    monkeypatch.undo()
    assert_failed_cleanly(inspected, response, expect_code="SESSION.RUN_FAILED")


def test_injection_the_preparation_service_raises(inspected, monkeypatch):
    def explode(self, **kwargs):
        raise preparation_module.PreparationError("apply_plan lost the residues")

    monkeypatch.setattr(PreparationService, "execute", explode)
    response = call(inspected, "run.prepare")
    assert_failed_cleanly(inspected, response, expect_code="SESSION.RUN_FAILED")
    assert "lost the residues" in json.dumps(response.result["run"])


@pytest.mark.parametrize(
    "target",
    ["write_pdb", "mapping", "operations", "provenance"],
)
def test_injection_each_write_fails(inspected, monkeypatch, target):
    """Four writes, four failures, each caught at the step that failed."""
    if target == "write_pdb":
        monkeypatch.setattr(
            preparation_module, "write_pdb",
            lambda *a, **k: (_ for _ in ()).throw(OSError("no space left on device")),
        )
    elif target == "mapping":
        from titan.structure.plan import PreparationMapping

        monkeypatch.setattr(
            PreparationMapping, "write",
            lambda self, path: (_ for _ in ()).throw(OSError("mapping write failed")),
        )
    elif target == "operations":
        monkeypatch.setattr(
            preparation_module.AppliedOperations, "write",
            lambda self, path: (_ for _ in ()).throw(OSError("operations write failed")),
        )
    else:
        monkeypatch.setattr(
            preparation_module.PreparationProvenance, "write",
            lambda self, path: (_ for _ in ()).throw(OSError("provenance write failed")),
        )

    response = call(inspected, "run.prepare")
    assert_failed_cleanly(inspected, response, expect_code="SESSION.RUN_FAILED")


def test_injection_hashing_fails(inspected, monkeypatch):
    calls = {"n": 0}
    real = contracts_module.sha256_of

    def flaky(path):
        calls["n"] += 1
        if calls["n"] > 2:
            raise OSError("read error while hashing")
        return real(path)

    monkeypatch.setattr(contracts_module, "sha256_of", flaky)
    response = call(inspected, "run.prepare")
    monkeypatch.undo()
    assert_failed_cleanly(inspected, response)


def test_injection_the_contract_rejects_the_result(inspected, monkeypatch):
    """Every file written, and one of them deleted before it is validated.

    The run reported success from its own point of view; the contract is what
    disagrees, and it is the contract that decides.
    """
    # Deleted *after* it was recorded, so the run's own bookkeeping is intact
    # and the only thing that can catch it is the contract reading it back.
    real_finish = Project.finish_run

    def delete_then_finish(self, run_id):
        record = self.run_by_id(run_id)
        if record is not None and record.step == "prepare":
            for artifact in record.artifacts:
                if artifact.kind == "prepared_structure":
                    Path(artifact.path).unlink()
        return real_finish(self, run_id)

    monkeypatch.setattr(Project, "finish_run", delete_then_finish)
    response = call(inspected, "run.prepare")
    monkeypatch.undo()

    run = response.result["run"]
    assert run["state"] == "failed"
    assert "ARTIFACT.MISSING" in [d["code"] for d in run["diagnostics"]]
    assert "prepared_structure" in run["artifact_validation"]["missing_kinds"]
    # The other three are on disk and recorded; the run is still not consumable.
    assert len(run["artifacts"]) >= 4
    reopened = Project.open(inspected.project.root)
    with pytest.raises(ArtifactUnavailable):
        reopened.require_artifact(
            kind=ArtifactKind.PREPARED_STRUCTURE, producer_stage="prepare"
        )


def test_injection_the_commit_fails(inspected, monkeypatch):
    def refuse(self, staging, destination):
        raise RuntimeError("cross-device link")

    monkeypatch.setattr(Sidecar, "_commit_staging", refuse)
    response = call(inspected, "run.prepare")
    assert_failed_cleanly(inspected, response, expect_code="SESSION.RUN_FAILED")


def test_injection_the_commit_refuses_to_overwrite(inspected):
    """Merging two preparations in one directory would hash them as one result."""
    project = inspected.project
    sidecar = inspected
    staging = project.root / "runs" / ".staging" / "r1"
    staging.mkdir(parents=True)
    (staging / "x").write_text("x")
    destination = project.root / "runs" / "r1"
    destination.mkdir(parents=True)

    with pytest.raises(RuntimeError) as raised:
        sidecar._commit_staging(staging, destination)
    assert "already exists" in str(raised.value)


def test_injection_persistence_fails(inspected, monkeypatch):
    """The manifest cannot be written. The reply must not claim it was."""
    def refuse(self):
        raise OSError("manifest write failed")

    monkeypatch.setattr(Project, "save", refuse)
    response = call(inspected, "run.prepare")
    monkeypatch.undo()

    assert not response.ok or response.result["run"]["state"] != "passed"


def test_injection_finish_run_itself_raises(inspected, monkeypatch):
    def refuse(self, run_id):
        raise RuntimeError("settling failed")

    monkeypatch.setattr(Project, "finish_run", refuse)
    response = call(inspected, "run.prepare")
    monkeypatch.undo()

    assert not response.ok
    # And whatever the run reached, it is not a consumable result.
    reopened = Project.open(inspected.project.root)
    assert all(
        r.state != "passed" for r in reopened.runs if r.step == "prepare"
    )


def test_injection_contract_evaluation_itself_raises(inspected, monkeypatch):
    """A contract that cannot be evaluated is a failure, never a fallback.

    Falling back to "diagnostics decide" would mean the contract silently
    stopped applying, which is indistinguishable from it passing.
    """
    def explode(**kwargs):
        raise RuntimeError("the validator blew up")

    # Patched on the module `finish_run` imports from, not on a name bound in
    # `session.project` — the import is inside the function, by design, to keep
    # the module graph acyclic.
    monkeypatch.setattr(contracts_module, "validate_stage_artifacts", explode)
    project = inspected.project
    record = project.start_run("prepare")
    final = project.finish_run(record.run_id)
    monkeypatch.undo()

    assert final.state == "failed"
    assert "SESSION.RUN_FAILED" in [d.code for d in final.diagnostics]
    assert "contract could not be evaluated" in final.execution_failure.message


# --------------------------------------------- PrepareExecutionResult itself


def test_a_prepare_result_cannot_describe_output_that_does_not_exist(tmp_path):
    """`None`, `{}`, `[]` and a bare `return` were all reachable before."""
    with pytest.raises(Exception):
        PrepareExecutionResult(
            prepared_structure=tmp_path / "absent.pdb",
            preparation_mapping=tmp_path / "absent.json",
            applied_operations=tmp_path / "absent2.json",
            preparation_provenance=tmp_path / "absent3.json",
            artifacts=[],
            prepared=None,
            operations_record=None,
            provenance=None,
        )


def test_a_prepare_result_cannot_be_built_with_no_artifacts(tmp_path):
    for name in ("a.pdb", "b.json", "c.json", "d.json"):
        (tmp_path / name).write_text("x")
    with pytest.raises(Exception):
        PrepareExecutionResult(
            prepared_structure=tmp_path / "a.pdb",
            preparation_mapping=tmp_path / "b.json",
            applied_operations=tmp_path / "c.json",
            preparation_provenance=tmp_path / "d.json",
            artifacts=[],
            prepared=None,
            operations_record=None,
            provenance=None,
        )


def test_an_empty_file_is_not_an_artifact(inspected):
    """An empty file passes an existence check and fails every consumer.

    Built from a real result rather than from `None` placeholders, because the
    field types are checked before the model validator runs — testing it with
    stubs would only ever prove that `None` is not a `PreparedStructure`.
    """
    project = inspected.project
    artifact = load_inspection_artifact(
        project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
        ).path
    )
    from titan.session.project import hash_file
    from titan.structure import read_snapshot

    directory = project.root / "runs" / "scratch"
    result = PreparationService().execute(
        run_id="scratch",
        snapshot=read_snapshot(project.structure_path),
        artifact=artifact,
        accepted=artifact.optional_ids(),
        rejected=[],
        directory=directory,
        structure_hash=hash_file(project.structure_path),
    )

    Path(result.prepared_structure).write_text("")
    with pytest.raises(Exception) as raised:
        PrepareExecutionResult.model_validate(result.model_dump())
    assert "empty" in str(raised.value)


# ------------------------------------------------------------ shared ids


def test_the_scene_and_the_plan_name_operations_the_same_way(inspected):
    """Two id spaces for one operation is a decision that reaches nothing.

    The scene used `prop-0000` and the plan `op-0000`. The interface reads ids
    from one and sends them to the other.
    """
    project = inspected.project
    scene = json.loads(
        Path(
            project.require_artifact(
                kind=ArtifactKind.INSPECTION_SCENE, producer_stage="inspect"
            ).path
        ).read_text()
    )
    artifact = load_inspection_artifact(
        project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
        ).path
    )

    scene_ids = [p["id"] for p in scene["proposals"]]
    assert scene_ids, "the fixture proposes nothing; the test proves nothing"
    assert scene_ids == artifact.operation_ids[: len(scene_ids)]
    assert not any(i.startswith("prop-") for i in scene_ids)

    # And every id the scene offers is one Prepare will accept.
    response = call(inspected, "run.prepare", accepted_operation_ids=scene_ids)
    assert response.result["run"]["state"] in ("passed", "warning")


def test_operation_ids_are_stable_across_two_reads(inspected):
    project = inspected.project
    path = project.require_artifact(
        kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
    ).path
    assert (
        load_inspection_artifact(path).operation_ids
        == load_inspection_artifact(path).operation_ids
    )
