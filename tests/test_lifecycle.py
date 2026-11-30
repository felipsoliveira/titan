"""How a run reaches its final state, and what that state is allowed to mean.

The defect this file exists for: `do_run_prepare` reported `passed` having
written no file at all. Nothing disagreed, because `passed` was decided from the
diagnostics alone and Prepare had produced none. A green tick meant "nothing
complained", and a user read it as "the structure is prepared".

So every test here is about one of two claims:

  - a state is never reached by omission — `passed` requires artifacts that were
    read back off disk, and a run that raised can never be talked into it;
  - `failed` and `blocked` are different answers and stay different.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from titan.diagnostics import Diagnostic
from titan.session import (
    CONSUMABLE_STATES,
    LIFECYCLE_VERSION,
    TERMINAL_STATES,
    ArtifactKind,
    ArtifactRecord,
    ArtifactUnavailable,
    DiagnosticRecord,
    ExecutionFailure,
    Project,
    UnknownRun,
    artifact_record,
    contract_for,
    sha256_of,
    validate_stage_artifacts,
)
from titan.session.project import ArtifactAmbiguous
from titan.session.protocol import RunRecord
from lifecycle_fixtures import complete_run, stage_artifacts

# --------------------------------------------------------- the headline case


def test_prepare_with_no_diagnostics_and_no_artifacts_is_failed_not_passed(tmp_path):
    """The one that started this. Empty in, `failed` out.

    Previously: `finish_run` saw an empty diagnostics list, found nothing
    blocking and nothing warning, and returned `passed`. The run had produced
    no file. This is the assertion that makes that impossible.
    """
    project = Project.create(tmp_path / "p")
    record = project.start_run("prepare")

    final = project.finish_run(record.run_id)

    assert final.state == "failed"
    assert final.state != "passed"
    assert not final.consumable
    assert final.diagnostics, "a failed run with no diagnostics explains nothing"
    assert not final.artifact_contract_validated
    assert set(final.artifact_validation.missing_kinds) == {
        "prepared_structure", "preparation_mapping",
        "applied_operations", "preparation_provenance",
    }


def test_the_same_holds_for_inspect(tmp_path):
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    assert project.finish_run(record.run_id).state == "failed"


def test_no_contract_is_not_the_same_as_a_satisfied_one(tmp_path):
    """A step this build does not verify must not be reported as verified.

    `build` has no contract. It reaches `passed` because nothing blocked, which
    is the old rule — and the record says so, so nothing downstream can mistake
    it for a checked result.
    """
    project = Project.create(tmp_path / "p")
    record = project.start_run("build")
    final = project.finish_run(record.run_id)

    assert final.state == "passed"
    assert final.artifact_validation.applicable is False
    assert final.artifact_contract_validated is False
    assert contract_for("build") is None


# ---------------------------------------------------------------- settle()


def test_settle_writes_its_own_state_and_returns_the_record():
    """It used to return a state and leave the assignment to the caller.

    Two call sites did `record.state = record.settle()`, one called it and threw
    the answer away, and which one you used decided what reached disk.
    """
    record = RunRecord(run_id="r", step="build", state="running")
    returned = record.settle()

    assert returned is record, "settle must return the record it settled"
    assert record.state == "passed"
    assert record.state not in ("running",)
    assert record.finished_at


def test_settle_never_leaves_a_run_running():
    for setup in (
        lambda r: None,
        lambda r: r.diagnostics.append(_diag("X.Y", "warning")),
        lambda r: r.diagnostics.append(_diag("X.Y", "critical")),
        lambda r: setattr(r, "cancellation_requested", True),
        lambda r: setattr(
            r, "execution_failure", ExecutionFailure(exception_type="OSError")
        ),
    ):
        record = RunRecord(run_id="r", step="build", state="running")
        setup(record)
        record.settle()
        assert record.state in TERMINAL_STATES
        assert record.state != "running"


def test_settle_is_idempotent():
    record = RunRecord(run_id="r", step="build", state="running")
    record.diagnostics.append(_diag("X.Y", "warning"))

    record.settle()
    first_state, first_finished = record.state, record.finished_at
    count = len(record.diagnostics)

    for _ in range(3):
        record.settle()

    assert record.state == first_state
    assert record.finished_at == first_finished, "finished_at is stamped once"
    assert len(record.diagnostics) == count, "diagnostics doubled on re-settle"


def test_an_exception_outranks_every_diagnostic():
    """A run that raised cannot be talked into `passed` by what it appended first."""
    record = RunRecord(run_id="r", step="build", state="running")
    record.diagnostics.append(_diag("INSPECT.COMPOSITION", "info"))
    record.execution_failure = ExecutionFailure(
        exception_type="MemoryError", message="out of memory"
    )
    record.settle()
    assert record.state == "failed"


def test_session_run_failed_is_read_as_operational_and_never_removed(tmp_path):
    project = Project.create(tmp_path / "p")
    record = project.start_run("build")
    project.mark_execution_failed(record.run_id, RuntimeError("tleap died"))

    final = project.finish_run(record.run_id)

    assert final.state == "failed"
    codes = [d.code for d in final.diagnostics]
    assert "SESSION.RUN_FAILED" in codes
    # And it survives settling again, and a round trip through the manifest.
    final.settle()
    assert "SESSION.RUN_FAILED" in [d.code for d in final.diagnostics]
    assert "SESSION.RUN_FAILED" in [
        d["code"]
        for d in json.loads((project.root / "titan.project.json").read_text())
        ["runs"][-1]["diagnostics"]
    ]


def test_a_scientific_blocker_is_blocked_and_an_operational_one_is_failed():
    """The distinction is the whole of the failed/blocked decision."""
    scientific = RunRecord(run_id="a", step="build", state="running")
    scientific.diagnostics.append(_diag("STRUCTURE.AMBIGUOUS_IDENTITY", "critical"))
    scientific.settle()

    operational = RunRecord(run_id="b", step="build", state="running")
    operational.diagnostics.append(_diag("ARTIFACT.HASH_MISMATCH", "critical"))
    operational.settle()

    assert scientific.state == "blocked"
    assert operational.state == "failed"


def test_a_blocked_run_is_not_asked_for_artifacts(tmp_path):
    """It stopped for a scientific reason; demanding its output would mislabel it.

    A user told `failed` looks for a broken tool. The step ran correctly and
    reached a conclusion — the conclusion is that the pipeline stops here.
    """
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    project.append_diagnostic(
        record.run_id,
        Diagnostic(code="STRUCTURE.MERGE_HAZARD", severity="critical",
                   title="t", source="s"),
    )
    final = project.finish_run(record.run_id)

    assert final.state == "blocked"
    assert not final.artifacts


def test_cancellation_outranks_a_satisfied_contract(tmp_path, artifact_bank):
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    stage_artifacts(project, record, artifact_bank)
    project.mark_cancelled(record.run_id)
    assert project.finish_run(record.run_id).state == "cancelled"


def test_warning_requires_verified_artifacts_too(tmp_path, artifact_bank):
    """A warning is a *result* with findings, so the result has to exist."""
    project = Project.create(tmp_path / "p")

    with_files = complete_run(
        project, "inspect", artifact_bank,
        diagnostics=[Diagnostic(code="X.Y", severity="warning", title="t", source="s")],
    )
    assert with_files.state == "warning"

    without = project.start_run("inspect")
    project.append_diagnostic(
        without.run_id,
        Diagnostic(code="X.Y", severity="warning", title="t", source="s"),
    )
    assert project.finish_run(without.run_id).state == "failed"


# ------------------------------------------------------- the mutation API


def test_finish_run_refuses_the_old_call_styles(tmp_path):
    """The migration has to be loud. A silently-ignored keyword is worse than
    the bug it was hiding — it looks like the call still works."""
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")

    with pytest.raises(TypeError):
        project.finish_run(record.run_id, diagnostics=[])
    with pytest.raises(TypeError):
        project.finish_run(record.run_id, artifacts=[])
    with pytest.raises(TypeError):
        project.finish_run(record.run_id, cancelled=True)
    with pytest.raises(TypeError):
        project.finish_run(record.run_id, tools=[])


def test_the_mutation_api_appends_and_never_replaces(tmp_path):
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")

    project.append_diagnostic(record.run_id, _diag("A.ONE", "info"))
    project.extend_diagnostics(
        record.run_id, [_diag("A.TWO", "info"), _diag("A.THREE", "info")]
    )
    project.append_diagnostic(record.run_id, _diag("A.FOUR", "info"))

    assert [d.code for d in record.diagnostics] == [
        "A.ONE", "A.TWO", "A.THREE", "A.FOUR",
    ], "order is content: detectors report in the order they ran"

    # Finishing preserves every one of them, and adds the contract's own.
    final = project.finish_run(record.run_id)
    assert [d.code for d in final.diagnostics][:4] == [
        "A.ONE", "A.TWO", "A.THREE", "A.FOUR",
    ]


def test_the_mutation_api_validates_types(tmp_path):
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")

    with pytest.raises(TypeError):
        project.add_artifact(record.run_id, {"kind": "inspection_report"})
    with pytest.raises(TypeError):
        project.extend_artifacts(record.run_id, ["/x/y.json"])
    with pytest.raises(TypeError):
        project.set_progress(record.run_id, "half")
    with pytest.raises(TypeError):
        project.mark_execution_failed(record.run_id, 17)


def test_a_mutation_on_an_unknown_run_is_an_error_not_a_no_op(tmp_path):
    """A silent no-op means a diagnostic never reached the record, and the run
    finishes looking clean."""
    project = Project.create(tmp_path / "p")
    for call in (
        lambda: project.append_diagnostic("nope", _diag("A.B", "info")),
        lambda: project.extend_diagnostics("nope", []),
        lambda: project.set_progress("nope", 0.5),
        lambda: project.mark_cancelled("nope"),
        lambda: project.mark_execution_failed("nope", RuntimeError("x")),
    ):
        with pytest.raises(UnknownRun):
            call()


def test_set_progress_clamps_rather_than_refusing(tmp_path):
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    project.set_progress(record.run_id, 2.5, "overshoot")
    assert record.progress == 1.0
    project.set_progress(record.run_id, -1)
    assert record.progress == 0.0
    assert record.progress_label == "overshoot", "an empty label does not erase one"


def test_finish_run_returns_the_record_the_project_holds(tmp_path, artifact_bank):
    """Not a copy and not a rebuild: the reply and the manifest are one thing."""
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    stage_artifacts(project, record, artifact_bank)

    final = project.finish_run(record.run_id)

    assert final is record
    assert final is project.run_by_id(record.run_id)
    assert final is project.latest("inspect")

    on_disk = json.loads((project.root / "titan.project.json").read_text())
    assert on_disk["runs"][-1]["state"] == final.state
    assert on_disk["runs"][-1]["artifact_contract_validated"] is True


# ------------------------------------------------------- the contract itself


def test_the_contracts_name_what_the_slice_promised():
    inspect = contract_for("inspect")
    prepare = contract_for("prepare")

    assert [k.value for k in inspect.required_artifact_kinds] == [
        "inspection_report", "inspection_scene",
    ]
    assert [k.value for k in prepare.required_artifact_kinds] == [
        "prepared_structure", "preparation_mapping",
        "applied_operations", "preparation_provenance",
    ]
    # Off by default, and off everywhere. Turning it on has to be a diff.
    for contract in (inspect, prepare):
        assert contract.allow_empty_artifacts is False
        assert contract.validators, f"{contract.stage} declares no schema check"


@pytest.mark.parametrize(
    "break_it,expected_code",
    [
        (lambda p: p.unlink(), "ARTIFACT.MISSING"),
        (lambda p: p.write_text(""), "ARTIFACT.EMPTY"),
        (lambda p: p.write_text("{}" + " " * 40), "ARTIFACT.HASH_MISMATCH"),
    ],
)
def test_the_contract_reads_the_file_back(tmp_path, artifact_bank, break_it, expected_code):
    """Recorded is not produced. Every one of these passes an existence check."""
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    stage_artifacts(project, record, artifact_bank)

    break_it(Path(record.artifacts[0].path))
    final = project.finish_run(record.run_id)

    assert final.state == "failed"
    assert expected_code in [d.code for d in final.diagnostics], [
        d.code for d in final.diagnostics
    ]


def test_an_artifact_outside_the_project_is_refused(tmp_path, artifact_bank):
    """A project that references a file it does not own cannot be moved."""
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    stage_artifacts(project, record, artifact_bank)

    outside = tmp_path / "elsewhere.json"
    outside.write_text((artifact_bank / "inspection.json").read_text())
    project.add_artifact(
        record.run_id,
        artifact_record(
            kind=ArtifactKind.INSPECTION_REPORT, path=outside, stage="inspect",
            run_id=record.run_id, description="smuggled",
        ),
    )

    final = project.finish_run(record.run_id)
    assert final.state == "failed"
    assert "ARTIFACT.OUTSIDE_PROJECT" in [d.code for d in final.diagnostics]


def test_two_artifacts_of_one_kind_are_ambiguous_not_first_wins(tmp_path, artifact_bank):
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    stage_artifacts(project, record, artifact_bank)

    duplicate = project.root / "runs" / record.run_id / "inspection.copy.json"
    duplicate.write_text((artifact_bank / "inspection.json").read_text())
    project.add_artifact(
        record.run_id,
        artifact_record(
            kind=ArtifactKind.INSPECTION_REPORT, path=duplicate, stage="inspect",
            run_id=record.run_id, description="a second report",
        ),
    )

    final = project.finish_run(record.run_id)
    assert final.state == "failed"
    assert "ARTIFACT.AMBIGUOUS_KIND" in [d.code for d in final.diagnostics]


def test_an_artifact_claiming_another_run_is_refused(tmp_path, artifact_bank):
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    directory = project.root / "runs" / record.run_id
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "inspection.json"
    path.write_text((artifact_bank / "inspection.json").read_text())

    project.add_artifact(
        record.run_id,
        artifact_record(
            kind=ArtifactKind.INSPECTION_REPORT, path=path, stage="inspect",
            run_id="someone-else", description="claimed by another run",
        ),
    )
    final = project.finish_run(record.run_id)
    assert "ARTIFACT.PRODUCER_MISMATCH" in [d.code for d in final.diagnostics]
    assert final.state == "failed"


def test_artifact_record_refuses_to_describe_a_file_that_is_not_there(tmp_path):
    with pytest.raises(FileNotFoundError):
        artifact_record(
            kind=ArtifactKind.INSPECTION_REPORT, path=tmp_path / "absent.json",
            stage="inspect", run_id="r", description="",
        )


def test_the_contract_hash_reads_the_whole_file(tmp_path):
    """`hash_file` reads a 1 MiB prefix; a contract's claim is about the bytes.

    A file whose first megabyte is unchanged and whose tail was rewritten is a
    different artifact, and the invalidation hash cannot see it.
    """
    from titan.session.project import hash_file

    path = tmp_path / "big.bin"
    payload = b"a" * (2 * 1024 * 1024)
    path.write_bytes(payload)
    prefix_hash, full_hash = hash_file(path), sha256_of(path)

    path.write_bytes(payload[:-1] + b"b")
    assert hash_file(path) == prefix_hash, "the prefix hash cannot see the tail"
    assert sha256_of(path) != full_hash


# ------------------------------------------------------- require_artifact


def test_require_artifact_hands_over_the_current_inspection(tmp_path, artifact_bank):
    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM\n")
    project = Project.create(tmp_path / "p")
    project.set_structure(structure)
    record = complete_run(
        project, "inspect", artifact_bank, input_paths={"structure": structure}
    )

    artifact = project.require_artifact(
        kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect",
    )
    assert artifact.producer_run_id == record.run_id
    assert artifact.kind == "inspection_report"


@pytest.mark.parametrize("state", ["stale", "blocked", "failed", "cancelled"])
def test_require_artifact_refuses_a_run_in_a_state_nothing_may_consume(
    tmp_path, artifact_bank, state
):
    """`_latest_artifact` never looked at the state at all."""
    project = Project.create(tmp_path / "p")
    record = complete_run(project, "inspect", artifact_bank)
    record.state = state

    with pytest.raises(ArtifactUnavailable) as raised:
        project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
        )
    assert state in str(raised.value)


def test_require_artifact_refuses_a_file_edited_after_the_run(tmp_path, artifact_bank):
    project = Project.create(tmp_path / "p")
    record = complete_run(project, "inspect", artifact_bank)
    report = next(
        a for a in record.artifacts if a.kind == "inspection_report"
    )
    Path(report.path).write_text(Path(report.path).read_text() + "\n")

    with pytest.raises(ArtifactUnavailable) as raised:
        project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
        )
    assert "changed after" in str(raised.value)


def test_require_artifact_refuses_when_the_inputs_moved(tmp_path, artifact_bank):
    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM\n")
    project = Project.create(tmp_path / "p")
    project.set_structure(structure)
    complete_run(
        project, "inspect", artifact_bank, input_paths={"structure": structure}
    )
    structure.write_text("ATOM\nREMARK edited\n")

    with pytest.raises(ArtifactUnavailable):
        project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect",
            require_current_inputs=True,
        )


def test_require_artifact_never_falls_back_to_an_older_run(tmp_path, artifact_bank):
    """The latest run is the project's answer to "which inspection is current".

    Falling back to an older one would hand over a plan describing a structure
    the project has moved past — which is exactly what selecting by "first match
    walking backwards" could do.
    """
    project = Project.create(tmp_path / "p")
    good = complete_run(project, "inspect", artifact_bank)
    later = project.start_run("inspect")
    project.finish_run(later.run_id)          # produced nothing -> failed

    assert good.state == "passed"
    assert later.state == "failed"
    with pytest.raises(ArtifactUnavailable):
        project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
        )


def test_require_artifact_refuses_two_of_a_kind_rather_than_choosing(
    tmp_path, artifact_bank
):
    project = Project.create(tmp_path / "p")
    record = complete_run(project, "inspect", artifact_bank)
    duplicate = project.root / "runs" / record.run_id / "second.json"
    duplicate.write_text((artifact_bank / "inspection.json").read_text())
    project.add_artifact(
        record.run_id,
        artifact_record(
            kind=ArtifactKind.INSPECTION_REPORT, path=duplicate, stage="inspect",
            run_id=record.run_id, description="",
        ),
    )
    record.state = "passed"                   # force the ambiguity into view

    with pytest.raises(ArtifactAmbiguous):
        project.require_artifact(
            kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
        )


def test_require_artifact_does_not_match_on_name_extension_or_mtime(
    tmp_path, artifact_bank
):
    """A file named `inspection.json` that no run recorded is not an artifact."""
    project = Project.create(tmp_path / "p")
    record = complete_run(project, "inspect", artifact_bank)

    decoy = project.root / "runs" / record.run_id / "inspection.json.bak"
    decoy.write_text((artifact_bank / "inspection.json").read_text())

    artifact = project.require_artifact(
        kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
    )
    assert Path(artifact.path).name == "inspection.json"
    assert str(decoy) != artifact.path


# ------------------------------------------------------------ legacy runs


def _legacy_manifest(project: Project) -> None:
    """Rewrite the manifest as an older build would have written it.

    Deliberately built by editing the JSON rather than by constructing a
    `RunRecord`: the point is a file on disk from before these fields existed.
    """
    path = project.root / "titan.project.json"
    data = json.loads(path.read_text())
    for run in data["runs"]:
        run["lifecycle_version"] = 0
        run["artifact_contract_validated"] = False
        run["settled_by_version"] = ""
        run["artifact_validation"] = None
        for artifact in run["artifacts"]:
            # The kind strings an older build wrote.
            artifact["kind"] = {
                "inspection_report": "inspection", "inspection_scene": "scene",
            }.get(artifact["kind"], artifact["kind"])
    path.write_text(json.dumps(data, indent=2))


def test_a_legacy_run_whose_artifacts_survive_is_revalidated(tmp_path, artifact_bank):
    project = Project.create(tmp_path / "p")
    complete_run(project, "inspect", artifact_bank)
    project.save()
    _legacy_manifest(project)

    reopened = Project.open(tmp_path / "p")
    run = reopened.latest("inspect")

    assert run.state == "passed", "history is not rewritten"
    assert run.lifecycle_version == LIFECYCLE_VERSION
    assert run.artifact_contract_validated, "its artifacts are still on disk"
    assert run.settled_by_version.startswith("migration/")
    # The legacy kind strings still resolve, without being rewritten on disk.
    assert {a.kind for a in run.artifacts} == {"inspection", "scene"}
    assert reopened.require_artifact(
        kind=ArtifactKind.INSPECTION_REPORT, producer_stage="inspect"
    )


def test_a_legacy_run_whose_artifacts_are_gone_is_marked_unverified(
    tmp_path, artifact_bank
):
    """Not retroactively failed. It may well have been correct; nothing knows."""
    project = Project.create(tmp_path / "p")
    record = complete_run(project, "inspect", artifact_bank)
    project.save()
    _legacy_manifest(project)
    for artifact in record.artifacts:
        Path(artifact.path).unlink()

    reopened = Project.open(tmp_path / "p")
    run = reopened.latest("inspect")

    assert run.state == "passed", "the recorded state is left as it was found"
    assert not run.artifact_contract_validated
    assert "SESSION.LEGACY_RUN_UNVERIFIED" in [d.code for d in run.diagnostics]
    assert run in reopened.unverified_runs()

    # And nothing downstream will consume it.
    allowed, reason = reopened.can_run("prepare")
    assert not allowed
    assert "never been verified" in reason


def test_migration_does_not_run_twice(tmp_path, artifact_bank):
    project = Project.create(tmp_path / "p")
    record = complete_run(project, "inspect", artifact_bank)
    project.save()
    _legacy_manifest(project)
    for artifact in record.artifacts:
        Path(artifact.path).unlink()

    reopened = Project.open(tmp_path / "p")
    codes = [d.code for d in reopened.latest("inspect").diagnostics]
    reopened.migrate_runs()
    reopened.migrate_runs()

    assert [d.code for d in reopened.latest("inspect").diagnostics] == codes


def test_migration_leaves_history_alone_for_pending_and_running(tmp_path):
    project = Project.create(tmp_path / "p")
    running = project.start_run("inspect")
    touched = project.migrate_runs()
    assert running not in touched
    assert running.state == "running"


# ------------------------------------------------------------------ helpers


def _diag(code: str, severity: str) -> DiagnosticRecord:
    """A wire diagnostic. `record.diagnostics` holds these, never domain objects.

    Pydantic does not coerce on `list.append`, so a `Diagnostic` pushed straight
    onto the list stays a `Diagnostic` and every `.operational` read raises. The
    project's mutation API converts; anything touching the list directly — which
    is only these tests, exercising `settle` in isolation — has to too.
    """
    return DiagnosticRecord(
        code=code, severity=severity, title=code, source="tests",
    )
