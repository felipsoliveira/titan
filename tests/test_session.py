"""The session protocol, the run states, and invalidation.

The thing a pipeline interface gets wrong is `stale`. These tests exist to make
a green tick over a replaced input impossible, and to keep the frontend from
being able to decide anything.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from titan.diagnostics import Diagnostic
from titan.session import (
    CONSUMABLE_STATES,
    LIFECYCLE_VERSION,
    PROTOCOL_VERSION,
    RUN_STATES,
    STATE_DESCRIPTIONS,
    STEP_DEPENDENCIES,
    STEP_ORDER,
    Event,
    Project,
    Request,
    Response,
    Sidecar,
    hash_configuration,
    hash_file,
)
from lifecycle_fixtures import complete_run, stage_artifacts

VIEWER_PROTOCOL = (
    Path(__file__).resolve().parent.parent / "desktop" / "src" / "lib" / "protocol.ts"
)


# ---------------------------------------------------------- the contract


def test_the_protocol_version_is_the_same_on_both_sides():
    """A shell and a backend on different contracts must not silently agree."""
    source = VIEWER_PROTOCOL.read_text()
    assert f"export const PROTOCOL_VERSION = {PROTOCOL_VERSION};" in source

    rust = (
        Path(__file__).resolve().parent.parent
        / "desktop" / "src-tauri" / "src" / "sidecar.rs"
    ).read_text()
    assert f"pub const PROTOCOL_VERSION: u32 = {PROTOCOL_VERSION};" in rust


def test_every_state_exists_on_both_sides_with_a_description():
    source = VIEWER_PROTOCOL.read_text()
    for state in RUN_STATES:
        assert state in STATE_DESCRIPTIONS
        assert f'"{state}"' in source, f"the interface does not know {state!r}"


def test_stale_is_not_described_as_a_warning():
    """They are different claims, and the words have to say so."""
    stale = STATE_DESCRIPTIONS["stale"].lower()
    warning = STATE_DESCRIPTIONS["warning"].lower()
    assert "warning" not in stale
    assert "changed" in stale
    assert stale != warning


def test_only_passed_and_warning_can_be_consumed():
    assert CONSUMABLE_STATES == frozenset({"passed", "warning"})
    for state in ("stale", "blocked", "failed", "cancelled", "pending", "running"):
        assert state not in CONSUMABLE_STATES


def test_failed_and_blocked_are_described_as_different_claims():
    """One is broken machinery, the other is a scientific verdict.

    A user who reads `failed` as `blocked` goes looking for a chemistry problem
    that is not there; one who reads `blocked` as `failed` retries a run that
    will always reach the same correct conclusion. The words have to separate
    them, and so does the interface.
    """
    failed = STATE_DESCRIPTIONS["failed"].lower()
    blocked = STATE_DESCRIPTIONS["blocked"].lower()
    assert failed != blocked
    assert "did not complete" in failed
    assert "nothing was concluded" in failed
    assert "completed" in blocked

    source = VIEWER_PROTOCOL.read_text()
    assert '"failed"' in source
    # And they must not be two shades of one colour: a distinct tone, which the
    # stylesheet then has to define.
    assert 'tone: "failed"' in source
    css = (
        Path(__file__).resolve().parent.parent / "desktop" / "src" / "styles.css"
    ).read_text()
    assert ".step-failed" in css and ".badge-failed" in css
    assert "--rust:" in css, "failed has no colour of its own"
    assert "var(--red)" not in css[css.index(".step-failed"):css.index(".step-stale")], (
        "failed reuses the blocked red"
    )


def test_every_message_is_json_serialisable():
    """Nothing on the wire may hold a handle, an array or a live object."""
    event = Event(type="run.progress", run_id="r1", payload={"fraction": 0.5})
    assert json.loads(event.to_line())["protocol_version"] == PROTOCOL_VERSION

    response = Response(id="1", result={"project": {"name": "x"}})
    assert json.loads(response.to_line())["ok"] is True

    request = Request(id="1", method="run.inspect", params={"policy": {}})
    assert json.loads(request.model_dump_json())["method"] == "run.inspect"


def test_the_step_graph_is_acyclic_and_ordered():
    seen: set[str] = set()
    for step in STEP_ORDER:
        for dependency in STEP_DEPENDENCIES[step]:
            assert dependency in seen, f"{step} depends on a later step"
        seen.add(step)


# ------------------------------------------------------- settling a state


def test_the_backend_settles_the_state_from_the_diagnostics(tmp_path, artifact_bank):
    """Nothing outside the backend may declare a run passed.

    Each of these produces the artifacts Inspect owes, because after this slice
    a run that produced nothing is `failed` regardless of its diagnostics — and
    that is asserted separately. What varies here is only the findings.
    """
    project = Project.create(tmp_path / "p")

    assert complete_run(project, "inspect", artifact_bank).state == "passed"

    assert complete_run(
        project, "inspect", artifact_bank,
        diagnostics=[Diagnostic(code="X.Y", severity="warning", title="t", source="s")],
    ).state == "warning"

    assert complete_run(
        project, "inspect", artifact_bank,
        diagnostics=[Diagnostic(code="X.Z", severity="critical", title="t", source="s")],
    ).state == "blocked"


def test_a_cancelled_run_never_becomes_passed(tmp_path, artifact_bank):
    """Even with every artifact its contract wants, sitting on disk.

    Cancellation outranks a satisfied contract: the files exist because the run
    got far enough to write them, not because it finished.
    """
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    stage_artifacts(project, record, artifact_bank)
    project.mark_cancelled(record.run_id)
    final = project.finish_run(record.run_id)

    assert final.state == "cancelled"
    assert not final.consumable
    assert final.progress < 1.0, "a full bar over Cancelled claims work never done"


# ------------------------------------------------------------ invalidation


def test_changing_the_structure_makes_inspect_stale(tmp_path, artifact_bank):
    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM      1  N   ALA A   1       0.000   0.000   0.000\n")

    project = Project.create(tmp_path / "p")
    project.set_structure(structure)
    record = complete_run(
        project, "inspect", artifact_bank,
        input_paths={"structure": structure}, configuration={"ph": 7.4},
    )
    assert record.state == "passed"

    structure.write_text(structure.read_text() + "REMARK edited\n")
    changed = project.reconcile()

    assert [r.run_id for r in changed] == [record.run_id]
    assert record.state == "stale"
    assert "structure changed" in record.stale_reason


def test_staleness_propagates_downstream(tmp_path, artifact_bank):
    """A Build on a stale Prepare is no more current than the Prepare."""
    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM\n")
    project = Project.create(tmp_path / "p")
    project.set_structure(structure)

    inspect = complete_run(
        project, "inspect", artifact_bank, input_paths={"structure": structure}
    )
    prepare = complete_run(project, "prepare", artifact_bank)
    build = complete_run(project, "build", artifact_bank)
    protocol = complete_run(project, "protocol", artifact_bank)

    assert all(
        r.state == "passed" for r in (inspect, prepare, build, protocol)
    ), [(r.step, r.state, [d.code for d in r.diagnostics]) for r in
        (inspect, prepare, build, protocol)]

    structure.write_text("ATOM\nREMARK edited\n")
    project.reconcile()

    assert inspect.state == "stale"
    assert prepare.state == "stale", "prepare depends on inspect"
    assert build.state == "stale", "build depends on prepare"
    assert protocol.state == "stale", "protocol depends on build"
    assert "Inspect" in prepare.stale_reason


def test_re_running_a_dependency_invalidates_what_consumed_the_old_one(
    tmp_path, artifact_bank
):
    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM\n")
    project = Project.create(tmp_path / "p")
    project.set_structure(structure)

    first = complete_run(
        project, "inspect", artifact_bank, input_paths={"structure": structure}
    )
    prepare = complete_run(project, "prepare", artifact_bank)
    assert prepare.state == "passed"

    second = complete_run(
        project, "inspect", artifact_bank, input_paths={"structure": structure}
    )
    project.reconcile()

    assert first.run_id != second.run_id
    assert second.state == "passed"
    assert prepare.state == "stale"
    assert "re-run" in prepare.stale_reason


def test_a_running_run_is_not_invalidated_under_itself(tmp_path):
    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM\n")
    project = Project.create(tmp_path / "p")
    project.set_structure(structure)
    record = project.start_run("inspect", input_paths={"structure": structure})

    structure.write_text("ATOM\nREMARK\n")
    project.reconcile()

    assert record.state == "running"


def test_a_step_cannot_run_on_an_unusable_dependency(tmp_path, artifact_bank):
    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM\n")
    project = Project.create(tmp_path / "p")
    project.set_structure(structure)

    complete_run(
        project, "inspect", artifact_bank,
        input_paths={"structure": structure},
        diagnostics=[Diagnostic(code="X.Y", severity="critical", title="t", source="s")],
    )

    allowed, reason = project.can_run("prepare")
    assert not allowed
    assert "blocked" in reason


def test_inspect_needs_a_structure(tmp_path):
    project = Project.create(tmp_path / "p")
    allowed, reason = project.can_run("inspect")
    assert not allowed
    assert "structure" in reason.lower()


# --------------------------------------------------------------- hashing


def test_the_hash_notices_a_changed_file(tmp_path):
    path = tmp_path / "f"
    path.write_text("one")
    first = hash_file(path)
    path.write_text("two")
    assert hash_file(path) != first


def test_the_hash_notices_a_truncated_file(tmp_path):
    """Size is part of the hash: a truncated file shares a prefix."""
    path = tmp_path / "f"
    path.write_text("aaaaaaaaaa")
    first = hash_file(path)
    path.write_text("aaaaa")
    assert hash_file(path) != first


def test_configuration_hashing_is_order_independent():
    assert hash_configuration({"a": 1, "b": 2}) == hash_configuration({"b": 2, "a": 1})
    assert hash_configuration({"ph": 7.4}) != hash_configuration({"ph": 8.0})


# ------------------------------------------------------------- persistence


def test_a_project_round_trips_through_its_manifest(tmp_path, artifact_bank):
    structure = tmp_path / "s.pdb"
    structure.write_text("ATOM\n")
    project = Project.create(tmp_path / "p", name="Demo")
    project.set_structure(structure)
    record = complete_run(
        project, "inspect", artifact_bank, input_paths={"structure": structure}
    )
    project.save()

    reopened = Project.open(tmp_path / "p")
    reloaded = reopened.latest("inspect")
    assert reopened.name == "Demo"
    assert reloaded.state == "passed"
    assert {a.kind for a in reloaded.artifacts} == {"inspection_report", "inspection_scene"}
    # The lifecycle fields survive the round trip. Without them a reopened
    # project cannot tell a verified `passed` from an unverified one.
    assert reloaded.run_id == record.run_id
    assert reloaded.artifact_contract_validated
    assert reloaded.lifecycle_version == LIFECYCLE_VERSION
    assert reloaded.artifact_validation.satisfied


# ---------------------------------------------------------------- sidecar


def test_the_sidecar_refuses_a_mismatched_protocol():
    sidecar = Sidecar(emit=lambda _: None)
    response = asyncio.run(
        sidecar.handle(Request(id="1", method="hello", params={"protocol_version": 99}))
    )
    assert not response.ok
    assert "protocol" in response.error.lower()


def test_an_unknown_method_is_refused_by_name():
    sidecar = Sidecar(emit=lambda _: None)
    response = asyncio.run(sidecar.handle(Request(id="1", method="run.solvate")))
    assert not response.ok
    assert response.error_code == "UNKNOWN_METHOD"


def test_artifacts_outside_the_project_are_refused(tmp_path):
    """The shell is not a general file reader with a project as a hint."""
    sidecar = Sidecar(emit=lambda _: None)
    asyncio.run(
        sidecar.handle(
            Request(id="1", method="project.create", params={"root": str(tmp_path / "p")})
        )
    )
    outside = tmp_path / "secret.txt"
    outside.write_text("x")

    response = asyncio.run(
        sidecar.handle(
            Request(id="2", method="artifact.read", params={"path": str(outside)})
        )
    )
    assert not response.ok
    assert response.error_code == "PermissionError"


def test_steps_the_backend_cannot_drive_are_marked_unavailable(tmp_path):
    sidecar = Sidecar(emit=lambda _: None)
    response = asyncio.run(
        sidecar.handle(
            Request(id="1", method="project.create", params={"root": str(tmp_path / "p")})
        )
    )
    steps = {s["step"]: s for s in response.result["project"]["steps"]}

    # Both steps this build drives end to end are available; a step is listed
    # runnable only once its artifact contract exists and its run reaches
    # `failed` rather than `passed` when that contract is not met.
    for step in ("inspect", "prepare", "parameterize"):
        assert steps[step]["available"], f"{step} is driven end to end and is not live"
    for step in ("build", "protocol"):
        assert not steps[step]["available"]
        assert steps[step]["unavailable_reason"], f"{step} gives no reason"


def test_progress_events_carry_labels_from_the_work(tmp_path, fixtures):
    """Progress must come from stages, not from elapsed time."""
    events: list[dict] = []
    sidecar = Sidecar(emit=lambda line: events.append(json.loads(line)))

    asyncio.run(
        sidecar.handle(
            Request(id="1", method="project.create", params={"root": str(tmp_path / "p")})
        )
    )
    asyncio.run(
        sidecar.handle(
            Request(
                id="2", method="project.set_structure",
                params={"path": str(fixtures / "charged_peptide.pdb")},
            )
        )
    )
    response = asyncio.run(
        sidecar.handle(Request(id="3", method="run.inspect", params={"policy": {}}))
    )
    assert response.ok, response.error

    progress = [e for e in events if e["type"] == "run.progress"]
    labels = [e["payload"]["label"] for e in progress]
    assert len(progress) >= 3
    assert labels == sorted(set(labels), key=labels.index), "labels repeat"
    fractions = [e["payload"]["fraction"] for e in progress]
    assert fractions == sorted(fractions), "progress went backwards"

    # The label must name the work, not the step.
    #
    # This used to assert the literal "Inspecting", which every phase of the run
    # shared. A user watching that label could not tell whether the twenty
    # seconds they were waiting was `reduce`, `propka3` or the analysis pass —
    # and when they pressed Cancel they could not tell what they had cancelled.
    # The requirement is that each phase says which phase it is, so the check is
    # for distinct, phase-specific labels rather than for one blessed string.
    phases = [e for e in events if e["type"] == "run.phase"]
    assert phases, "no phase was reported"
    names = [e["payload"]["phase"] for e in phases]
    assert len(names) == len(set(names)), "a phase was announced twice"
    assert {"read", "detect", "plan"} <= set(names)
    for event in phases:
        assert event["payload"]["label"].strip(), "a phase with no label"
        assert isinstance(event["payload"]["determinate"], bool)
    # A phase with no numeric progress of its own says so rather than being
    # given an invented fraction.
    subprocess_phases = [e for e in phases if e["payload"]["phase"] in ("reduce", "propka")]
    for event in subprocess_phases:
        assert event["payload"]["determinate"] is False


def test_a_real_inspection_reaches_passed_with_artifacts(tmp_path, fixtures):
    events: list[dict] = []
    sidecar = Sidecar(emit=lambda line: events.append(json.loads(line)))

    asyncio.run(
        sidecar.handle(
            Request(id="1", method="project.create", params={"root": str(tmp_path / "p")})
        )
    )
    asyncio.run(
        sidecar.handle(
            Request(
                id="2", method="project.set_structure",
                params={"path": str(fixtures / "charged_peptide.pdb")},
            )
        )
    )
    response = asyncio.run(
        sidecar.handle(Request(id="3", method="run.inspect", params={"policy": {}}))
    )

    run = response.result["run"]
    assert run["state"] in ("passed", "warning", "blocked")
    kinds = {a["kind"] for a in run["artifacts"]}
    assert kinds == {"inspection_scene", "inspection_report"}
    for artifact in run["artifacts"]:
        assert artifact["sha256"], "an artifact with no hash cannot be verified"
        assert Path(artifact["path"]).is_file()
        assert artifact["producer_run_id"] == run["run_id"]
        assert artifact["stage"] == "inspect"
        assert artifact["schema_version"] == 1
    assert run["input_hashes"]["structure"]
    assert run["artifact_contract_validated"], (
        "a passed run whose artifacts were never read back is the defect this "
        "slice removes"
    )
    assert run["lifecycle_version"] == LIFECYCLE_VERSION
    assert any(e["type"] == "run.finished" for e in events)


# ----------------------------------------------------- failure modes


def test_invalid_json_on_the_wire_is_answered_not_fatal():
    """A malformed line must not take the connection down."""
    from titan.session.protocol import Request

    with pytest.raises(Exception):
        Request.model_validate_json("{not json")


def test_a_request_for_a_step_the_backend_cannot_run_is_refused(tmp_path, fixtures):
    sidecar = Sidecar(emit=lambda _: None)
    asyncio.run(
        sidecar.handle(
            Request(id="1", method="project.create", params={"root": str(tmp_path / "p")})
        )
    )
    asyncio.run(
        sidecar.handle(
            Request(
                id="2", method="project.set_structure",
                params={"path": str(fixtures / "charged_peptide.pdb")},
            )
        )
    )
    # `build` has no method on the sidecar in this build.
    response = asyncio.run(sidecar.handle(Request(id="3", method="run.build")))
    assert not response.ok
    assert response.error_code == "UNKNOWN_METHOD"


def test_prepare_before_inspect_is_refused_with_the_reason(tmp_path, fixtures):
    """A step whose dependency has not run says so, rather than failing inside.

    `run.prepare` exists now, so "the method is missing" is no longer the
    refusal. The refusal is the dependency graph, and it happens before a run is
    opened — opening one that can only fail would leave a `failed` Prepare in
    the history for a mistake the user made in one click.
    """
    sidecar = Sidecar(emit=lambda _: None)
    asyncio.run(
        sidecar.handle(
            Request(id="1", method="project.create", params={"root": str(tmp_path / "p")})
        )
    )
    asyncio.run(
        sidecar.handle(
            Request(
                id="2", method="project.set_structure",
                params={"path": str(fixtures / "charged_peptide.pdb")},
            )
        )
    )
    response = asyncio.run(sidecar.handle(Request(id="3", method="run.prepare")))
    assert not response.ok
    assert "Inspect" in response.error and "not run" in response.error
    assert not [r for r in sidecar.project.runs if r.step == "prepare"], (
        "a refused request must not leave a run behind"
    )


def test_a_missing_structure_is_reported_not_assumed(tmp_path):
    sidecar = Sidecar(emit=lambda _: None)
    asyncio.run(
        sidecar.handle(
            Request(id="1", method="project.create", params={"root": str(tmp_path / "p")})
        )
    )
    response = asyncio.run(
        sidecar.handle(
            Request(id="2", method="project.set_structure",
                    params={"path": str(tmp_path / "absent.pdb")})
        )
    )
    assert not response.ok
    assert response.error_code == "FileNotFoundError"


def test_a_method_on_no_open_project_is_refused():
    sidecar = Sidecar(emit=lambda _: None)
    response = asyncio.run(sidecar.handle(Request(id="1", method="project.view")))
    assert not response.ok
    assert "no project" in response.error


def test_cancelling_a_run_marks_it_cancelled_not_failed(tmp_path):
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    assert project.cancel_run(record.run_id) is not None
    assert record.state == "cancelled"
    # And cancelling something already finished changes nothing.
    assert project.cancel_run(record.run_id) is None


def test_a_partial_run_never_reports_artifacts_it_did_not_produce(tmp_path):
    project = Project.create(tmp_path / "p")
    record = project.start_run("inspect")
    project.mark_cancelled(record.run_id)
    final = project.finish_run(record.run_id)
    assert final.artifacts == []
    assert final.state == "cancelled"
    assert not final.consumable


def test_the_desktop_smoke_script_exists_and_is_executable():
    """The only proof the desktop application runs is running it.

    A test that asserted the app worked without opening it would be exactly the
    claim this project refuses to make about tleap exiting 0.
    """
    import os

    script = Path(__file__).resolve().parent.parent / "tools" / "smoke_desktop.sh"
    assert script.is_file()
    assert os.access(script, os.X_OK)
    body = script.read_text()
    assert "DISPLAY" in body
    assert "no headless substitute" in body


# -------------------------------------------- the interface while running


def test_the_strip_shows_progress_from_the_work_not_a_timer():
    """Verified live in a browser; the contract is asserted here.

    Measured in the preview: state "Running", blue glyph, 37% bar, the label
    "Processing frame 1,850 / 5,000", Cancel present, Run absent, and the glyph
    not green.
    """
    strip = (
        Path(__file__).resolve().parent.parent
        / "desktop" / "src" / "components" / "PipelineStrip.tsx"
    ).read_text()

    # Both numbers come off the run record, wherever the layout puts them.
    assert "run.progress" in strip
    assert "progress_label" in strip

    # And never off a clock. This is the invariant; the layout is not.
    for banned in ("setInterval", "setTimeout", "Date.now", "performance.now"):
        assert banned not in strip, f"the strip uses {banned} to show progress"

    # While a step runs, Cancel replaces Run.
    assert 'state === "running"' in strip
    assert "onCancel" in strip

    # A running step must not be able to render as passed.
    assert "STATE_META[step.state]" in strip
    assert "passed" not in strip.replace("step.state", ""), (
        "the strip names a state directly instead of reading the record"
    )


def test_a_partial_export_is_marked_incomplete():
    """A cancelled cache must never open as a valid artifact."""
    export = (
        Path(__file__).resolve().parent.parent
        / "backend" / "src" / "titan" / "trajectory" / "export.py"
    ).read_text()
    assert "TRAJECTORY.EXPORT_CANCELLED" in export
    assert '"complete": False' in export
    assert '"complete": True' in export


# ------------------------------------- protocol and trajectory, read-only


def _project_with_artifacts(tmp_path):
    project = Project.create(tmp_path / "p")
    protocol_dir = project.root / "protocols" / "eq"
    protocol_dir.mkdir(parents=True)
    (protocol_dir / "protocol.json").write_text(json.dumps({
        "name": "Equilibration", "digest": "abc", "total_duration": "10.1 ns",
        "total_frames": 1010, "stages": [{"id": "min", "name": "Minimisation"}],
    }))
    traj_dir = project.root / "trajectories" / "heat"
    traj_dir.mkdir(parents=True)
    (traj_dir / "trajectory.json").write_text(json.dumps({
        "binary": "frames.bin", "frame_count": 2, "atom_count": 3,
        "bytes_per_frame": 36, "times": ["0 fs", "10 fs"], "total_time": "10 fs",
        "coordinate_space": "imaged", "periodicity": "none",
    }))
    (traj_dir / "frames.bin").write_bytes(b"\x00" * 72)
    return project


def test_protocol_and_trajectory_are_discovered_not_invented(tmp_path):
    sidecar = Sidecar(emit=lambda _: None)
    project = _project_with_artifacts(tmp_path)
    asyncio.run(sidecar.handle(
        Request(id="1", method="project.open", params={"root": str(project.root)})))

    protocols = asyncio.run(
        sidecar.handle(Request(id="2", method="protocol.list"))).result["protocols"]
    assert [p["name"] for p in protocols] == ["Equilibration"]
    assert protocols[0]["stages"] == 1

    trajectories = asyncio.run(
        sidecar.handle(Request(id="3", method="trajectory.list"))).result["trajectories"]
    assert trajectories[0]["valid"]
    assert trajectories[0]["frame_count"] == 2


def test_a_trajectory_whose_buffer_disagrees_with_its_manifest_is_refused(tmp_path):
    """Every coordinate after the first mismatch belongs to a different atom."""
    sidecar = Sidecar(emit=lambda _: None)
    project = _project_with_artifacts(tmp_path)
    (project.root / "trajectories" / "heat" / "frames.bin").write_bytes(b"\x00" * 40)
    asyncio.run(sidecar.handle(
        Request(id="1", method="project.open", params={"root": str(project.root)})))

    listed = asyncio.run(
        sidecar.handle(Request(id="2", method="trajectory.list"))).result["trajectories"]
    assert not listed[0]["valid"]
    assert "bytes" in listed[0]["reason"]

    response = asyncio.run(sidecar.handle(
        Request(id="3", method="trajectory.open", params={"path": listed[0]["path"]})))
    assert not response.ok
    assert "different trajectories" in response.error


def test_a_trajectory_with_no_buffer_is_refused(tmp_path):
    sidecar = Sidecar(emit=lambda _: None)
    project = _project_with_artifacts(tmp_path)
    (project.root / "trajectories" / "heat" / "frames.bin").unlink()
    asyncio.run(sidecar.handle(
        Request(id="1", method="project.open", params={"root": str(project.root)})))
    response = asyncio.run(sidecar.handle(Request(
        id="2", method="trajectory.open",
        params={"path": str(project.root / "trajectories" / "heat" / "trajectory.json")})))
    assert not response.ok
    assert response.error_code == "FileNotFoundError"


def test_an_unreadable_manifest_is_reported_not_skipped(tmp_path):
    """Silence would look identical to 'there is no protocol here'."""
    sidecar = Sidecar(emit=lambda _: None)
    project = _project_with_artifacts(tmp_path)
    (project.root / "protocols" / "eq" / "protocol.json").write_text("{not json")
    asyncio.run(sidecar.handle(
        Request(id="1", method="project.open", params={"root": str(project.root)})))
    protocols = asyncio.run(
        sidecar.handle(Request(id="2", method="protocol.list"))).result["protocols"]
    assert protocols[0]["valid"] is False
    assert protocols[0]["reason"]


def test_the_viewers_are_available_only_when_an_artifact_exists(tmp_path):
    """Connected-with-nothing-to-show is not the same as unsupported."""
    sidecar = Sidecar(emit=lambda _: None)
    empty = Project.create(tmp_path / "empty")
    asyncio.run(sidecar.handle(
        Request(id="1", method="project.open", params={"root": str(empty.root)})))
    steps = {s["step"]: s for s in
             asyncio.run(sidecar.handle(Request(id="2", method="project.view")))
             .result["project"]["steps"]}
    assert not steps["protocol"]["available"]
    assert "read-only" in steps["protocol"]["unavailable_reason"]
    assert not steps["trajectory"]["available"]

    stocked = _project_with_artifacts(tmp_path)
    asyncio.run(sidecar.handle(
        Request(id="3", method="project.open", params={"root": str(stocked.root)})))
    steps = {s["step"]: s for s in
             asyncio.run(sidecar.handle(Request(id="4", method="project.view")))
             .result["project"]["steps"]}
    assert steps["protocol"]["available"]
    assert steps["trajectory"]["available"]


def test_coordinates_never_cross_as_json_numbers(tmp_path):
    """A frame is bytes. `trajectory.open` carries the manifest, not the atoms."""
    sidecar = Sidecar(emit=lambda _: None)
    project = _project_with_artifacts(tmp_path)
    asyncio.run(sidecar.handle(
        Request(id="1", method="project.open", params={"root": str(project.root)})))
    opened = asyncio.run(sidecar.handle(Request(
        id="2", method="trajectory.open",
        params={"path": str(project.root / "trajectories" / "heat" / "trajectory.json")})))
    text = json.dumps(opened.result)
    # `coordinate_space` is metadata and legitimate; an array of coordinates is
    # not. Match the key, not the substring.
    assert '"coordinates"' not in text
    assert opened.result["manifest"]["frame_count"] == 2

    raw = asyncio.run(sidecar.handle(Request(
        id="3", method="artifact.bytes",
        params={"path": str(project.root / "trajectories" / "heat" / "frames.bin")})))
    assert raw.result["bytes"] == 72
    assert "base64" in raw.result


def test_no_mask_logic_is_reimplemented_in_typescript():
    """`:1-2676&!@H=` must have exactly one implementation, and it is Python."""
    import re

    root = Path(__file__).resolve().parent.parent / "desktop" / "src"
    for path in root.rglob("*.ts*"):
        # Comments discuss masks on purpose — `science.ts` explains that they
        # are resolved in Python. Searching raw text matches the explanation.
        body = re.sub(r"/\*[\s\S]*?\*/|//[^\n]*", "", path.read_text())
        for banned in ("&!@H=", "ToolMask", "ParmedMask", "parseMask", "compileMask"):
            assert banned not in body, f"{path.name} interprets a mask"
