"""Cancel must stop the work, not just the bookkeeping.

The defect this file exists to prevent is specific and was real: pressing Cancel
set a flag that the next *phase boundary* consulted, so a cancel during `reduce`
was honoured only once `reduce` had finished — which on a large structure is the
entire wait the user was trying to escape. The run then said "cancelled" while a
core was still busy.

So the tests below assert on the machine, not on the label. A real child process
is started, cancelled, and then checked for having actually died — including a
grandchild in the same process group, because `tleap` and `propka3` both spawn
helpers and signalling only the direct child leaves those running.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from titan.adapters.execution.runner import ToolRunner, _terminate
from titan.domain.cancellation import (
    NEVER_CANCELLED,
    CancelToken,
    Cancelled,
    _Registry,
)
from titan.session.protocol import Request
from titan.session.sidecar import Sidecar

FIXTURES = Path(__file__).parent / "fixtures"
STRUCTURE = "charged_peptide.pdb"


# ------------------------------------------------------------------- token


def test_a_token_fires_its_callbacks_once_and_only_once():
    token = CancelToken("r1")
    fired: list[int] = []
    token.on_cancel(lambda: fired.append(1))
    token.on_cancel(lambda: fired.append(2))

    token.cancel()
    token.cancel()  # pressing Cancel twice must not signal twice

    assert fired == [1, 2]


def test_a_callback_registered_after_cancellation_runs_immediately():
    """The race a user creates by cancelling between two phases.

    Without this, a subprocess started in the window between `cancel()` and its
    own registration is never told, and runs to completion under a run that has
    already been reported as cancelled.
    """
    token = CancelToken()
    token.cancel()
    fired: list[str] = []
    token.on_cancel(lambda: fired.append("late"))
    assert fired == ["late"]


def test_one_failing_terminator_does_not_stop_the_others():
    token = CancelToken()
    fired: list[str] = []

    def explodes() -> None:
        raise ProcessLookupError("already gone")

    token.on_cancel(explodes)
    token.on_cancel(lambda: fired.append("still ran"))
    token.cancel()
    assert fired == ["still ran"]


def test_the_cooperative_checkpoint_names_the_phase():
    token = CancelToken()
    token.enter("detect")
    token.raise_if_cancelled()  # not cancelled: no-op
    token.cancel("cancelled by request")
    with pytest.raises(Cancelled) as raised:
        token.raise_if_cancelled()
    assert raised.value.phase == "detect"


def test_the_never_cancelled_token_is_a_real_object_not_none():
    """So a callee never has to branch, and can never forget to check."""
    assert isinstance(NEVER_CANCELLED, CancelToken)
    assert NEVER_CANCELLED.cancelled is False
    NEVER_CANCELLED.raise_if_cancelled()


def test_a_registry_issues_a_fresh_token_so_a_run_can_be_repeated():
    """A cancelled run must be re-runnable.

    Reusing the old token would cancel the new run before it started, which is
    exactly the behaviour a user reads as "Cancel broke the step".
    """
    registry = _Registry()
    first = registry.issue("run-1")
    first.cancel()
    assert first.cancelled

    second = registry.issue("run-1")
    assert second is not first
    assert not second.cancelled


def test_cancelling_an_unknown_run_is_false_not_an_error():
    registry = _Registry()
    assert registry.cancel("never-started") is False


# -------------------------------------------------------------- the process


def installation_stub(tmp_path: Path, script: str, name: str = "slowtool"):
    """A fake MD toolkit installation whose one tool is a Python script.

    A real subprocess rather than a mock, because the claim under test is about
    signals and process groups and a mock has neither.
    """
    from titan.environment.discovery import ToolkitInstallation

    root = tmp_path / "toolkit"
    (root / "bin").mkdir(parents=True)
    tool = root / "bin" / name
    tool.write_text(f"#!{sys.executable}\n{script}")
    tool.chmod(0o755)
    return ToolkitInstallation(
        id="stub", root=root, kind="unknown", version="0",
        tools={name: tool}, engines={},
    )


CHILD_SPAWNER = """
import os, subprocess, sys, time
# A grandchild in the same process group. Signalling only the direct child
# leaves this one holding the CPU, which is the case `killpg` exists for.
child = subprocess.Popen([sys.executable, "-c",
    "import time\\nopen(%r, 'w').write(str(__import__('os').getpid()))\\n"
    "time.sleep(120)" % sys.argv[1]])
print("started", flush=True)
time.sleep(120)
"""


@pytest.mark.asyncio
async def test_cancel_kills_the_whole_process_group_not_just_the_child(tmp_path):
    marker = tmp_path / "grandchild.pid"
    installation = installation_stub(tmp_path, CHILD_SPAWNER)
    runner = ToolRunner(installation=installation)
    token = CancelToken("r")

    async def run():
        with pytest.raises(Cancelled):
            await runner.run("slowtool", [str(marker)], cwd=tmp_path, cancel=token)

    task = asyncio.create_task(run())

    # Wait for the grandchild to exist, so the test is about killing it rather
    # than about racing its creation.
    for _ in range(200):
        if marker.is_file() and marker.read_text().strip():
            break
        await asyncio.sleep(0.05)
    assert marker.is_file(), "the stub tool never spawned its grandchild"
    grandchild = int(marker.read_text().strip())
    os.kill(grandchild, 0)  # raises if it is not running

    started = time.monotonic()
    token.cancel()
    await asyncio.wait_for(task, timeout=20)
    elapsed = time.monotonic() - started

    assert elapsed < 10, (
        f"cancel took {elapsed:.1f}s; it must not wait for a 120-second tool"
    )

    for _ in range(100):
        try:
            os.kill(grandchild, 0)
        except (ProcessLookupError, PermissionError):
            break
        await asyncio.sleep(0.05)
    else:
        os.kill(grandchild, signal.SIGKILL)
        pytest.fail(
            "the grandchild survived cancellation: the process group was not "
            "signalled, only the direct child"
        )


IGNORES_SIGTERM = """
import signal, time, sys
signal.signal(signal.SIGTERM, signal.SIG_IGN)
print("ignoring", flush=True)
time.sleep(120)
"""


@pytest.mark.asyncio
async def test_a_tool_that_ignores_sigterm_is_killed(tmp_path):
    """SIGTERM, a grace period, then SIGKILL. Not SIGTERM and hope."""
    installation = installation_stub(tmp_path, IGNORES_SIGTERM)
    runner = ToolRunner(installation=installation)
    token = CancelToken("r")

    async def run():
        with pytest.raises(Cancelled):
            await runner.run("slowtool", [], cwd=tmp_path, cancel=token)

    task = asyncio.create_task(run())
    await asyncio.sleep(1.0)

    started = time.monotonic()
    token.cancel()
    await asyncio.wait_for(task, timeout=25)
    assert time.monotonic() - started < 15


@pytest.mark.asyncio
async def test_an_already_cancelled_token_refuses_to_start_the_tool(tmp_path):
    """Starting propka so it can be killed a millisecond later is work nobody wants."""
    marker = tmp_path / "ran"
    installation = installation_stub(
        tmp_path, f"open({str(marker)!r}, 'w').write('x')\n"
    )
    runner = ToolRunner(installation=installation)
    token = CancelToken("r")
    token.cancel()

    with pytest.raises(Cancelled):
        await runner.run("slowtool", [], cwd=tmp_path, cancel=token)
    assert not marker.exists(), "the tool ran despite the token already being cancelled"


@pytest.mark.asyncio
async def test_a_tool_that_completes_normally_is_unaffected(tmp_path):
    installation = installation_stub(tmp_path, "print('done')\n")
    runner = ToolRunner(installation=installation)
    result = await runner.run("slowtool", [], cwd=tmp_path, cancel=CancelToken("r"))
    assert result.succeeded
    assert result.cancelled is False
    assert "done" in result.stdout


# ------------------------------------------------------- the cooperative pass


def test_the_detector_pass_stops_at_its_next_checkpoint():
    from titan.structure.detectors import all_detectors
    from titan.structure.snapshot import read_snapshot

    snapshot = read_snapshot(FIXTURES / STRUCTURE)
    token = CancelToken("r")
    token.cancel()

    with pytest.raises(Cancelled):
        all_detectors(snapshot, cancel=token)


def test_the_bonding_pass_stops_at_its_next_checkpoint():
    from titan.workspace.bonding import infer_bonds

    token = CancelToken("r")
    token.cancel()
    with pytest.raises(Cancelled):
        infer_bonds([0.0] * 100, [0.0] * 100, [0.0] * 100, ["C"] * 100, cancel=token)


def test_geometry_building_stops_at_its_next_checkpoint():
    from titan.structure.snapshot import read_snapshot
    from titan.workspace.geometry import build_geometry

    snapshot = read_snapshot(FIXTURES / STRUCTURE)
    token = CancelToken("r")
    token.cancel()
    with pytest.raises(Cancelled):
        build_geometry(snapshot, cancel=token)


# ------------------------------------------------------------- the whole run


def call(sidecar: Sidecar, method: str, **params):
    return asyncio.run(sidecar.handle(Request(id="x", method=method, params=params)))


def opened_project(tmp_path: Path):
    events: list[dict] = []
    sidecar = Sidecar(emit=lambda line: events.append(json.loads(line)))
    structure = tmp_path / "input.pdb"
    structure.write_text((FIXTURES / STRUCTURE).read_text())
    call(sidecar, "project.create", root=str(tmp_path / "proj"))
    call(sidecar, "project.set_structure", path=str(structure))
    return sidecar, events


def test_a_cancelled_inspect_commits_no_artifacts_and_can_be_run_again(tmp_path):
    """The whole claim, end to end.

    A cancelled run must leave the step as though it had not been attempted:
    no artifacts on disk, no artifacts on the record, state `cancelled`, and a
    second run that succeeds.
    """
    sidecar, events = opened_project(tmp_path)

    # Cancel the moment the run starts, from the event stream — which is what
    # the interface does when the user presses the button.
    original = sidecar.progress

    def cancel_on_first_progress(run_id, fraction, label):
        original(run_id, fraction, label)
        if not sidecar.cancelled(run_id):
            # Called directly rather than through `handle`: the run is already
            # inside an event loop and `asyncio.run` cannot nest. `run.cancel`
            # is synchronous by design, precisely so it can fire from wherever
            # the user's click arrives while a run is in progress.
            sidecar.do_run_cancel({"run_id": run_id})

    sidecar.progress = cancel_on_first_progress
    response = call(sidecar, "run.inspect", policy={"use_pka": False, "use_network": False})
    sidecar.progress = original

    run = response.result["run"]
    assert run["state"] == "cancelled"
    assert run["artifacts"] == [], "a cancelled run must commit no artifacts"

    run_directory = Path(sidecar.project.root) / "runs" / run["run_id"]
    assert not run_directory.exists(), (
        "a cancelled run left files where a completed run's files live"
    )
    staging = Path(sidecar.project.root) / "runs" / ".staging"
    assert not list(staging.glob("*")) if staging.exists() else True

    # And it can be run again.
    again = call(sidecar, "run.inspect", policy={"use_pka": False, "use_network": False})
    assert again.result["run"]["state"] in ("passed", "warning", "blocked"), (
        f"a re-run after a cancellation reached {again.result['run']['state']}"
    )
    assert again.result["run"]["artifacts"], "the re-run produced no artifacts"


def test_cancel_reports_whether_anything_was_actually_signalled(tmp_path):
    """`cancelled: true` over a run that had already finished is a lie by omission."""
    sidecar, _ = opened_project(tmp_path)
    response = call(sidecar, "run.inspect", policy={"use_pka": False, "use_network": False})
    run_id = response.result["run"]["run_id"]

    late = call(sidecar, "run.cancel", run_id=run_id)
    assert late.result["signalled"] is False, (
        "nothing was running, and the response must say so"
    )


def test_the_progress_labels_name_the_phase_that_is_running(tmp_path):
    """A user who presses Cancel must know what they are cancelling."""
    sidecar, events = opened_project(tmp_path)
    call(sidecar, "run.inspect", policy={"use_pka": False, "use_network": False})

    phases = [e for e in events if e["type"] == "run.phase"]
    assert phases
    names = [e["payload"]["phase"] for e in phases]
    assert len(names) == len(set(names)), "a phase was announced more than once"
    for event in phases:
        assert event["payload"]["label"].strip()


def test_a_phase_with_no_numeric_progress_says_it_is_indeterminate(tmp_path):
    """`reduce` and `propka3` print nothing a percentage can be derived from."""
    sidecar, events = opened_project(tmp_path)
    call(sidecar, "run.inspect", policy={})

    for event in events:
        if event["type"] != "run.phase":
            continue
        if event["payload"]["phase"] in ("reduce", "propka"):
            assert event["payload"]["determinate"] is False, (
                "a subprocess of unknown length must not be given a percentage"
            )


def test_opening_a_structure_needs_no_inspect_run(tmp_path):
    """The split: a scene exists before any tool has run."""
    sidecar, events = opened_project(tmp_path)
    response = asyncio.run(
        sidecar.handle(Request(id="o", method="structure.open", params={}))
    )
    assert response.ok, response.error
    geometry = response.result["geometry"]
    assert geometry["atom_count"] > 0
    assert geometry["bond_count"] > 0

    runs = sidecar.project.view().model_dump(mode="json")
    assert not any(
        run.get("state") == "running" for run in runs.get("runs", [])
    ), "opening a structure must not create a run"

    opened = [e for e in events if e["type"] == "structure.opened"]
    assert opened and opened[0]["payload"]["atom_count"] == geometry["atom_count"]


def test_the_workspace_refuses_before_a_structure_is_open(tmp_path):
    sidecar, _ = opened_project(tmp_path)
    response = asyncio.run(
        sidecar.handle(Request(id="w", method="workspace.state", params={}))
    )
    assert not response.ok
    assert "structure.open" in response.error
