"""The live viewport gate, and the judgement it applies.

Two kinds of test live here, and the split is the point.

The **gate** actually runs `tools/probe_interaction.mjs` in a real windowed
browser. It is skipped unless `TITAN_RUN_LIVE_VIEWER=1`, because a plain
`pytest -q` may not open a window on someone's desktop, and it is the only
test in the repository that can catch an interaction defect.

The **judgement** — `parse_probe_result` — is pure and is tested here without
a browser, without Node and without a display. That matters: the gate's whole
value is that it fails when the viewport is wrong, and a parser that quietly
accepts a malformed or contradictory report would give back exactly the false
confidence this work exists to remove. The suite that proved 937 tests green
while nine live checks failed is the reason these exist.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from live_viewer import (
    LIVE_ENV_FLAG,
    PROBE,
    ProbeFailure,
    live_viewer_skip_reason,
    parse_probe_result,
    probe_command,
    run_probe,
)

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ the gate


def geometry_fixture(tmp_path: Path) -> Path:
    """A real geometry payload, built the way the backend builds one."""
    from titan.structure.snapshot import read_snapshot
    from titan.workspace.geometry import build_geometry

    payload = build_geometry(
        read_snapshot(ROOT / "tests" / "fixtures" / "inspector" / "small_protein.pdb")
    )
    path = tmp_path / "geometry.json"
    path.write_text(payload.model_dump_json())
    return path


@pytest.mark.slow
@pytest.mark.live_viewer
def test_the_viewport_holds_its_interaction_grammar_in_a_real_window(tmp_path):
    """Drive the real probe, in a real window, and judge its real result.

    This is the release gate. It executes the probe as a subprocess, parses the
    JSON it writes to stdout, and fails naming any check that did not hold.
    Nothing here reads the probe's source.
    """
    reason = live_viewer_skip_reason()
    if reason:
        pytest.skip(reason)

    result = run_probe(geometry_fixture(tmp_path))

    # Reported rather than asserted as a fixed number: a new check must be able
    # to be added without editing this line. The contract is zero failures and
    # a summary that agrees with its own list, both enforced in the parser.
    print(
        f"\nlive viewport: {result.passed}/{result.total} checks passed, "
        f"idle {result.idle_frames} frames / {result.idle_draw_calls} draw calls, "
        f"windowed={not result.headless}"
    )
    assert result.failed == 0
    assert result.total >= 40, "the probe lost checks; it should only gain them"


def test_the_gate_never_asks_for_a_headless_browser():
    """The one thing the command must not contain.

    A headless run measures a different compositor and picks differently, so it
    cannot stand in for the windowed one. This is a source assertion and is
    honest about being one: it guards the argv, not the behaviour.
    """
    command = probe_command(Path("/tmp/geometry.json"))
    assert "--headless" not in command
    assert "--json" in command


# ------------------------------------------------- the judgement, without X


def probe_json(**overrides) -> str:
    """A well-formed probe report, minus whatever the caller breaks."""
    report = {
        "schema_version": 1,
        "headless": False,
        "checks": [
            {"name": "structure loaded", "passed": True, "detail": "202 atoms"},
            {"name": "idle returns to zero", "passed": True, "detail": "0 frames"},
        ],
        "passed": 2,
        "failed": 0,
        "total": 2,
        "idle": {"frames": 0, "draw_calls": 0},
    }
    report.update(overrides)
    return json.dumps(report)


def test_a_clean_report_is_accepted():
    result = parse_probe_result(0, probe_json(), "")
    assert (result.passed, result.failed, result.total) == (2, 0, 2)
    assert result.headless is False


def test_empty_output_fails():
    with pytest.raises(ProbeFailure, match="produced no JSON"):
        parse_probe_result(1, "", "Error: no debugging port")


def test_malformed_json_fails():
    with pytest.raises(ProbeFailure, match="not valid JSON"):
        parse_probe_result(0, "{not json", "")


def test_a_truncated_report_fails():
    """A probe killed mid-write emits a prefix, which must not be trusted."""
    with pytest.raises(ProbeFailure, match="not valid JSON"):
        parse_probe_result(0, probe_json()[:60], "")


def test_missing_keys_fail():
    body = json.loads(probe_json())
    del body["idle"]
    with pytest.raises(ProbeFailure, match="missing idle"):
        parse_probe_result(0, json.dumps(body), "")


def test_a_failed_check_fails_and_is_named():
    body = json.loads(probe_json())
    body["checks"][1] = {
        "name": "Ctrl-click selects the whole residue",
        "passed": False,
        "detail": "0 atoms, level atom",
    }
    body["passed"], body["failed"] = 1, 1
    with pytest.raises(ProbeFailure) as caught:
        parse_probe_result(1, json.dumps(body), "")
    assert "Ctrl-click selects the whole residue" in str(caught.value)
    assert "0 atoms, level atom" in str(caught.value)


def test_a_summary_that_does_not_add_up_fails():
    with pytest.raises(ProbeFailure, match="does not add up"):
        parse_probe_result(0, probe_json(passed=2, failed=1, total=2), "")


def test_a_summary_that_contradicts_its_own_list_fails():
    """The dangerous shape: a probe that says it passed more than it ran."""
    body = json.loads(probe_json())
    body["checks"][0]["passed"] = False
    with pytest.raises(ProbeFailure, match="its own list contains"):
        parse_probe_result(0, json.dumps(body), "")


def test_a_summary_with_the_wrong_length_fails():
    with pytest.raises(ProbeFailure, match="in its summary"):
        parse_probe_result(0, probe_json(passed=3, failed=0, total=3), "")


def test_no_checks_at_all_fails():
    with pytest.raises(ProbeFailure, match="reported no checks"):
        parse_probe_result(0, probe_json(checks=[], passed=0, failed=0, total=0), "")


def test_a_malformed_check_entry_fails():
    with pytest.raises(ProbeFailure, match="check 1 is malformed"):
        parse_probe_result(
            0,
            probe_json(
                checks=[
                    {"name": "ok", "passed": True, "detail": ""},
                    {"detail": "no name, no verdict"},
                ],
                passed=1, failed=0, total=2,
            ),
            "",
        )


def test_success_json_with_a_nonzero_exit_fails():
    """The misleading combination: every check green, and the process died."""
    with pytest.raises(ProbeFailure, match="exited 1"):
        parse_probe_result(1, probe_json(), "Segmentation fault")


def test_a_still_scene_that_keeps_drawing_fails():
    with pytest.raises(ProbeFailure, match="still working"):
        parse_probe_result(0, probe_json(idle={"frames": 12, "draw_calls": 900}), "")


def test_a_headless_run_is_refused():
    with pytest.raises(ProbeFailure, match="headless"):
        parse_probe_result(0, probe_json(headless=True), "")


def test_an_unknown_schema_version_fails():
    with pytest.raises(ProbeFailure, match="schema v9"):
        parse_probe_result(0, probe_json(schema_version=9), "")


# --------------------------------------------------------- skip behaviour


def test_the_gate_is_skipped_without_the_flag(monkeypatch):
    monkeypatch.delenv(LIVE_ENV_FLAG, raising=False)
    reason = live_viewer_skip_reason()
    assert reason and LIVE_ENV_FLAG in reason


def test_the_gate_is_skipped_without_a_display(monkeypatch):
    monkeypatch.setenv(LIVE_ENV_FLAG, "1")
    monkeypatch.delenv("DISPLAY", raising=False)
    reason = live_viewer_skip_reason()
    assert reason and "DISPLAY" in reason
    assert "headless" in reason, "the skip must say why headless is not a fallback"


def test_the_gate_is_skipped_without_node(monkeypatch):
    monkeypatch.setenv(LIVE_ENV_FLAG, "1")
    monkeypatch.setenv("DISPLAY", ":1")
    monkeypatch.setattr("live_viewer.shutil.which", lambda _name: None)
    reason = live_viewer_skip_reason()
    assert reason and "node" in reason


def test_the_gate_is_skipped_without_a_browser(monkeypatch):
    monkeypatch.setenv(LIVE_ENV_FLAG, "1")
    monkeypatch.setenv("DISPLAY", ":1")
    monkeypatch.setattr("live_viewer.shutil.which", lambda name: "/usr/bin/node")
    monkeypatch.setattr("live_viewer.find_browser", lambda: None)
    reason = live_viewer_skip_reason()
    assert reason and "Chrome" in reason


# ------------------------------------------------------------- the timeout


def test_a_timeout_kills_the_whole_process_tree(tmp_path, monkeypatch):
    """A hung probe must not leave a browser behind.

    The stand-in spawns a child and then sleeps, which is the shape that
    matters: killing only the direct process leaves the grandchild running,
    and in the real gate that grandchild is a Chrome window on the user's
    screen holding a lock on its profile directory.
    """
    marker = tmp_path / "child.pid"
    script = tmp_path / "hang.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import subprocess, sys, time
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(120)"]
            )
            open({str(marker)!r}, "w").write(str(child.pid))
            time.sleep(120)
            """
        )
    )
    monkeypatch.setattr(
        "live_viewer.probe_command",
        lambda geometry, viewer=None: [sys.executable, str(script)],
    )

    with pytest.raises(ProbeFailure, match="did not finish within"):
        run_probe(tmp_path / "geometry.json", timeout=5)

    child_pid = int(marker.read_text())
    # The group signal is delivered asynchronously; give it a moment to land.
    for _ in range(50):
        if not _alive(child_pid):
            break
        time.sleep(0.1)
    assert not _alive(child_pid), (
        f"the grandchild {child_pid} survived the timeout; only the direct "
        "process was killed and a real run would leave a browser behind"
    )


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie is not alive for this purpose: it holds no window and no lock.
    status = Path(f"/proc/{pid}/stat")
    if status.exists():
        try:
            return status.read_text().split(") ", 1)[1].split()[0] != "Z"
        except (IndexError, OSError):
            return True
    return True


def test_the_probe_is_where_the_gate_expects_it():
    assert PROBE.is_file(), f"{PROBE} is missing"
