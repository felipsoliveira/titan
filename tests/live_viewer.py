"""Run the real interaction probe, and judge what it returns.

`tools/probe_interaction.mjs` is the only thing in this repository that proves
the viewport's interaction grammar actually works. Everything else about it is
a *source* assertion — that the probe contains the right strings — and a source
assertion cannot fail when the browser does.

That distinction is not theoretical. On 2026-08-03 the suite was green at 937
tests while nine of the probe's forty checks had been failing since an earlier
slice, and none of those nine were product defects: `getPickTargets` sampled
the WebGL ID buffer, which knows nothing about the DOM, and returned points
underneath `#sceneTitle`. The dispatched clicks landed on the title, the viewer
read them as clicks on empty space and cleared the selection, and the probe
reported the selection grammar as broken.

So this module exists to make the probe *executable from pytest* — and to make
its result judged rather than glanced at. It is deliberately split in two:

  `parse_probe_result` is pure. Given a return code and two strings it decides
  whether the run proved anything, and it is unit-tested without a browser,
  without Node and without a display.

  `run_probe` is the process. It puts the probe in its own session so a timeout
  can kill Chrome *and* its children rather than orphaning a browser on a
  developer's desktop.

Nothing here runs by default. See `live_viewer_skip_reason`.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROBE = ROOT / "tools" / "probe_interaction.mjs"
VIEWER = ROOT / "viewer" / "index.html"

#: Opt in explicitly. The gate opens a real window on the developer's desktop,
#: which is not something a plain `pytest -q` may do.
LIVE_ENV_FLAG = "TITAN_RUN_LIVE_VIEWER"

#: The schema `parse_probe_result` understands. The probe reports its own.
EXPECTED_SCHEMA_VERSION = 1

#: Generous: the probe drives about thirty seconds of real interaction, and a
#: cold Chrome start on a loaded machine is slow. Bounded, so a hung browser
#: fails the gate instead of hanging the suite.
PROBE_TIMEOUT_SECONDS = 420


class ProbeFailure(AssertionError):
    """The probe did not prove what it claims to prove.

    An `AssertionError` because that is what it means to a test: not an
    infrastructure problem to be worked around, but a failed claim.
    """


@dataclass(frozen=True)
class ProbeResult:
    schema_version: int
    passed: int
    failed: int
    total: int
    headless: bool
    idle_frames: int
    idle_draw_calls: int
    raw: dict


def live_viewer_skip_reason() -> str | None:
    """Why the live gate cannot run here, or None if it can.

    Every reason is specific. "skipped" with no cause is how a gate quietly
    stops being a gate — the failure mode this whole module is a response to.
    """
    if os.environ.get(LIVE_ENV_FLAG) != "1":
        return (
            f"the live viewer gate is opt-in; set {LIVE_ENV_FLAG}=1 to run it "
            "(it opens a real browser window)"
        )
    if not os.environ.get("DISPLAY"):
        return (
            "no DISPLAY: the probe needs a real windowed browser and must not "
            "fall back to headless, which measures a different compositor"
        )
    if not shutil.which("node"):
        return "node is not on PATH"

    browser = find_browser()
    if browser is None:
        return "no Chrome or Chromium executable was found"
    if not PROBE.is_file():
        return f"{PROBE} is missing"
    if not VIEWER.is_file():
        return f"{VIEWER} is missing"
    return None


def find_browser() -> str | None:
    """The browser the probe will drive.

    The probe spawns `/usr/bin/google-chrome` itself; this exists so the skip
    reason can be honest about a machine that has no browser at all, rather
    than letting the run fail thirty seconds later with a spawn error.
    """
    for candidate in ("/usr/bin/google-chrome", "/usr/bin/chromium"):
        if Path(candidate).exists():
            return candidate
    return shutil.which("google-chrome") or shutil.which("chromium")


def probe_command(geometry: Path, *, viewer: Path = VIEWER) -> list[str]:
    """The exact argv the gate runs.

    `--headless` is deliberately absent and must stay absent: a headless run
    picks differently and composites differently, so it cannot stand in for the
    windowed one. The probe reports which mode it ran in and
    `parse_probe_result` refuses a headless report.
    """
    node = shutil.which("node") or "node"
    return [
        node,
        str(PROBE),
        "--json",
        "--url",
        f"file://{viewer}?titan-test-api=1",
        "--geometry",
        str(geometry),
    ]


def run_probe(
    geometry: Path,
    *,
    viewer: Path = VIEWER,
    timeout: float = PROBE_TIMEOUT_SECONDS,
    env: dict[str, str] | None = None,
) -> ProbeResult:
    """Execute the probe and judge the result. Raises `ProbeFailure`."""
    command = probe_command(geometry, viewer=viewer)
    environment = dict(os.environ if env is None else env)

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        # Its own session, therefore its own process group. The probe spawns
        # Chrome, Chrome spawns a zygote, the zygote spawns renderers and a GPU
        # process — signalling only the direct child leaves a browser window
        # on the developer's screen and a lock in the profile directory. Same
        # reasoning as the backend's tool runner.
        start_new_session=True,
    )

    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_group(process)
        stdout, stderr = process.communicate()
        raise ProbeFailure(
            f"the probe did not finish within {timeout:.0f} s and its process "
            f"group was killed.\n"
            f"--- stdout tail ---\n{(stdout or '')[-2000:]}\n"
            f"--- stderr tail ---\n{(stderr or '')[-2000:]}"
        ) from None

    return parse_probe_result(process.returncode, stdout, stderr)


def _kill_group(process: subprocess.Popen) -> None:
    """Kill the probe's whole process group, falling back to the process.

    A cancel that silently does nothing is worse than no cancel: the browser
    stays on screen and the next run inherits its profile lock.
    """
    if process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        return
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        process.kill()
    except (ProcessLookupError, ValueError):
        pass


def parse_probe_result(
    returncode: int | None, stdout: str | None, stderr: str | None
) -> ProbeResult:
    """Judge one probe run. Pure, and therefore testable without a browser.

    The order of the checks is the order in which a result stops being
    trustworthy: unparseable, then structurally inconsistent, then internally
    contradictory, then failing, then contradicted by the exit code.
    """
    tail = (stderr or "")[-2000:]

    body = (stdout or "").strip()
    if not body:
        raise ProbeFailure(
            f"the probe produced no JSON (exit {returncode}).\n"
            f"--- stderr tail ---\n{tail}"
        )

    try:
        report = json.loads(body)
    except json.JSONDecodeError as error:
        raise ProbeFailure(
            f"the probe's output is not valid JSON: {error}\n"
            f"--- stdout head ---\n{body[:1000]}\n"
            f"--- stderr tail ---\n{tail}"
        ) from None

    if not isinstance(report, dict):
        raise ProbeFailure(f"the probe's output is not an object: {type(report).__name__}")

    missing = [
        key for key in ("schema_version", "checks", "passed", "failed", "total", "idle")
        if key not in report
    ]
    if missing:
        raise ProbeFailure(
            f"the probe's result is missing {', '.join(missing)}; "
            f"got keys {sorted(report)}"
        )

    schema = report["schema_version"]
    if schema != EXPECTED_SCHEMA_VERSION:
        raise ProbeFailure(
            f"the probe reports result schema v{schema}, this gate reads "
            f"v{EXPECTED_SCHEMA_VERSION}"
        )

    checks = report["checks"]
    if not isinstance(checks, list) or not checks:
        raise ProbeFailure(f"the probe reported no checks: {checks!r}")

    for index, check in enumerate(checks):
        if not isinstance(check, dict) or "name" not in check or "passed" not in check:
            raise ProbeFailure(f"check {index} is malformed: {check!r}")

    passed, failed, total = report["passed"], report["failed"], report["total"]
    if not all(isinstance(value, int) for value in (passed, failed, total)):
        raise ProbeFailure(
            f"passed/failed/total must be integers, got "
            f"{passed!r}/{failed!r}/{total!r}"
        )

    # Internal consistency, not a fixed count. A new check must be free to be
    # added; a summary that disagrees with its own list must not.
    if passed + failed != total:
        raise ProbeFailure(
            f"the probe's summary does not add up: {passed} + {failed} != {total}"
        )
    if total != len(checks):
        raise ProbeFailure(
            f"the probe reported {total} checks in its summary and "
            f"{len(checks)} in its list"
        )
    recounted = sum(1 for check in checks if check["passed"])
    if recounted != passed:
        raise ProbeFailure(
            f"the probe says {passed} passed; its own list contains {recounted}"
        )

    failed_checks = [check for check in checks if not check["passed"]]
    if failed_checks:
        detail = "\n".join(
            f"  - {check['name']}: {check.get('detail', '')}" for check in failed_checks
        )
        raise ProbeFailure(
            f"{len(failed_checks)} of {total} live viewport checks failed:\n{detail}"
        )

    if returncode != 0:
        raise ProbeFailure(
            f"the probe reported every check passing but exited {returncode}; "
            f"the run is not trustworthy.\n--- stderr tail ---\n{tail}"
        )

    idle = report["idle"]
    if not isinstance(idle, dict) or "frames" not in idle or "draw_calls" not in idle:
        raise ProbeFailure(f"the probe's idle result is malformed: {idle!r}")
    if idle["frames"] != 0 or idle["draw_calls"] != 0:
        raise ProbeFailure(
            f"a still scene is still working: {idle['frames']} frames requested, "
            f"{idle['draw_calls']} draw calls over the idle window"
        )

    if report.get("headless") is not False:
        raise ProbeFailure(
            "the probe reports a headless run; the gate requires a real window, "
            "because headless picks and composites differently"
        )

    return ProbeResult(
        schema_version=schema,
        passed=passed,
        failed=failed,
        total=total,
        headless=False,
        idle_frames=idle["frames"],
        idle_draw_calls=idle["draw_calls"],
        raw=report,
    )
