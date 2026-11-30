"""Running tLEAP programs.

tleap always writes `leap.log` into its working directory and appends to it, so
each build gets its own directory and a fresh log. Exit status alone is not
trustworthy — tleap can exit 0 having written no topology — so success is
decided by the log and by the files on disk.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from titan.adapters.mdtools.leaplog import LeapLogSummary, parse_leap_log
from titan.adapters.execution.runner import StreamCallback, ToolResult, ToolRunner
from titan.diagnostics import Diagnostic
from titan.tleap.ir import TleapProgram
from titan.tleap.renderer import render

SCRIPT_NAME = "tleap.in"
LOG_NAME = "leap.log"


class TleapRunResult(BaseModel):
    """Outcome of executing one tLEAP program."""

    script_path: Path
    log_path: Path | None
    summary: LeapLogSummary
    tool_result: ToolResult
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return (
            self.tool_result.succeeded
            and self.summary.completed
            and not any(d.blocking for d in self.diagnostics)
        )


class TleapAdapter(BaseModel):
    """Renders and executes `TleapProgram`s."""

    runner: ToolRunner
    model_config = {"arbitrary_types_allowed": True}

    async def execute(
        self,
        program: TleapProgram,
        workdir: Path,
        *,
        script_name: str = SCRIPT_NAME,
        timeout: float | None = None,
        on_line: StreamCallback | None = None,
    ) -> TleapRunResult:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)

        diagnostics = list(program.validate_program())
        script_path = workdir / script_name
        script_path.write_text(render(program, timestamp=datetime.now(timezone.utc)))

        log_path = workdir / LOG_NAME
        if log_path.exists():
            log_path.unlink()

        result = await self.runner.run(
            "tleap",
            ["-f", script_name],
            cwd=workdir,
            timeout=timeout,
            on_line=on_line,
        )

        if log_path.exists():
            summary = parse_leap_log(log_path.read_text(errors="replace"))
        else:
            summary = parse_leap_log(result.combined_output)
            diagnostics.append(
                Diagnostic(
                    code="LEAP.NO_LOG",
                    severity="error",
                    title="tleap wrote no leap.log",
                    detail=f"Expected {log_path}. Falling back to captured stdout.",
                    source="tleap.adapter",
                    location=str(workdir),
                )
            )
            log_path = None

        diagnostics.extend(summary.diagnostics)

        if result.timed_out:
            diagnostics.append(
                Diagnostic(
                    code="LEAP.TIMEOUT",
                    severity="critical",
                    title="tleap exceeded its time limit and was terminated",
                    detail=(
                        "Large solvation boxes are slow, but a hang usually means tleap is "
                        "waiting on input it never received."
                    ),
                    source="tleap.adapter",
                    hint="Raise the timeout, or reduce the box clearance.",
                )
            )
        elif not result.succeeded:
            diagnostics.append(
                Diagnostic(
                    code="LEAP.NONZERO_EXIT",
                    severity="error",
                    title=f"tleap exited with status {result.invocation.exit_code}",
                    detail=result.stderr[-2000:] or "No output on stderr.",
                    source="tleap.adapter",
                    raw=result.stderr[-2000:] or None,
                )
            )

        return TleapRunResult(
            script_path=script_path,
            log_path=log_path,
            summary=summary,
            tool_result=result,
            diagnostics=diagnostics,
        )
