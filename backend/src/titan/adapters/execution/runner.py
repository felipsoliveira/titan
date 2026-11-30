"""Subprocess execution with an isolated environment.

Every external tool goes through here. The runner is async because the desktop
app needs cancellable, streaming jobs; a synchronous wrapper exists for tests
and the CLI.
"""

from __future__ import annotations

import asyncio
import os
import signal
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, Field

from titan.domain.artifacts import ToolInvocation
from titan.domain.cancellation import NEVER_CANCELLED, CancelToken, Cancelled
from titan.environment.discovery import ToolkitInstallation
from titan.environment.process_env import build_tool_env

StreamCallback = Callable[[str, str], None]
"""Called as (stream_name, line) for live log forwarding to the UI."""

#: Seconds a tool is given to exit on SIGTERM before SIGKILL.
#:
#: Not zero. tleap and sander flush and close files on SIGTERM, and killing
#: outright leaves half-written output that the next run's cache would happily
#: read back. Not long either: a user who pressed Cancel is watching.
TERMINATION_GRACE_SECONDS = 3.0


class ToolResult(BaseModel):
    """Outcome of one subprocess run."""

    invocation: ToolInvocation
    stdout: str
    stderr: str
    timed_out: bool = False
    cancelled: bool = Field(
        default=False,
        description="A human stopped this. Not a failure, and not a result.",
    )

    @property
    def succeeded(self) -> bool:
        return (
            self.invocation.exit_code == 0
            and not self.timed_out
            and not self.cancelled
        )

    @property
    def combined_output(self) -> str:
        parts = [self.stdout]
        if self.stderr:
            parts.append("--- stderr ---")
            parts.append(self.stderr)
        return "\n".join(p for p in parts if p)


class ToolExecutionError(RuntimeError):
    def __init__(self, result: ToolResult):
        self.result = result
        reason = "timed out" if result.timed_out else f"exited with {result.invocation.exit_code}"
        super().__init__(f"{result.invocation.tool} {reason}")


class ToolRunner(BaseModel):
    """Runs MD toolkit tools from a specific installation, in a clean environment."""

    installation: ToolkitInstallation
    default_timeout: float = Field(default=1800.0, description="Seconds")
    extra_env: dict[str, str] = Field(default_factory=dict)

    model_config = {"arbitrary_types_allowed": True}

    def environment(self) -> dict[str, str]:
        return build_tool_env(self.installation.root, extra=self.extra_env)

    async def run(
        self,
        tool: str,
        args: list[str],
        *,
        cwd: Path,
        stdin: str | None = None,
        timeout: float | None = None,
        on_line: StreamCallback | None = None,
        check: bool = False,
        cancel: CancelToken | None = None,
    ) -> ToolResult:
        """Execute `tool` with `args` inside `cwd`.

        `cancel` reaches the process. The token's callback runs the moment
        Cancel is pressed — from whichever task handled the request — and
        terminates this process's *group*, so a tool that spawned helpers takes
        them with it. Checking a flag between runs would leave the tool that is
        actually burning the CPU running to completion.
        """
        cancel = cancel or NEVER_CANCELLED
        # Refuse before spawning. A token already cancelled means the user
        # pressed Cancel during the previous phase, and starting propka anyway
        # so that it can be killed a millisecond later is work nobody asked for.
        cancel.raise_if_cancelled()

        executable = self.installation.tool(tool)
        argv = [str(executable), *args]
        cwd = Path(cwd)
        cwd.mkdir(parents=True, exist_ok=True)
        environment = self.environment()

        started = time.monotonic()
        process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=str(cwd),
            env=environment,
            stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            # Its own session, therefore its own process group, whose id equals
            # this pid. That is what makes `killpg` below safe: without it the
            # group is *this* backend's group and the signal would take the
            # sidecar down with the tool.
            start_new_session=True,
        )

        cancelled = False

        def stop() -> None:
            nonlocal cancelled
            cancelled = True
            _signal_group(process, signal.SIGTERM)

        release = cancel.on_cancel(stop)

        if stdin is not None and process.stdin is not None:
            try:
                process.stdin.write(stdin.encode())
                await process.stdin.drain()
                process.stdin.close()
            except (BrokenPipeError, ConnectionResetError):
                # The tool was killed between spawn and the first write. Not an
                # error to report; the cancellation below is the story.
                pass

        out_lines: list[str] = []
        err_lines: list[str] = []
        timed_out = False

        async def pump(stream: asyncio.StreamReader | None, name: str, sink: list[str]) -> None:
            if stream is None:
                return
            while True:
                raw = await stream.readline()
                if not raw:
                    break
                line = raw.decode(errors="replace").rstrip("\n")
                sink.append(line)
                if on_line is not None:
                    on_line(name, line)

        # The tool's completion is *raced* against the cancellation, rather than
        # awaited with the escalation in a `finally`.
        #
        # This is the shape the first version got wrong. It sent SIGTERM from
        # the callback and escalated to SIGKILL afterwards — but "afterwards"
        # was a `finally` block, which cannot run until the await it guards has
        # returned. A tool that ignores SIGTERM therefore kept the await pending
        # for its full timeout, and the escalation that existed to handle
        # exactly that case was unreachable. Measured: a stub that ignores
        # SIGTERM survived a cancel for the whole 25-second test budget.
        #
        # Racing means the cancellation is observed while the tool is still
        # running, so SIGKILL is sent by code that is executing rather than by
        # code waiting its turn.
        deadline = timeout if timeout is not None else self.default_timeout
        streams = asyncio.ensure_future(
            asyncio.gather(
                pump(process.stdout, "stdout", out_lines),
                pump(process.stderr, "stderr", err_lines),
                process.wait(),
            )
        )
        watcher: asyncio.Future | None = None
        if cancel is not NEVER_CANCELLED:
            watcher = asyncio.ensure_future(cancel.wait_cancelled())

        try:
            waiting = {streams} | ({watcher} if watcher is not None else set())
            done, _ = await asyncio.wait(
                waiting, timeout=deadline, return_when=asyncio.FIRST_COMPLETED
            )

            if streams not in done:
                if not done:
                    timed_out = True
                # Either the deadline passed or cancellation fired first. The
                # callback has already sent SIGTERM in the cancellation case;
                # `_terminate` repeats it harmlessly and then escalates.
                await _terminate(process)
                # Now that the process is reaped the pipes are closed, so the
                # pumps finish and the partial output is kept.
                await streams
        finally:
            release()
            if watcher is not None and not watcher.done():
                watcher.cancel()
            if not streams.done():
                streams.cancel()

        duration = time.monotonic() - started
        result = ToolResult(
            invocation=ToolInvocation(
                tool=tool,
                argv=argv,
                cwd=cwd,
                exit_code=process.returncode if process.returncode is not None else -1,
                duration_seconds=round(duration, 3),
                installation_id=self.installation.id,
                installation_version=self.installation.version,
                executable=executable,
                environment=environment,
            ),
            stdout="\n".join(out_lines),
            stderr="\n".join(err_lines),
            timed_out=timed_out,
            cancelled=cancelled,
        )

        if cancelled:
            # Raised, not returned. Whatever this tool half-wrote is not a
            # result, and every caller above wants to unwind rather than parse
            # the truncated output of a process that was shot.
            raise Cancelled(cancel.reason or "cancelled by request", phase=tool)

        if check and not result.succeeded:
            raise ToolExecutionError(result)
        return result

    def run_sync(self, tool: str, args: list[str], **kwargs) -> ToolResult:
        """Blocking convenience wrapper for the CLI and tests."""
        return asyncio.run(self.run(tool, args, **kwargs))


def _signal_group(process: asyncio.subprocess.Process, signum: int) -> bool:
    """Signal the tool's whole process group. True if anything was signalled.

    Group, not process: `tleap` execs helpers, `propka3` is a Python entry point
    that can fork, and signalling only the direct child leaves the grandchild
    holding the CPU and the file the next run will read.
    """
    if process.returncode is not None:
        return False
    try:
        os.killpg(os.getpgid(process.pid), signum)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        # The group is gone, or `start_new_session` did not take on this
        # platform. Fall back to the single process rather than give up: a
        # cancel that silently does nothing is the defect being fixed here.
        try:
            process.send_signal(signum)
            return True
        except (ProcessLookupError, ValueError):
            return False


async def _terminate(
    process: asyncio.subprocess.Process,
    *,
    grace: float = TERMINATION_GRACE_SECONDS,
) -> None:
    """SIGTERM, wait, then SIGKILL. Returns once the process is reaped.

    Reaping matters as much as signalling. Leaving the child unwaited makes it a
    zombie held by this process, and a session that inspects a dozen structures
    accumulates a dozen of them.
    """
    _signal_group(process, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), timeout=grace)
        return
    except asyncio.TimeoutError:
        pass

    _signal_group(process, signal.SIGKILL)
    try:
        await asyncio.wait_for(process.wait(), timeout=grace)
    except asyncio.TimeoutError:
        # Unkillable means uninterruptible sleep — a hung NFS read, usually.
        # Nothing further is available to us; the caller still reports
        # cancelled, which is true of the run even if the pid outlives it.
        pass
