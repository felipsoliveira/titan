"""Cancellation that reaches the process, not just the loop.

A flag checked between phases is not cancellation. The Inspector's phases are
`reduce`, `propka` and a Python analysis pass, and the first two are
subprocesses that run for tens of seconds: a user who presses Cancel during
`reduce` and is told the run is cancelled, while `reduce` keeps a core busy and
`propka` starts afterwards, has been lied to twice — once about the state and
once about the machine being free.

So cancellation is a *token*, and it is the same object end to end:

    Sidecar --token--> InspectorService --token--> ReduceAdapter
                                                --token--> ToolRunner
                                                        --> os.killpg(...)

Three things make it work.

**One token, passed down.** Nothing re-derives cancellation from a run id or a
global registry. If a callee has the token it can be cancelled; if it does not,
that is visible in the signature rather than being a silent gap.

**Callbacks, not polling, for anything already running.** A subprocess cannot
poll. `ToolRunner` registers a callback that terminates its process group, and
`cancel()` fires every registered callback synchronously. That is what makes
Cancel during `reduce` stop `reduce` rather than stop the next phase.

**Cooperative checks for pure Python.** Long analytical loops call
`raise_if_cancelled()` at a granularity where the check costs nothing — per
residue, per chain, per detector — so a cancel during the analysis pass is
honoured in milliseconds instead of at the end.

The token is deliberately *not* an `asyncio.Event`. Cancellation is requested
from the event loop but acted on inside `os.killpg` and inside synchronous
analysis code that has no loop, and an Event forces every one of those callers
to acquire one. A plain flag plus callbacks works in both worlds, and
`wait_cancelled()` is there for the one place that genuinely wants to await it.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Final


class Cancelled(Exception):
    """Raised at a cooperative checkpoint after cancellation was requested.

    Distinct from `asyncio.CancelledError` on purpose. That one means the task
    was torn down by the loop and must not be swallowed; this one means a human
    asked for the work to stop and the caller is expected to catch it, finish
    tidily, and report `state="cancelled"`.
    """

    def __init__(self, reason: str = "cancelled by request", *, phase: str | None = None):
        self.reason = reason
        self.phase = phase
        super().__init__(f"{reason}" + (f" during {phase}" if phase else ""))


class CancelToken:
    """A cancellation request, shared by everything working on one run.

    Thread safe: the callbacks run under a lock and the flag is set before they
    fire, so a callback registered concurrently with `cancel()` is either run by
    `cancel()` or run immediately by `on_cancel()`. Never neither.
    """

    __slots__ = ("_cancelled", "_reason", "_lock", "_callbacks", "_phase", "run_id")

    def __init__(self, run_id: str | None = None) -> None:
        self.run_id = run_id
        self._cancelled = False
        self._reason = ""
        self._phase: str | None = None
        self._lock = threading.RLock()
        self._callbacks: list[Callable[[], None]] = []

    # ------------------------------------------------------------- requesting

    def cancel(self, reason: str = "cancelled by request") -> None:
        """Request cancellation and fire every registered callback.

        Idempotent. Pressing Cancel twice must not terminate a process group
        twice — the second call would land on whatever pid the OS had recycled
        into that group id.
        """
        with self._lock:
            if self._cancelled:
                return
            self._cancelled = True
            self._reason = reason
            callbacks = list(self._callbacks)
            self._callbacks.clear()

        for callback in callbacks:
            try:
                callback()
            except Exception:  # noqa: BLE001
                # A failing terminator must not stop the others. One tool that
                # already exited raising ProcessLookupError cannot be allowed to
                # leave the *next* tool running.
                pass

    # -------------------------------------------------------------- observing

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @property
    def reason(self) -> str:
        return self._reason

    @property
    def phase(self) -> str | None:
        """What was running when cancellation was requested, if it was set."""
        return self._phase

    def enter(self, phase: str) -> None:
        """Name the phase now in progress, so a cancellation can say where."""
        self._phase = phase

    def raise_if_cancelled(self) -> None:
        """The cooperative checkpoint. Cheap enough for an inner loop."""
        if self._cancelled:
            raise Cancelled(self._reason, phase=self._phase)

    def on_cancel(self, callback: Callable[[], None]) -> Callable[[], None]:
        """Register a terminator; returns a function that unregisters it.

        If the token is *already* cancelled the callback runs now. Without that,
        a subprocess started in the window between `cancel()` and its own
        registration would never be told — which is exactly the race a user
        creates by pressing Cancel while one tool is handing over to the next.
        """
        with self._lock:
            if self._cancelled:
                fire = True
            else:
                fire = False
                self._callbacks.append(callback)

        if fire:
            try:
                callback()
            except Exception:  # noqa: BLE001
                pass
            return lambda: None

        def remove() -> None:
            with self._lock:
                try:
                    self._callbacks.remove(callback)
                except ValueError:
                    pass

        return remove

    async def wait_cancelled(self) -> None:
        """Await cancellation, for a caller that wants to race it against work."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[None] = loop.create_future()

        def fire() -> None:
            if not future.done():
                loop.call_soon_threadsafe(lambda: None if future.done() else future.set_result(None))

        self.on_cancel(fire)
        if self._cancelled and not future.done():
            return
        await future

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        state = "cancelled" if self._cancelled else "live"
        return f"<CancelToken {self.run_id or '-'} {state}>"


#: A token that is never cancelled, for callers that do not offer cancellation.
#:
#: A real object rather than `None` so callees never branch on it. Every
#: `if token is not None` is a place a future edit can forget the check, and
#: forgetting it here means a subprocess that cannot be stopped.
NEVER_CANCELLED: Final[CancelToken] = CancelToken(run_id="never")


class _Registry:
    """Live tokens by run id, owned by the session layer.

    The sidecar receives `run.cancel` on a different request than the one
    running the work, so something has to map a run id to the token the work is
    holding. This is that, and it is deliberately tiny: no state beyond the
    mapping, and entries are removed when the run ends so a re-run gets a fresh
    token rather than an already-cancelled one.
    """

    def __init__(self) -> None:
        self._tokens: dict[str, CancelToken] = {}
        self._lock = threading.RLock()

    def issue(self, run_id: str) -> CancelToken:
        """A new token for `run_id`, replacing any previous one.

        Replacing matters: after a cancelled run the user is expected to be able
        to run again, and reusing the old token would cancel the new run before
        it started.
        """
        token = CancelToken(run_id)
        with self._lock:
            self._tokens[run_id] = token
        return token

    def get(self, run_id: str) -> CancelToken | None:
        with self._lock:
            return self._tokens.get(run_id)

    def cancel(self, run_id: str, reason: str = "cancelled by request") -> bool:
        """Cancel a live run. False when there is nothing running under that id."""
        token = self.get(run_id)
        if token is None:
            return False
        token.cancel(reason)
        return True

    def retire(self, run_id: str) -> None:
        with self._lock:
            self._tokens.pop(run_id, None)

    def clear(self) -> None:
        with self._lock:
            self._tokens.clear()
