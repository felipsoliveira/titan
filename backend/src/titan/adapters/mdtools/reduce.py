"""`reduce` — hydrogen placement and histidine flip optimisation.

reduce solves the tautomer question properly: it builds the hydrogen-bond
network, tries both histidine orientations and the Asn/Gln amide flips, and
keeps the arrangement that scores best. A heavy-atom distance heuristic cannot
match that, and this module exists so the Inspector does not pretend otherwise.

Two things about reduce that a caller must know:

* **It exits non-zero on success.** Observed rc=1 on a completely normal run.
  The output file is the only reliable indicator.
* **It reports the tautomer, not the charge.** reduce assigns HIP wherever a
  doubly protonated ring scores well, regardless of pH. Deciding whether that
  charge is physical is propka's job, not reduce's.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from titan.adapters.execution.runner import ToolResult, ToolRunner
from titan.cache import CacheKey, ToolCache
from titan.domain.cancellation import CancelToken
from titan.diagnostics import Diagnostic
from titan.structure.snapshot import StructureSnapshot

HistidineState = Literal["HID", "HIE", "HIP"]

_FLIP_NOTE = re.compile(r"USER  MOD.*?(?P<residue>[A-Z]:\s*\d+\s+\w+).*?(?P<flip>FLIP)")


class ReduceResult(BaseModel):
    """Hydrogen placement outcome, keyed by (chain, residue number)."""

    histidine_states: dict[str, HistidineState] = Field(
        default_factory=dict, description="Keyed 'CHAIN:RESSEQ'"
    )
    flipped: list[str] = Field(default_factory=list)
    output_path: Path | None = None
    tool_result: ToolResult | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def available(self) -> bool:
        return bool(self.histidine_states)

    def by_residue(self) -> dict[tuple[str, int], HistidineState]:
        parsed: dict[tuple[str, int], HistidineState] = {}
        for key, state in self.histidine_states.items():
            chain, _, seq = key.partition(":")
            try:
                parsed[(chain, int(seq))] = state
            except ValueError:
                continue
        return parsed


class ReduceAdapter:
    """Runs reduce and reads the histidine states back out of its output."""

    ARGV = ("-build", "-Quiet")

    def __init__(self, runner: ToolRunner, cache: ToolCache | None = None) -> None:
        self.runner = runner
        self.cache = cache

    @property
    def available(self) -> bool:
        return "reduce" in self.runner.installation.tools

    async def build_hydrogens(
        self,
        snapshot: StructureSnapshot,
        workdir: Path,
        *,
        timeout: float = 1800.0,
        cancel: CancelToken | None = None,
    ) -> ReduceResult:
        result = ReduceResult()
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)

        if not self.available:
            result.diagnostics.append(
                Diagnostic(
                    code="REDUCE.UNAVAILABLE",
                    severity="info",
                    title="reduce is not available in this installation",
                    detail=(
                        "Histidine tautomers will be proposed from heavy-atom geometry, "
                        "which is a much weaker signal than an optimised hydrogen-bond "
                        "network."
                    ),
                    source="reduce",
                    hint="Install reduce for tautomer assignment worth trusting.",
                )
            )
            return result

        from titan.adapters.mdtools.propka import _write_polymer_only

        source = workdir / "reduce_input.pdb"
        _write_polymer_only(snapshot, source)
        output = workdir / "reduce_output.pdb"

        key = CacheKey.build(
            tool="reduce",
            input_bytes=source.read_bytes(),
            tool_version=self.runner.installation.version,
            argv=self.ARGV,
        )
        cached = self.cache.get(key) if self.cache else None
        if cached is not None:
            stdout = cached.raw_text("output") or ""
            output.write_text(stdout)
            result.output_path = output
            result.histidine_states = read_histidine_states(stdout)
            result.diagnostics.append(_cache_hit_diagnostic(cached))
            result.diagnostics.extend(_state_summary(result.histidine_states))
            return result

        tool_result = await self.runner.run(
            "reduce", [*self.ARGV, source.name], cwd=workdir, timeout=timeout,
            cancel=cancel,
        )
        result.tool_result = tool_result
        output.write_text(tool_result.stdout)

        if not tool_result.stdout.strip():
            result.diagnostics.append(
                Diagnostic(
                    code="REDUCE.NO_OUTPUT",
                    severity="warning",
                    title="reduce produced no structure",
                    detail=(tool_result.stderr or "No output captured.")[-2000:],
                    source="reduce",
                    location=str(workdir),
                    hint="Falling back to geometry-only tautomer proposals.",
                )
            )
            return result

        result.output_path = output
        result.histidine_states = read_histidine_states(tool_result.stdout)
        result.diagnostics.extend(_state_summary(result.histidine_states))

        if self.cache is not None and result.histidine_states:
            self.cache.put(
                key,
                normalized={"histidine_states": result.histidine_states},
                raw_files={"input": source, "output": output},
                duration_seconds=tool_result.invocation.duration_seconds,
            )

        return result


def _state_summary(states: dict[str, HistidineState]) -> list[Diagnostic]:
    if not states:
        return []
    counts: dict[str, int] = {}
    for state in states.values():
        counts[state] = counts.get(state, 0) + 1
    return [
        Diagnostic(
            code="REDUCE.TAUTOMERS_ASSIGNED",
            severity="info",
            title=(
                f"reduce placed hydrogens on {len(states)} histidines: "
                + ", ".join(f"{state} x{n}" for state, n in sorted(counts.items()))
            ),
            detail=(
                "Assignments come from an optimised hydrogen-bond network. Any HIP "
                "here is a tautomer statement, not a claim about pH; the charge state "
                "is settled separately."
            ),
            source="reduce",
        )
    ]


def _cache_hit_diagnostic(entry) -> Diagnostic:
    saved = (
        f" The original run took {entry.duration_seconds:.1f} s."
        if entry.duration_seconds
        else ""
    )
    return Diagnostic(
        code="CACHE.HIT",
        severity="info",
        title=f"Reused a cached {entry.key.tool} result",
        detail=(
            f"Key: {entry.key.describe()}.{saved} The raw output is kept alongside the "
            "entry, so provenance survives caching."
        ),
        source="cache",
        location=str(entry.directory) if entry.directory else None,
    )


def read_histidine_states(pdb_text: str) -> dict[str, HistidineState]:
    """Derive each histidine's state from the hydrogens present on its ring."""
    ring_hydrogens: dict[str, set[str]] = {}

    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")) or len(line) < 27:
            continue
        if line[17:20].strip() not in ("HIS", "HID", "HIE", "HIP"):
            continue
        try:
            key = f"{line[21]}:{int(line[22:26])}"
        except ValueError:
            continue
        ring_hydrogens.setdefault(key, set()).add(line[12:16].strip())

    states: dict[str, HistidineState] = {}
    for key, names in ring_hydrogens.items():
        has_hd1 = "HD1" in names
        has_he2 = "HE2" in names
        if has_hd1 and has_he2:
            states[key] = "HIP"
        elif has_hd1:
            states[key] = "HID"
        elif has_he2:
            states[key] = "HIE"
    return states
