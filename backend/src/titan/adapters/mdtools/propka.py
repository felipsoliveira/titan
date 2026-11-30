"""pKa prediction as an evidence source, not as an oracle.

propka3 answers one question well: is this ionisable group charged at the pH you
care about. It says nothing about which nitrogen of a histidine carries the
proton. Keeping those separate is the whole reason this adapter returns raw pKa
values rather than residue names — the tautomer comes from geometry, in
`structure/detectors.py`.

propka is optional. When it is absent the Inspector still works, with the
histidine proposals marked as resting on geometry alone.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

from pydantic import BaseModel, Field

from titan.adapters.execution.runner import ToolResult, ToolRunner
from titan.cache import CacheKey, ToolCache
from titan.domain.cancellation import CancelToken
from titan.diagnostics import Diagnostic
from titan.structure.snapshot import StructureSnapshot

#: Lines in the SUMMARY block: `   HIS   9 A     6.58       6.50`
_SUMMARY_ROW = re.compile(
    r"^\s*(?P<resname>[A-Z0-9]{2,4})\s+(?P<resseq>-?\d+)\s+(?P<chain>\S)\s+"
    r"(?P<pka>-?\d+\.\d+)\s+(?P<model_pka>-?\d+\.\d+)"
)


class PkaPrediction(BaseModel):
    """Predicted pKa values, keyed by (chain, residue number)."""

    values: dict[str, float] = Field(
        default_factory=dict, description="Keyed as 'CHAIN:RESSEQ' for JSON friendliness"
    )
    residue_names: dict[str, str] = Field(default_factory=dict)
    tool_result: ToolResult | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def available(self) -> bool:
        return bool(self.values)

    def by_residue(self) -> dict[tuple[str, int], float]:
        parsed: dict[tuple[str, int], float] = {}
        for key, value in self.values.items():
            chain, _, seq = key.partition(":")
            try:
                parsed[(chain, int(seq))] = value
            except ValueError:
                continue
        return parsed

    def for_names(self, *names: str) -> dict[tuple[str, int], float]:
        wanted = set(names)
        selected: dict[tuple[str, int], float] = {}
        for key, value in self.values.items():
            if self.residue_names.get(key) in wanted:
                chain, _, seq = key.partition(":")
                try:
                    selected[(chain, int(seq))] = value
                except ValueError:
                    continue
        return selected


def parse_pka_file(text: str) -> tuple[dict[str, float], dict[str, str]]:
    """Parse the SUMMARY block of a propka `.pka` file."""
    values: dict[str, float] = {}
    names: dict[str, str] = {}
    in_summary = False

    for line in text.splitlines():
        if "SUMMARY OF THIS PREDICTION" in line:
            in_summary = True
            continue
        if not in_summary:
            continue
        if line.strip().startswith("-") or "Free energy" in line:
            if values:
                break
            continue

        match = _SUMMARY_ROW.match(line)
        if match is None:
            continue
        key = f"{match.group('chain')}:{match.group('resseq')}"
        try:
            values[key] = float(match.group("pka"))
        except ValueError:
            continue
        names[key] = match.group("resname")

    return values, names


class PropkaAdapter:
    """Runs propka3 on the polymer part of a structure."""

    def __init__(self, runner: ToolRunner, cache: ToolCache | None = None) -> None:
        self.runner = runner
        self.cache = cache

    @property
    def available(self) -> bool:
        return "propka3" in self.runner.installation.tools

    async def predict(
        self,
        snapshot: StructureSnapshot,
        workdir: Path,
        *,
        timeout: float = 1800.0,
        cancel: CancelToken | None = None,
    ) -> PkaPrediction:
        prediction = PkaPrediction()
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)

        if not self.available:
            prediction.diagnostics.append(
                Diagnostic(
                    code="PROPKA.UNAVAILABLE",
                    severity="info",
                    title="propka3 is not available in this installation",
                    detail=(
                        "Histidine proposals will rest on hydrogen-bond geometry alone, "
                        "which determines the tautomer but not the charge state."
                    ),
                    source="propka",
                    hint="Install propka3 to have the charge state derived from a pKa.",
                )
            )
            return prediction

        # propka rejects most heteroatoms; give it the polymer only.
        protein_pdb = workdir / "protein_only.pdb"
        _write_polymer_only(snapshot, protein_pdb)

        key = CacheKey.build(
            tool="propka3",
            input_bytes=protein_pdb.read_bytes(),
            tool_version=self.runner.installation.version,
            argv=(protein_pdb.name,),
        )
        cached = self.cache.get(key) if self.cache else None
        if cached is not None:
            raw = cached.raw_text("pka")
            if raw is not None:
                values, names = parse_pka_file(raw)
                prediction.values = values
                prediction.residue_names = names
                prediction.diagnostics.append(_cache_hit_diagnostic(cached))
                prediction.diagnostics.extend(_prediction_summary(values, cached.directory))
                return prediction

        result = await self.runner.run(
            "propka3", [protein_pdb.name], cwd=workdir, timeout=timeout,
            cancel=cancel,
        )
        prediction.tool_result = result

        pka_file = workdir / f"{protein_pdb.stem}.pka"
        if not pka_file.is_file():
            prediction.diagnostics.append(
                Diagnostic(
                    code="PROPKA.NO_OUTPUT",
                    severity="warning",
                    title="propka3 produced no .pka file",
                    detail=(result.combined_output or "No output captured.")[-2000:],
                    source="propka",
                    location=str(workdir),
                    hint="Falling back to geometry-only histidine proposals.",
                )
            )
            return prediction

        values, names = parse_pka_file(pka_file.read_text(errors="replace"))
        prediction.values = values
        prediction.residue_names = names

        if not values:
            prediction.diagnostics.append(
                Diagnostic(
                    code="PROPKA.EMPTY_SUMMARY",
                    severity="warning",
                    title="propka3 ran but predicted nothing",
                    detail=f"No SUMMARY rows parsed from {pka_file}.",
                    source="propka",
                )
            )
        else:
            prediction.diagnostics.extend(_prediction_summary(values, pka_file))
            if self.cache is not None:
                self.cache.put(
                    key,
                    normalized={"pka": values, "residue_names": names},
                    raw_files={"input": protein_pdb, "pka": pka_file},
                    duration_seconds=result.invocation.duration_seconds,
                )

        return prediction


def _prediction_summary(values: dict[str, float], location) -> list[Diagnostic]:
    if not values:
        return []
    return [
        Diagnostic(
            code="PROPKA.PREDICTED",
            severity="info",
            title=f"pKa predicted for {len(values)} ionisable groups",
            detail=(
                "Used to decide charge state only. Which nitrogen carries the proton "
                "is decided by the hydrogen-bond network."
            ),
            source="propka",
            location=str(location) if location else None,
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
            f"Key: {entry.key.describe()}.{saved} The raw .pka file is kept alongside "
            "the entry, so provenance survives caching."
        ),
        source="cache",
        location=str(entry.directory) if entry.directory else None,
    )


def _write_polymer_only(snapshot: StructureSnapshot, path: Path) -> Path:
    """Write just the polymer residues, preserving the original numbering."""
    from titan.structure.plan import _pdb_line

    lines: list[str] = []
    serial = 0
    for residue in sorted(snapshot.polymer_residues, key=lambda r: r.order):
        for atom in residue.atoms:
            if atom.altloc.strip() not in ("", "A"):
                continue  # propka handles one conformation
            serial += 1
            lines.append(_pdb_line("ATOM  ", serial, atom, residue))
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")
    return path


def find_propka(search_path: str | None = None) -> Path | None:
    """Locate propka3 outside an MD toolkit installation, if it exists."""
    found = shutil.which("propka3", path=search_path)
    return Path(found) if found else None
