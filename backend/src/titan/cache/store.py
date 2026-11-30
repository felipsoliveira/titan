"""A content-addressed cache for expensive external tools.

`reduce` and `propka3` take about thirty seconds each on a 22,000-atom
tetramer. That is fine in a test suite and unacceptable behind a cursor: the
interface re-inspects whenever the user changes the pH, toggles a policy or
reopens a structure, and none of those need the tools to run again if nothing
they depend on changed.

Two rules make the cache safe to trust.

**The key includes everything that can change the answer** — the exact bytes fed
to the tool, the tool's version, its argument vector, and the parameters
interpreted downstream. A cache keyed on the file path would serve a stale
answer the moment the file was edited; one keyed on the structure alone would
serve a pH 7 result to a pH 5 question.

**The raw output is stored, not just the conclusion.** Provenance survives
caching: a cached inspection can still show the original `.pka` file it came
from, and a later version of the parser can re-read it without re-running the
tool.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

CACHE_VERSION = 1
"""Bump to invalidate every entry, e.g. when a parser changes meaning."""


class CacheKey(BaseModel, frozen=True):
    """Everything that determines a tool's answer."""

    tool: str
    tool_version: str | None = None
    argv: tuple[str, ...] = ()
    input_sha256: str = Field(description="Hash of the exact bytes given to the tool")
    parameters: tuple[tuple[str, str], ...] = Field(
        default=(),
        description="Downstream parameters that change interpretation, e.g. pH",
    )
    cache_version: int = CACHE_VERSION

    @classmethod
    def build(
        cls,
        *,
        tool: str,
        input_bytes: bytes | str,
        tool_version: str | None = None,
        argv: list[str] | tuple[str, ...] = (),
        parameters: dict[str, Any] | None = None,
    ) -> "CacheKey":
        payload = input_bytes.encode() if isinstance(input_bytes, str) else input_bytes
        return cls(
            tool=tool,
            tool_version=tool_version,
            argv=tuple(str(a) for a in argv),
            input_sha256=hashlib.sha256(payload).hexdigest(),
            parameters=tuple(
                sorted((str(k), str(v)) for k, v in (parameters or {}).items())
            ),
        )

    def digest(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    @property
    def short(self) -> str:
        return self.digest()[:16]

    def describe(self) -> str:
        parameters = ", ".join(f"{k}={v}" for k, v in self.parameters) or "none"
        return (
            f"{self.tool} {self.tool_version or '?'} "
            f"[{' '.join(self.argv)}] input={self.input_sha256[:12]} ({parameters})"
        )


class CacheEntry(BaseModel):
    """A cached answer, with the raw output that produced it."""

    key: CacheKey
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    normalized: dict[str, Any] = Field(default_factory=dict)
    raw_files: dict[str, str] = Field(
        default_factory=dict, description="Logical name -> filename inside the entry"
    )
    duration_seconds: float | None = Field(
        default=None, description="How long the original run took, for reporting"
    )
    directory: Path | None = None

    def raw_path(self, name: str) -> Path | None:
        if self.directory is None or name not in self.raw_files:
            return None
        candidate = self.directory / self.raw_files[name]
        return candidate if candidate.is_file() else None

    def raw_text(self, name: str) -> str | None:
        path = self.raw_path(name)
        return path.read_text(errors="replace") if path else None


class ToolCache:
    """A directory of cached tool runs, addressed by content."""

    def __init__(self, root: Path | str, *, enabled: bool = True) -> None:
        self.root = Path(root)
        self.enabled = enabled
        self.hits = 0
        self.misses = 0

    def _entry_dir(self, key: CacheKey) -> Path:
        digest = key.digest()
        return self.root / key.tool / digest[:2] / digest

    def get(self, key: CacheKey) -> CacheEntry | None:
        if not self.enabled:
            return None
        manifest = self._entry_dir(key) / "entry.json"
        if not manifest.is_file():
            self.misses += 1
            return None
        try:
            entry = CacheEntry.model_validate_json(manifest.read_text())
        except (OSError, ValueError):
            self.misses += 1
            return None

        # A key collision is impossible in practice, but a corrupted or
        # partially written entry is not: verify before trusting it.
        if entry.key.digest() != key.digest():
            self.misses += 1
            return None
        for name in entry.raw_files:
            if not (self._entry_dir(key) / entry.raw_files[name]).is_file():
                self.misses += 1
                return None

        entry.directory = self._entry_dir(key)
        self.hits += 1
        return entry

    def put(
        self,
        key: CacheKey,
        *,
        normalized: dict[str, Any],
        raw_files: dict[str, Path] | None = None,
        duration_seconds: float | None = None,
    ) -> CacheEntry:
        directory = self._entry_dir(key)
        directory.mkdir(parents=True, exist_ok=True)

        stored: dict[str, str] = {}
        for name, source in (raw_files or {}).items():
            source = Path(source)
            if not source.is_file():
                continue
            target = directory / source.name
            if source.resolve() != target.resolve():
                shutil.copy2(source, target)
            stored[name] = source.name

        entry = CacheEntry(
            key=key,
            normalized=normalized,
            raw_files=stored,
            duration_seconds=duration_seconds,
            directory=directory,
        )
        # Write to a sibling first so a crash cannot leave a half-written
        # manifest that `get` would have to guess about.
        pending = directory / "entry.json.partial"
        pending.write_text(entry.model_dump_json(indent=2))
        pending.replace(directory / "entry.json")
        return entry

    def clear(self, tool: str | None = None) -> int:
        target = self.root / tool if tool else self.root
        if not target.is_dir():
            return 0
        count = sum(1 for _ in target.rglob("entry.json"))
        shutil.rmtree(target, ignore_errors=True)
        return count

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses}
