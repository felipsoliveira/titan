"""Structured diagnostics.

Every tool wrapper translates raw output into `Diagnostic` objects, but the raw
log is always preserved alongside them. The UI renders diagnostics; the user can
always fall back to the original text.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Severity = Literal["info", "warning", "error", "critical"]

_ORDER: dict[Severity, int] = {"info": 0, "warning": 1, "error": 2, "critical": 3}


class Diagnostic(BaseModel):
    """A single machine-readable finding."""

    code: str = Field(description="Stable identifier, e.g. 'LEAP.MISSING_BOND_PARAM'")
    severity: Severity
    title: str
    detail: str = ""
    source: str = Field(default="titan", description="Producing tool or module")
    location: str | None = Field(
        default=None, description="Where it applies: file:line, residue id, unit name"
    )
    hint: str | None = Field(default=None, description="Actionable next step for the user")
    raw: str | None = Field(default=None, description="Original log text, verbatim")

    @property
    def blocking(self) -> bool:
        return _ORDER[self.severity] >= _ORDER["error"]


class DiagnosticBag(BaseModel):
    """Ordered collection with convenience predicates."""

    items: list[Diagnostic] = Field(default_factory=list)

    def add(self, diagnostic: Diagnostic) -> None:
        self.items.append(diagnostic)

    def extend(self, diagnostics: list[Diagnostic]) -> None:
        self.items.extend(diagnostics)

    def of(self, *severities: Severity) -> list[Diagnostic]:
        wanted = set(severities)
        return [d for d in self.items if d.severity in wanted]

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.items if d.blocking]

    @property
    def warnings(self) -> list[Diagnostic]:
        return [d for d in self.items if d.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    @property
    def worst(self) -> Severity | None:
        if not self.items:
            return None
        return max((d.severity for d in self.items), key=lambda s: _ORDER[s])

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):  # type: ignore[override]
        return iter(self.items)
