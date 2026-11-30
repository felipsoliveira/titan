"""Build revisions: the outcome of running the tLEAP compiler.

A build is a transaction. It runs in its own directory, produces its own
artifacts, and either succeeds with a validated topology or fails with
diagnostics. Nothing is ever overwritten in place.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.domain.artifacts import Artifact

BuildStatus = Literal["pending", "running", "succeeded", "failed", "stale"]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class BuildMetrics(BaseModel):
    """Numbers the user should see before trusting a topology."""

    atom_count: int | None = None
    residue_count: int | None = None
    water_count: int | None = None
    ions_added: dict[str, int] = Field(default_factory=dict)
    solute_charge: float | None = Field(
        default=None, description="Unit charge before neutralisation"
    )
    final_charge: float | None = Field(default=None, description="Unit charge after ions")
    box_dimensions: tuple[float, float, float] | None = None
    box_volume_angstrom3: float | None = None
    box_angles: tuple[float, float, float] | None = None

    @property
    def neutral(self) -> bool:
        return self.final_charge is not None and abs(self.final_charge) < 1e-4


class BuildRevision(BaseModel):
    """One execution of the tLEAP compiler against one recipe."""

    id: str
    created_at: datetime = Field(default_factory=_now)
    recipe_hash: str = Field(description="Hash of the SystemRecipe that produced this build")
    structure_revision_id: str
    installation_id: str
    installation_version: str | None = None

    status: BuildStatus = "pending"
    workdir: Path
    artifacts: list[Artifact] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    metrics: BuildMetrics = Field(default_factory=BuildMetrics)
    duration_seconds: float | None = None

    @property
    def succeeded(self) -> bool:
        return self.status == "succeeded"

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def warnings(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "warning"]

    def artifact(self, kind: str) -> Artifact | None:
        for candidate in self.artifacts:
            if candidate.kind == kind:
                return candidate
        return None

    @property
    def topology(self) -> Artifact | None:
        return self.artifact("prmtop")

    @property
    def coordinates(self) -> Artifact | None:
        return self.artifact("inpcrd")
