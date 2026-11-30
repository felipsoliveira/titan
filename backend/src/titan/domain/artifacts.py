"""Artifacts and provenance.

Nothing in a TITAN project is "just a file". Every file the pipeline
produces carries the tool that made it, the exact argument vector, the
installation it came from, and the artifacts it was derived from. That is what
makes a build reproducible and what lets the UI explain any line of output.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from titan.domain.ids import sha256_file, short

ArtifactKind = Literal[
    "input_structure",
    "structure_revision",
    "ligand_structure",
    "ligand_mol2",
    "ligand_frcmod",
    "tleap_script",
    "tleap_log",
    "prmtop",
    "inpcrd",
    "pdb",
    "mdin",
    "report",
    "other",
]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class ToolInvocation(BaseModel):
    """A single external process execution, recorded verbatim."""

    tool: str
    argv: list[str]
    cwd: Path
    exit_code: int
    duration_seconds: float
    installation_id: str | None = None
    installation_version: str | None = None
    executable: Path | None = Field(
        default=None, description="The binary that ran, resolved to an absolute path"
    )
    environment: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "The constructed environment the process saw. Small by design — the runner "
            "builds it from an allowlist — and recorded in full so a build can be "
            "reproduced or explained later."
        ),
    )
    started_at: datetime = Field(default_factory=_now)

    @property
    def succeeded(self) -> bool:
        return self.exit_code == 0

    @property
    def command_line(self) -> str:
        """Reproducible one-liner for the UI's "show me the command" affordance."""
        return " ".join(_quote(part) for part in self.argv)


def _quote(part: str) -> str:
    return f"'{part}'" if any(ch.isspace() for ch in part) else part


class Artifact(BaseModel):
    """A file produced or consumed by the pipeline, with its provenance."""

    id: str
    kind: ArtifactKind
    path: Path = Field(description="Relative to the project root")
    sha256: str
    size_bytes: int
    created_at: datetime = Field(default_factory=_now)
    produced_by: ToolInvocation | None = None
    depends_on: list[str] = Field(
        default_factory=list, description="Ids of the artifacts this was derived from"
    )
    validated: bool = False
    note: str | None = None

    @classmethod
    def from_path(
        cls,
        path: Path,
        kind: ArtifactKind,
        *,
        project_root: Path | None = None,
        produced_by: ToolInvocation | None = None,
        depends_on: list[str] | None = None,
        note: str | None = None,
    ) -> "Artifact":
        absolute = Path(path).resolve()
        relative = (
            absolute.relative_to(Path(project_root).resolve())
            if project_root is not None
            else absolute
        )
        digest = sha256_file(absolute)
        return cls(
            id=f"{kind}-{short(digest)}",
            kind=kind,
            path=relative,
            sha256=digest,
            size_bytes=absolute.stat().st_size,
            produced_by=produced_by,
            depends_on=depends_on or [],
            note=note,
        )

    def resolve(self, project_root: Path) -> Path:
        return self.path if self.path.is_absolute() else Path(project_root) / self.path
