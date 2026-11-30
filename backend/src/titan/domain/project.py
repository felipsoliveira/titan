"""The project manifest — the single source of scientific truth.

The manifest holds decisions and references, never bulk data. Coordinates,
topologies and logs live on disk as artifacts; the manifest points at them by id
and hash. That keeps it small enough to diff, review and version-control, and it
is what lets TITAN tell the user *why* a downstream build went stale.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from titan import legacy
from titan.domain.artifacts import Artifact
from titan.domain.build import BuildRevision
from titan.domain.ids import sequential_id, stable_hash
from titan.domain.parameters import ParameterSet
from titan.domain.structure import StructureRevision
from titan.domain.system import SystemRecipe

SCHEMA_VERSION = 1
MANIFEST_FILENAME = "titan.project.json"


def _now() -> datetime:
    return datetime.now(timezone.utc)


class EnvironmentPin(BaseModel):
    """Which MD toolkit installation this project is bound to."""

    installation_id: str
    installation_root: Path
    version: str | None = None
    kind: str = "unknown"
    pinned_at: datetime = Field(default_factory=_now)


class ProjectManifest(BaseModel):
    """The portable scientific recipe for one MD system."""

    schema_version: int = SCHEMA_VERSION
    project_id: str
    name: str
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    environment: EnvironmentPin | None = None
    artifacts: dict[str, Artifact] = Field(default_factory=dict)
    structure_revisions: list[StructureRevision] = Field(default_factory=list)
    parameter_sets: list[ParameterSet] = Field(default_factory=list)
    recipe: SystemRecipe | None = None
    builds: list[BuildRevision] = Field(default_factory=list)

    active_structure_revision_id: str | None = None
    active_build_id: str | None = None

    # ---------------------------------------------------------------- lookups

    def artifact(self, artifact_id: str) -> Artifact:
        try:
            return self.artifacts[artifact_id]
        except KeyError:
            raise LookupError(f"Unknown artifact id {artifact_id!r}") from None

    def structure_revision(self, revision_id: str) -> StructureRevision:
        for revision in self.structure_revisions:
            if revision.id == revision_id:
                return revision
        raise LookupError(f"Unknown structure revision {revision_id!r}")

    def parameter_set(self, parameter_set_id: str) -> ParameterSet:
        for parameter_set in self.parameter_sets:
            if parameter_set.id == parameter_set_id:
                return parameter_set
        raise LookupError(f"Unknown parameter set {parameter_set_id!r}")

    @property
    def active_structure(self) -> StructureRevision | None:
        if self.active_structure_revision_id is None:
            return None
        return self.structure_revision(self.active_structure_revision_id)

    @property
    def active_build(self) -> BuildRevision | None:
        for build in self.builds:
            if build.id == self.active_build_id:
                return build
        return None

    # ---------------------------------------------------------------- mutation

    def register(self, artifact: Artifact) -> Artifact:
        self.artifacts[artifact.id] = artifact
        self.updated_at = _now()
        return artifact

    def add_structure_revision(self, revision: StructureRevision) -> StructureRevision:
        self.structure_revisions.append(revision)
        self.active_structure_revision_id = revision.id
        self.mark_stale_builds(reason="the structure revision changed")
        self.updated_at = _now()
        return revision

    def add_build(self, build: BuildRevision) -> BuildRevision:
        self.builds.append(build)
        if build.succeeded:
            self.active_build_id = build.id
        self.updated_at = _now()
        return build

    def next_id(self, prefix: str) -> str:
        counts = {
            "structure": len(self.structure_revisions),
            "build": len(self.builds),
            "param": len(self.parameter_sets),
        }
        return sequential_id(prefix, counts.get(prefix, 0) + 1)

    def mark_stale_builds(self, reason: str) -> list[BuildRevision]:
        """Invalidate downstream builds when an upstream decision changes.

        This is the mechanism that prevents the classic GUI failure mode where
        the interface looks current while the files on disk belong to an older
        configuration.
        """
        stale: list[BuildRevision] = []
        for build in self.builds:
            if build.status == "succeeded":
                build.status = "stale"
                build.diagnostics.append(
                    _stale_diagnostic(reason)
                )
                stale.append(build)
        if stale and self.active_build_id in {b.id for b in stale}:
            self.active_build_id = None
        return stale

    def recipe_hash(self) -> str | None:
        if self.recipe is None:
            return None
        return stable_hash(self.recipe.model_dump(mode="json"))

    # ------------------------------------------------------------ persistence

    def save(self, project_root: Path) -> Path:
        path = Path(project_root) / MANIFEST_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path

    @classmethod
    def load(cls, project_root: Path) -> "ProjectManifest":
        path = legacy.adopt_manifest(Path(project_root)) or Path(project_root) / MANIFEST_FILENAME
        manifest = cls.model_validate_json(path.read_text())
        if manifest.schema_version > SCHEMA_VERSION:
            raise ValueError(
                f"{path} was written by a newer TITAN "
                f"(schema {manifest.schema_version} > {SCHEMA_VERSION})."
            )
        return manifest


def _stale_diagnostic(reason: str):
    from titan.diagnostics import Diagnostic

    return Diagnostic(
        code="PROJECT.BUILD_STALE",
        severity="warning",
        title="This build no longer matches the project",
        detail=f"Marked stale because {reason}.",
        source="project.manifest",
        hint="Re-run the build to regenerate the topology from the current decisions.",
    )


ProjectStatus = Literal["draft", "built", "stale"]
