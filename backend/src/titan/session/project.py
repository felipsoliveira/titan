"""A project, its runs, and what stops being true when something changes.

The state a pipeline interface gets wrong is `stale`. A user changes the input
structure, the Build step keeps its green tick, and the topology on screen
describes a file that no longer exists in the project. Nothing announces it,
because nothing was watching.

So invalidation is not a refresh button. Every run records the hashes of its
inputs and its configuration **when it starts**, and `reconcile` compares those
against the project as it is now. A run whose inputs moved becomes `stale`, and
so does everything downstream of it — transitively, because Build depending on a
stale Prepare is no more current than Prepare itself.

`stale` is deliberately not a severity. A warning is a finding about the
science; stale says the finding is about something else entirely.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path

from pydantic import BaseModel, Field

from titan import legacy
from titan.session.protocol import (
    CONSUMABLE_STATES,
    LIFECYCLE_VERSION,
    PROTOCOL_VERSION,
    STEP_DEPENDENCIES,
    STEP_LABELS,
    STEP_ORDER,
    ArtifactKind,
    ArtifactRecord,
    DiagnosticRecord,
    ExecutionFailure,
    ProjectView,
    RunRecord,
    RunState,
    StepView,
    ToolRecord,
    now,
    resolve_kind,
)

MANIFEST_NAME = "titan.project.json"

#: A scratch project nobody touched for this long, with no structure and no run,
#: is swept the next time one is created.
SCRATCH_MAX_IDLE_SECONDS = 24 * 3600


def scratch_dir() -> Path:
    return legacy.home() / "scratch"


def prune_scratch(base: Path, *, now_ts: float | None = None) -> None:
    """Delete abandoned scratch projects: idle, and holding no work at all."""
    cutoff = (now_ts if now_ts is not None else time.time()) - SCRATCH_MAX_IDLE_SECONDS
    for entry in base.iterdir():
        manifest = legacy.existing_manifest(entry) or entry / MANIFEST_NAME
        try:
            if not (entry.is_dir() and manifest.is_file()) or manifest.stat().st_mtime > cutoff:
                continue
            project = Project.model_validate_json(manifest.read_text())
            if project.temporary and project.structure_path is None and not project.runs:
                shutil.rmtree(entry)
        except (OSError, ValueError):
            continue                        # never let housekeeping break "New project"


class UnknownRun(KeyError):
    """A mutation named a run this project does not hold.

    Raised rather than returning `None`, because every one of these methods is
    called to change something: a silent no-op means a diagnostic a service
    produced never reached the record, and the run finishes looking clean.
    """


class ArtifactUnavailable(LookupError):
    """No artifact of the requested kind can be handed over, and why."""


class ArtifactAmbiguous(LookupError):
    """More than one artifact answers the request.

    Never resolved by picking. Every tie-break available here — newest run,
    newest file, first in the list — is a rule that would silently change which
    science the next step ran on.
    """


def hash_file(path: Path | str, *, limit: int = 1 << 20) -> str:
    """Identify a file by size and leading bytes.

    Enough to notice a replaced structure without reading a 3 GB trajectory.
    The size is included because a truncated file can share a prefix.
    """
    path = Path(path)
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    digest.update(str(path.stat().st_size).encode())
    with open(path, "rb") as handle:
        digest.update(handle.read(limit))
    return digest.hexdigest()[:32]


def hash_configuration(configuration: dict) -> str:
    """A stable hash of a settings dictionary."""
    encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()[:32]


class StepAvailability(BaseModel, frozen=True):
    """Whether this build can run a step at all."""

    step: str
    available: bool = True
    reason: str = ""


class Project(BaseModel):
    """The project state the shell persists and the interface renders."""

    protocol_version: int = PROTOCOL_VERSION
    project_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    name: str = "Untitled"
    root: Path
    structure_path: Path | None = None
    #: True for a scratch project made by "New project": it lives under the
    #: TITAN home until the user saves it somewhere (`save_as`). Defaulted,
    #: so a manifest written before this field existed opens as a permanent one.
    temporary: bool = False
    runs: list[RunRecord] = Field(default_factory=list)
    availability: dict[str, StepAvailability] = Field(default_factory=dict)
    created_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)

    # ------------------------------------------------------------ persistence

    @classmethod
    def create(cls, root: Path | str, name: str = "Untitled") -> "Project":
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        (root / "inputs").mkdir(exist_ok=True)
        (root / "runs").mkdir(exist_ok=True)
        project = cls(root=root, name=name)
        project.save()
        return project

    @classmethod
    def create_scratch(cls) -> "Project":
        """A throwaway project, opened at once, with no name or place chosen.

        It lives in `<TITAN_HOME>/scratch/` and is moved to a real
        location by `save_as`. Creating one first sweeps abandoned empty ones.
        """
        base = scratch_dir()
        base.mkdir(parents=True, exist_ok=True)
        prune_scratch(base)
        root = base / f"untitled-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}.titan"
        project = cls.create(root, "Untitled")
        project.temporary = True
        project.save()
        return project

    def discard(self) -> None:
        """Delete this project's folder. Only for a scratch project the user chose not to keep.

        Two things must both hold: the manifest says it is temporary, **and** it lives directly under the scratch
        folder. The first is a flag in a file; the second is where the folder actually is, so an edited manifest
        can never turn \"discard\" into a way to delete a folder the user cares about.
        """
        if not self.temporary:
            raise ValueError("only a temporary project can be discarded; this one has been saved")
        base = scratch_dir().resolve()
        root = Path(self.root).resolve()
        if root.parent != base:
            raise ValueError(f"{root} is not in the scratch folder {base}; refusing to delete it")
        shutil.rmtree(root)

    def save_as(self, destination: Path | str) -> None:
        """Move this project to `destination` and make it permanent.

        Refuses a destination that already holds anything, so a save can never
        overwrite someone's folder; a refused save changes nothing. Paths the
        manifest recorded inside the old root (artifacts, an in-project
        structure) are rebased onto the new one.
        """
        destination = Path(destination)
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise FileExistsError(f"{destination} already exists and is not empty")
        self.save()                         # what is in memory is what gets moved
        old_root = self.root
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            destination.rmdir()             # an empty folder a save dialog just made
        shutil.move(str(old_root), str(destination))

        manifest = destination / MANIFEST_NAME
        # Recorded paths are absolute; rewrite the old root's prefix, with the
        # separator, so `…/untitled-1` never matches `…/untitled-10`.
        text = manifest.read_text().replace(str(old_root) + "/", str(destination) + "/")
        manifest.write_text(text)
        fresh = type(self).model_validate_json(text)
        fresh.root = destination
        fresh.temporary = False
        fresh.name = destination.name.removesuffix(".titan") or "Untitled"
        fresh.save()
        for field in type(self).model_fields:
            setattr(self, field, getattr(fresh, field))

    @classmethod
    def open(cls, root: Path | str) -> "Project":
        root = Path(root)
        manifest = legacy.adopt_manifest(root)
        if manifest is None:
            raise FileNotFoundError(f"{root} is not a TITAN project")
        project = cls.model_validate_json(manifest.read_text())
        project.root = root          # the project may have been moved
        # Runs written before artifact contracts are re-offered their contract
        # here rather than at the point something tries to consume them, so the
        # project view a user opens already says which results are unverified.
        project.migrate_runs()
        return project

    def save(self) -> Path:
        self.updated_at = now()
        path = self.root / MANIFEST_NAME
        path.write_text(self.model_dump_json(indent=2))
        return path

    # ------------------------------------------------------------------ runs

    def latest(self, step: str) -> RunRecord | None:
        matching = [r for r in self.runs if r.step == step]
        return matching[-1] if matching else None

    def run_by_id(self, run_id: str) -> RunRecord | None:
        return next((r for r in self.runs if r.run_id == run_id), None)

    def start_run(
        self,
        step: str,
        *,
        input_paths: dict[str, Path | str] | None = None,
        configuration: dict | None = None,
    ) -> RunRecord:
        """Open a run, recording what it is about to consume.

        The hashes are taken now rather than at the end. A run that hashed its
        inputs on completion would always agree with itself, and invalidation
        would never fire.
        """
        record = RunRecord(
            run_id=uuid.uuid4().hex[:12],
            step=step,  # type: ignore[arg-type]
            state="running",
            depends_on=[
                run.run_id
                for dependency in STEP_DEPENDENCIES.get(step, ())
                if (run := self.latest(dependency)) is not None
            ],
            input_hashes={
                name: hash_file(path) for name, path in (input_paths or {}).items()
            },
            configuration_hash=hash_configuration(configuration or {}),
            started_at=now(),
        )
        self.runs.append(record)
        return record

    # ------------------------------------------------- the canonical record
    #
    # One place a run is changed: here, on the record this project holds. There
    # used to be two ways — mutate the record, or pass lists into `finish_run`
    # — and which one won was decided by an `or []` in the middle of
    # `finish_run`. `do_run_prepare` used the losing style and reported `passed`
    # with zero diagnostics and zero artifacts after an exception.
    #
    # Every method below appends. None of them replaces a list, because
    # replacing is how `SESSION.RUN_FAILED` disappeared from a record that had
    # just recorded it.

    def _record(self, run_id: str) -> RunRecord:
        record = next((r for r in self.runs if r.run_id == run_id), None)
        if record is None:
            raise UnknownRun(
                f"no run {run_id!r} in this project. It holds "
                f"{len(self.runs)} run(s): "
                f"{', '.join(f'{r.step}/{r.run_id}' for r in self.runs) or 'none'}."
            )
        return record

    def append_diagnostic(self, run_id: str, diagnostic) -> RunRecord:
        """Add one finding to a run, preserving everything already there."""
        record = self._record(run_id)
        record.diagnostics.append(DiagnosticRecord.of(diagnostic))
        return record

    def extend_diagnostics(self, run_id: str, diagnostics) -> RunRecord:
        """Add findings in the order given.

        Order is part of the content: detectors report in the order they ran,
        and a findings list that reorders itself between two views of the same
        run reads as a different result.
        """
        record = self._record(run_id)
        for diagnostic in diagnostics:
            record.diagnostics.append(DiagnosticRecord.of(diagnostic))
        return record

    def add_artifact(self, run_id: str, artifact: ArtifactRecord) -> RunRecord:
        """Record one produced file against a run.

        The type is checked rather than coerced. An `ArtifactRecord` carries a
        hash, a producer and a schema version; anything built loosely enough to
        be coerced here is missing at least one of them.
        """
        record = self._record(run_id)
        if not isinstance(artifact, ArtifactRecord):
            raise TypeError(
                f"add_artifact takes an ArtifactRecord, not {type(artifact).__name__}. "
                "Build one with session.contracts.artifact_record, which hashes "
                "the file and records who produced it."
            )
        record.artifacts.append(artifact)
        return record

    def extend_artifacts(self, run_id: str, artifacts) -> RunRecord:
        record = self._record(run_id)
        artifacts = list(artifacts)
        wrong = [a for a in artifacts if not isinstance(a, ArtifactRecord)]
        if wrong:
            raise TypeError(
                f"extend_artifacts takes ArtifactRecords; got "
                f"{', '.join(sorted({type(a).__name__ for a in wrong}))}."
            )
        record.artifacts.extend(artifacts)
        return record

    def add_tool(self, run_id: str, tool: ToolRecord) -> RunRecord:
        record = self._record(run_id)
        if not isinstance(tool, ToolRecord):
            raise TypeError(
                f"add_tool takes a ToolRecord, not {type(tool).__name__}"
            )
        record.tools.append(tool)
        return record

    def set_progress(self, run_id: str, progress: float, label: str = "") -> RunRecord:
        """Move a run's progress. Clamped, never inferred from a clock."""
        record = self._record(run_id)
        try:
            fraction = float(progress)
        except (TypeError, ValueError) as exc:
            raise TypeError(
                f"progress must be a number, not {type(progress).__name__}"
            ) from exc
        record.progress = max(0.0, min(1.0, fraction))
        if label:
            record.progress_label = label
        return record

    def mark_cancelled(self, run_id: str) -> RunRecord:
        """Record that a human stopped this run.

        A flag, not a state: the run may still be unwinding, and `settle` is the
        only thing that writes a terminal state. Diagnostics and artifacts
        already recorded stay — a cancelled run that got half way is allowed to
        say what it found before it stopped, as long as nothing consumes it.
        """
        record = self._record(run_id)
        record.cancellation_requested = True
        return record

    def mark_execution_failed(self, run_id: str, exception_info) -> RunRecord:
        """Record the exception a run did not survive.

        Accepts an exception, an `ExecutionFailure`, or a mapping. Also appends
        `SESSION.RUN_FAILED`, because the failure has to be visible in the
        findings list a user actually reads — and once appended, nothing removes
        it: `settle` reads it as operational and reaches `failed`.
        """
        import traceback as _traceback

        record = self._record(run_id)

        if isinstance(exception_info, ExecutionFailure):
            failure = exception_info
        elif isinstance(exception_info, BaseException):
            failure = ExecutionFailure(
                exception_type=type(exception_info).__name__,
                message=str(exception_info),
                traceback="".join(
                    _traceback.format_exception(
                        type(exception_info), exception_info,
                        exception_info.__traceback__,
                    )
                ),
            )
        elif isinstance(exception_info, dict):
            failure = ExecutionFailure(**exception_info)
        else:
            raise TypeError(
                "mark_execution_failed takes an exception, an ExecutionFailure "
                f"or a mapping, not {type(exception_info).__name__}"
            )

        record.execution_failure = failure
        label = failure.stage_label or STEP_LABELS.get(record.step, record.step)
        record.diagnostics.append(
            DiagnosticRecord(
                code="SESSION.RUN_FAILED",
                severity="critical",
                title=f"{label} failed: {failure.exception_type}",
                detail=failure.message or "No message was attached to the exception.",
                source="session.project",
                hint="Nothing was concluded about the science; the run did not complete.",
            )
        )
        return record

    # ------------------------------------------------------------- finishing

    def finish_run(self, run_id: str) -> RunRecord | None:
        """Close a run: validate what it produced, settle it, persist it.

        One argument, and it is the run's identity. Diagnostics and artifacts
        are not passed in, because passing them in was a second copy of state
        that could — and did — disagree with the record the project holds and
        the interface renders.

        The order matters and each step depends on the one before:

        1. find the canonical record — the same object `start_run` returned;
        2. validate its artifacts against the stage's contract, by reading them
           back off disk;
        3. let the record settle itself from the exception, the diagnostics and
           that verdict;
        4. persist, so the manifest and the reply cannot disagree;
        5. reconcile, so anything downstream is marked in the same round trip;
        6. return the record that was persisted — not a copy, not a rebuild.
        """
        record = next((r for r in self.runs if r.run_id == run_id), None)
        if record is None:
            return None

        from titan.session.contracts import validate_stage_artifacts

        try:
            validation = validate_stage_artifacts(
                stage=record.step,
                run_id=record.run_id,
                artifacts=list(record.artifacts),
                input_hashes=dict(record.input_hashes),
                project_root=self.root,
            )
        except Exception as exc:  # noqa: BLE001
            # Validation itself failing is an operational failure of this run,
            # not a reason to fall back to the old "diagnostics decide" path.
            # Falling back would mean the contract silently stopped applying.
            self.mark_execution_failed(
                record.run_id,
                ExecutionFailure(
                    exception_type=type(exc).__name__,
                    message=f"the artifact contract could not be evaluated: {exc}",
                    stage_label=STEP_LABELS.get(record.step, record.step),
                ),
            )
            validation = None

        record.settle(artifact_validation=validation)
        self.save()
        self.reconcile()
        return record

    def cancel_run(self, run_id: str) -> RunRecord | None:
        record = next((r for r in self.runs if r.run_id == run_id), None)
        if record is None or record.state != "running":
            return None
        record.cancellation_requested = True
        record.state = "cancelled"
        record.finished_at = now()
        return record

    # ---------------------------------------------------------- invalidation

    def current_inputs(self, step: str) -> dict[str, str]:
        """The hashes a run of `step` would record if it started now."""
        if step == "inspect":
            return (
                {"structure": hash_file(self.structure_path)}
                if self.structure_path
                else {}
            )
        # Every other step consumes an upstream step's artifacts rather than the
        # project's own files, so its currency is decided by the dependency
        # graph. `parameterize` used to be listed here, hashing the raw
        # structure it does not read — it consumes the prepared one — so a run
        # stayed "current" against a file that was not its input.
        return {}

    def reconcile(self) -> list[RunRecord]:
        """Mark every run whose inputs no longer describe this project.

        Two ways a run goes stale: its own inputs changed, or something it
        depends on did. The second is transitive — a Build on a stale Prepare is
        no more current than the Prepare — so this walks the step order forwards
        and lets staleness propagate.

        Returns the runs whose state changed, so the shell can emit exactly
        those events rather than re-sending the project.
        """
        changed: list[RunRecord] = []
        stale_steps: set[str] = set()

        for step in STEP_ORDER:
            record = self.latest(step)
            if record is None:
                continue
            if record.state in ("running", "cancelled", "stale"):
                if record.state == "stale":
                    stale_steps.add(step)
                continue

            reason = ""
            expected = self.current_inputs(step)
            for name, digest in expected.items():
                if record.input_hashes.get(name, "") != digest:
                    reason = f"the {name} changed since this ran"
                    break

            if not reason:
                upstream = [d for d in STEP_DEPENDENCIES.get(step, ()) if d in stale_steps]
                if upstream:
                    reason = (
                        f"{', '.join(STEP_LABELS.get(s, s) for s in upstream)} "
                        "is out of date"
                    )

            if not reason:
                # A dependency that was re-run since produces a different run id.
                for dependency in STEP_DEPENDENCIES.get(step, ()):
                    latest = self.latest(dependency)
                    if latest is not None and latest.run_id not in record.depends_on:
                        reason = f"{STEP_LABELS.get(dependency, dependency)} was re-run"
                        break

            if reason:
                record.state = "stale"
                record.stale_reason = reason
                record.stale_since = now()
                stale_steps.add(step)
                changed.append(record)

        return changed

    def set_structure(self, path: Path | str) -> list[RunRecord]:
        """Point the project at a structure, and invalidate what that changes."""
        self.structure_path = Path(path)
        return self.reconcile()

    # ------------------------------------------------------ typed artifacts

    def require_artifact(
        self,
        *,
        kind: ArtifactKind,
        producer_stage: str,
        require_current_inputs: bool = True,
    ) -> ArtifactRecord:
        """The one artifact of `kind` this project can hand to the next step.

        Replaces `_latest_artifact("inspection")`, which walked the runs
        backwards and returned the first record whose `kind` string matched and
        whose path existed. Four things were wrong with that, and all four are
        the same mistake — selecting a file by a property that is not identity:

        - it never looked at the run's *state*, so a `stale`, `blocked`,
          `failed` or `cancelled` run's output was as good as a passed one;
        - it never re-checked the hash, so a file edited after the run was
          handed over as though it were what the run produced;
        - it never looked at the *step*, so any future step emitting the same
          kind string would silently start winning;
        - it resolved every ambiguity by taking the first match, which is a rule
          about list order rather than about the science.

        What replaces it: the producing step's **latest run** is the only
        candidate. That is the project's own answer to "which inspection is the
        current one", and it is the same answer `reconcile` and `can_run` use,
        so the three cannot drift. If that run cannot supply the artifact, this
        raises and names the reason; it never falls back to an older run, whose
        plan describes a structure the project has since moved past.

        Nothing here selects by file name, extension, substring, modification
        time or "the most recent JSON".
        """
        record = self.latest(producer_stage)
        if record is None:
            raise ArtifactUnavailable(
                f"{STEP_LABELS.get(producer_stage, producer_stage)} has not run, "
                f"so there is no {kind.value} to consume."
            )
        if record.state not in CONSUMABLE_STATES:
            raise ArtifactUnavailable(
                f"the latest {STEP_LABELS.get(producer_stage, producer_stage)} run "
                f"is {record.state}; its artifacts cannot be consumed. "
                + (
                    f"({record.stale_reason}) " if record.stale_reason else ""
                )
                + "Re-run it."
            )

        if require_current_inputs:
            expected = self.current_inputs(producer_stage)
            drifted = [
                name
                for name, digest in expected.items()
                if record.input_hashes.get(name, "") != digest
            ]
            if drifted:
                raise ArtifactUnavailable(
                    f"the latest {STEP_LABELS.get(producer_stage, producer_stage)} "
                    f"run consumed a different {', '.join(sorted(drifted))} than "
                    "the project now holds, so its "
                    f"{kind.value} describes something else. Re-run it."
                )

        matches = [a for a in record.artifacts if resolve_kind(a.kind) is kind]
        if not matches:
            produced = sorted({a.kind for a in record.artifacts})
            raise ArtifactUnavailable(
                f"run {record.run_id} of "
                f"{STEP_LABELS.get(producer_stage, producer_stage)} produced no "
                f"{kind.value}. It produced: {', '.join(produced) or 'nothing'}."
            )
        if len(matches) > 1:
            raise ArtifactAmbiguous(
                f"run {record.run_id} recorded {len(matches)} artifacts of kind "
                f"{kind.value}: {', '.join(a.path for a in matches)}. There is no "
                "defensible way to choose between them here — any rule would be "
                "about list order or file name rather than about the science."
            )

        artifact = matches[0]
        path = Path(artifact.path)
        if not path.is_file():
            raise ArtifactUnavailable(
                f"the {kind.value} recorded by run {record.run_id} is not on "
                f"disk: {path}"
            )

        from titan.session.contracts import sha256_of

        if artifact.sha256:
            digest = sha256_of(path)
            if digest != artifact.sha256:
                raise ArtifactUnavailable(
                    f"the {kind.value} at {path} hashes to {digest[:16]}… and run "
                    f"{record.run_id} recorded {artifact.sha256[:16]}…. It was "
                    "changed after the run produced it, so it is not that run's "
                    "output."
                )
        else:
            raise ArtifactUnavailable(
                f"the {kind.value} recorded by run {record.run_id} carries no "
                "hash, so nothing can confirm it is the file that run wrote."
            )

        return artifact

    # ------------------------------------------------------- legacy records

    def migrate_runs(self) -> list[RunRecord]:
        """Bring runs written before artifact contracts into the current world.

        A `passed` written by lifecycle v1 and a `passed` written by v2 are the
        same word for two different claims: the first means "nothing blocking
        was reported", the second means "the artifacts were read back and
        verified". Leaving them indistinguishable would let an old green tick
        stand in for a checked one.

        History is not deleted and states are not rewritten wholesale. Each old
        run is offered its stage's contract:

        - if its artifacts are still on disk and satisfy the contract, it is
          re-settled and carries `artifact_contract_validated`, having actually
          earned it;
        - if they do not, the *state is left alone* and a
          `SESSION.LEGACY_RUN_UNVERIFIED` diagnostic is attached saying so. The
          run is not retroactively failed — it may well have been correct, and
          claiming it failed would be inventing a result the same way claiming
          it passed did.

        `consumable` is what changes in practice: `can_run` and
        `require_artifact` both re-check, so an unverified legacy run cannot
        quietly feed the next step.

        Returns the runs it touched.
        """
        from titan.session.contracts import validate_stage_artifacts

        touched: list[RunRecord] = []
        for record in self.runs:
            if record.lifecycle_version >= LIFECYCLE_VERSION:
                continue
            if record.state in ("pending", "running"):
                continue

            record.lifecycle_version = LIFECYCLE_VERSION
            record.settled_by_version = f"migration/{LIFECYCLE_VERSION}"
            touched.append(record)

            validation = validate_stage_artifacts(
                stage=record.step,
                run_id=record.run_id,
                artifacts=list(record.artifacts),
                input_hashes=dict(record.input_hashes),
                project_root=self.root,
            )
            if not validation.applicable:
                # No contract for this step; there is nothing to have verified,
                # and nothing to claim.
                record.artifact_validation = validation
                continue

            if validation.satisfied:
                record.artifact_validation = validation
                record.artifact_contract_validated = True
                continue

            # The artifacts do not check out. Say so, keep the state.
            record.artifact_validation = validation
            record.artifact_contract_validated = False
            if not any(
                d.code == "SESSION.LEGACY_RUN_UNVERIFIED" for d in record.diagnostics
            ):
                missing = ", ".join(validation.missing_kinds) or "none named"
                record.diagnostics.append(
                    DiagnosticRecord(
                        code="SESSION.LEGACY_RUN_UNVERIFIED",
                        severity="warning",
                        title=(
                            f"This {STEP_LABELS.get(record.step, record.step)} run "
                            "predates the artifact contract and cannot be verified"
                        ),
                        detail=(
                            f"It was settled by lifecycle v{0}, which decided the "
                            "state from diagnostics alone and never read the "
                            "artifacts back. Re-checking now against the current "
                            f"contract, these are missing or unverifiable: {missing}. "
                            "The recorded state is left as it was found — it may "
                            "well have been right — but nothing downstream will "
                            "consume it until this step is re-run."
                        ),
                        source="session.project",
                        location=record.run_id,
                        hint=f"Re-run {STEP_LABELS.get(record.step, record.step)}.",
                    )
                )
        return touched

    def unverified_runs(self) -> list[RunRecord]:
        """Runs holding a state nothing has checked against a contract."""
        return [
            r
            for r in self.runs
            if r.state in CONSUMABLE_STATES and not r.artifact_contract_validated
        ]

    # ------------------------------------------------------------- rendering

    def step_view(self, step: str) -> StepView:
        record = self.latest(step)
        availability = self.availability.get(
            step, StepAvailability(step=step, available=True)
        )
        state: RunState = record.state if record else "pending"
        return StepView(
            step=step,  # type: ignore[arg-type]
            label=STEP_LABELS.get(step, step.title()),
            state=state,
            depends_on=list(STEP_DEPENDENCIES.get(step, ())),
            latest_run_id=record.run_id if record else None,
            available=availability.available,
            unavailable_reason=availability.reason,
        )

    def view(self) -> ProjectView:
        return ProjectView(
            project_id=self.project_id,
            name=self.name,
            root=str(self.root),
            structure_path=str(self.structure_path) if self.structure_path else None,
            temporary=self.temporary,
            steps=[self.step_view(step) for step in STEP_ORDER],
            runs=list(self.runs),
            created_at=self.created_at,
            updated_at=self.updated_at,
        )

    def can_run(self, step: str) -> tuple[bool, str]:
        """Whether `step` may start, and why not if it may not."""
        availability = self.availability.get(step)
        if availability is not None and not availability.available:
            return False, availability.reason
        if step in ("inspect", "parameterize") and self.structure_path is None:
            return False, "No structure has been selected."
        for dependency in STEP_DEPENDENCIES.get(step, ()):
            record = self.latest(dependency)
            if record is None:
                return False, f"{STEP_LABELS.get(dependency, dependency)} has not run."
            if record.state not in CONSUMABLE_STATES:
                return False, (
                    f"{STEP_LABELS.get(dependency, dependency)} is "
                    f"{record.state}; its artifacts cannot be consumed."
                )
            # A consumable state is necessary and not sufficient. A run settled
            # before artifact contracts existed reached `passed` from its
            # diagnostics alone, and nothing ever read its output back.
            if not record.artifact_contract_validated:
                from titan.session.contracts import contract_for

                if contract_for(dependency) is not None:
                    return False, (
                        f"{STEP_LABELS.get(dependency, dependency)} reports "
                        f"{record.state}, and its artifacts have never been "
                        "verified against the contract for that step — it was "
                        "settled by an older lifecycle. Re-run it."
                    )
        return True, ""
