"""The wire contract between the backend, the Tauri shell and the interface.

Three processes have to agree on what a pipeline step is and what it means for
one to have passed. The rule that shapes everything here:

**The frontend never decides that a step succeeded.** A run reaches `passed`
because the backend said so, having read the artifacts it produced. An interface
that inferred success from "the process exited" would show a green tick over a
tleap run that exited 0 with three ions silently dropped — which is the exact
failure ADR 0005 exists for.

Every message is versioned. A shell built against v1 talking to a backend
speaking v2 must fail loudly at the handshake rather than misread a field.

Every message is JSON-serialisable. No object here holds a file handle, a
subprocess, a numpy array or a path the frontend is expected to open itself; the
shell mediates the filesystem, and the backend mediates MD toolkit.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: Bumped when a message changes shape in a way an older peer would misread.
PROTOCOL_VERSION = 1

#: Bumped when the *lifecycle* changes — how a run reaches its final state —
#: rather than when a message changes shape. A run carries the version that
#: settled it, so a record written before artifact contracts existed is
#: distinguishable from one that was actually verified against them. Without
#: this, "passed" written by v1 and "passed" written by v2 are the same word for
#: two different claims.
#:
#: 1 — diagnostics alone decided the state; artifacts were never checked.
#: 2 — the stage's artifact contract is validated before the state is settled.
LIFECYCLE_VERSION = 2

#: The canonical state of one pipeline run. These are the only values; an
#: interface that invents an eighth has diverged from the backend.
RunState = Literal[
    "pending",
    "running",
    "passed",
    "warning",
    "blocked",
    "failed",
    "stale",
    "cancelled",
]

RUN_STATES: tuple[RunState, ...] = (
    "pending", "running", "passed", "warning", "blocked", "failed",
    "stale", "cancelled",
)

#: What each state means, in the words the interface shows.
#:
#: Three of these are easy to collapse into one another and must not be.
#:
#: `stale` is not a kind of warning: a warning is a finding about the science,
#: and stale means the result is no longer about the current inputs at all.
#:
#: `failed` is not a kind of `blocked`. Blocked is a *scientific* verdict — the
#: step ran, read its inputs, and reported a condition that stops the pipeline
#: here; the finding is the answer. Failed means the step did not produce a
#: verdict at all: it raised, a tool died, a file could not be written or read
#: back, a hash disagreed, or a required artifact is absent. A user who reads
#: `failed` as `blocked` will go looking for a chemistry problem that is not
#: there; one who reads `blocked` as `failed` will retry a run that will always
#: reach the same correct conclusion.
STATE_DESCRIPTIONS: dict[str, str] = {
    "pending": "Not run yet.",
    "running": "In progress.",
    "passed": "Completed; the backend verified its artifacts.",
    "warning": "Completed with findings that do not block the next step.",
    "blocked": "Completed with findings that stop the pipeline here.",
    "failed": "Did not complete. The step errored, a tool failed, or a required "
              "artifact is missing, unreadable or does not match its hash. "
              "Nothing was concluded about the science.",
    "stale": "An input or setting changed after this ran. The result describes "
             "something other than the current project.",
    "cancelled": "Stopped before it finished. No result.",
}

#: States that permit a later step to consume this one's artifacts.
CONSUMABLE_STATES: frozenset[str] = frozenset({"passed", "warning"})

#: States a run may hold once it has stopped. `settle` must reach one of these;
#: leaving `running` on a finished run is the defect this set exists to catch.
TERMINAL_STATES: frozenset[str] = frozenset(
    {"passed", "warning", "blocked", "failed", "stale", "cancelled"}
)


class ArtifactKind(str, Enum):
    """What a produced file *is*, as a closed set.

    A string kind let any step claim any name, and the consumer matched on a
    substring. These are the only kinds a contract can require, which is what
    makes "the inspection report" a resolvable request rather than a guess.
    """

    INSPECTION_REPORT = "inspection_report"
    INSPECTION_SCENE = "inspection_scene"
    PREPARED_STRUCTURE = "prepared_structure"
    PREPARATION_MAPPING = "preparation_mapping"
    APPLIED_OPERATIONS = "applied_operations"
    PREPARATION_PROVENANCE = "preparation_provenance"
    PARAMETERIZATION_MANIFEST = "parameterization_manifest"
    COMPONENT_INVENTORY = "component_inventory"
    ROUTE_DECISIONS = "route_decisions"
    COMPONENT_MAPPINGS = "component_mappings"
    PARAMETERIZATION_PROVENANCE = "parameterization_provenance"
    VALIDATION_REPORT = "validation_report"
    #: Optional, and the only optional kind there is. A scene carrying both the
    #: original and the prepared structure plus the mapping between them is what
    #: makes the viewport's Original / Prepared toggle possible without the
    #: interface building a structure view of its own. Prepare is not *invalid*
    #: without it — the four required kinds are the result — but the toggle is
    #: dead until it exists, so it is declared rather than assumed.
    PREPARED_SCENE = "prepared_scene"


#: Kinds written before `ArtifactKind` existed, and what they are now.
#:
#: Kept rather than rewritten in place: a project manifest on disk is history,
#: and silently rewriting `scene` to `inspection_scene` on open would destroy
#: the evidence that the run predates the contract. Resolution happens at read
#: time; migration records what it found.
LEGACY_ARTIFACT_KINDS: dict[str, ArtifactKind] = {
    "inspection": ArtifactKind.INSPECTION_REPORT,
    "scene": ArtifactKind.INSPECTION_SCENE,
    "mapping": ArtifactKind.PREPARATION_MAPPING,
    "prepared_structure": ArtifactKind.PREPARED_STRUCTURE,
}


def resolve_kind(raw: str | ArtifactKind) -> ArtifactKind | None:
    """The canonical kind for a recorded string, or None if it names nothing."""
    if isinstance(raw, ArtifactKind):
        return raw
    try:
        return ArtifactKind(raw)
    except ValueError:
        return LEGACY_ARTIFACT_KINDS.get(raw)


#: Diagnostic namespaces that report *machinery*, not science.
#:
#: The distinction decides `failed` against `blocked`, so it cannot be a
#: judgement call at each call site. A blocking diagnostic in one of these
#: namespaces means the step could not do its job; a blocking diagnostic
#: anywhere else means the step did its job and the answer stops the pipeline.
OPERATIONAL_DIAGNOSTIC_PREFIXES: tuple[str, ...] = (
    "SESSION.", "ARTIFACT.", "LIFECYCLE.",
)

#: Individual codes outside those namespaces that are still operational.
OPERATIONAL_DIAGNOSTIC_CODES: frozenset[str] = frozenset({
    "INSPECTION.ARTIFACT_INVALID",
    "PREPARE.PLAN_INVALID",
    "PREPARE.DECISION_INVALID",
    "PREPARE.EXECUTION_FAILED",
    "PREPARE.STAGING_FAILED",
    "PREPARE.WRITE_FAILED",
    "PREPARE.HASH_FAILED",
    "PREPARE.COMMIT_FAILED",
    "PARAMETERIZATION.EXECUTION_FAILED",
    "PARAMETERIZATION.STAGING_FAILED",
    "PARAMETERIZATION.COMMIT_FAILED",
})

#: The pipeline steps this slice can actually drive. Steps the backend does not
#: implement are absent rather than shown greyed out with invented data.
StepId = Literal[
    "inspect",
    "prepare",
    "parameterize",
    "build",
    "protocol",
    "trajectory",
]

STEP_ORDER: tuple[StepId, ...] = (
    "inspect", "prepare", "parameterize", "build", "protocol", "trajectory",
)

#: What each step needs before it can run. Invalidation walks this graph.
STEP_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "inspect": (),
    "prepare": ("inspect",),
    # Parameterize consumes the *prepared* structure, not the raw one: the
    # protonation states, the renumbering and the resolved alternate locations
    # are all things it has to see, and all of them are decided by Prepare.
    "parameterize": ("prepare",),
    "build": ("prepare", "parameterize"),
    "protocol": ("build",),
    "trajectory": ("protocol",),
}

STEP_LABELS: dict[str, str] = {
    "inspect": "Inspect",
    "prepare": "Prepare",
    "parameterize": "Parameterise",
    "build": "Build",
    "protocol": "Protocol",
    "trajectory": "Trajectory",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ToolRecord(BaseModel, frozen=True):
    """One external program a run depended on, and which one it was."""

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    name: str
    version: str = ""
    executable: str = ""
    installation_id: str = ""


class ArtifactRecord(BaseModel, frozen=True):
    """A file a run produced, identified by content and by who produced it.

    `kind` and `path` were once the whole record, and that was enough to find a
    file and not enough to know whether it was the right one. A consumer asking
    for "the inspection" got the first match in reverse run order — from a run
    of any step, in any state, whose content may since have changed on disk.

    The provenance fields close each of those: `stage` and `producer_run_id` say
    which run of which step wrote it, `input_hashes` say what that run consumed,
    `sha256` says what the bytes were, and `schema_version` says which shape the
    reader should expect. Every one of them is checked before an artifact is
    handed to the next step.
    """

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    #: Defaulted rather than required, because a manifest written before this
    #: field existed must still open. A record created now always carries one.
    artifact_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    kind: str
    #: The step that produced this. Empty on records written before contracts.
    stage: str = ""
    producer_run_id: str = ""
    path: str
    sha256: str = ""
    bytes: int = 0
    #: The shape of the file's contents. 0 means "written before the loader
    #: was versioned"; a reader must treat that as unverified, not as v1.
    schema_version: int = 0
    #: What the producing run consumed, copied onto the artifact so a consumer
    #: can check currency without walking back to the run record.
    input_hashes: dict[str, str] = Field(default_factory=dict)
    created_at: str = ""
    description: str = ""

    @property
    def resolved_kind(self) -> ArtifactKind | None:
        return resolve_kind(self.kind)


class DiagnosticRecord(BaseModel, frozen=True):
    """A `Diagnostic`, flattened for the wire.

    Deliberately a copy rather than the domain object: the interface must not
    acquire a dependency on the backend's internal model, and a diagnostic that
    crosses the wire is a fact about a run rather than a live object.
    """

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    code: str
    severity: str
    title: str
    detail: str = ""
    source: str = ""
    location: str | None = None
    hint: str | None = None

    @property
    def blocking(self) -> bool:
        return self.severity in ("error", "critical")

    @property
    def operational(self) -> bool:
        """Whether this reports broken machinery rather than a scientific verdict.

        This is the whole of the `failed` / `blocked` decision, in one place, so
        that no call site gets to make it by feel. See
        `OPERATIONAL_DIAGNOSTIC_PREFIXES`.
        """
        if not self.blocking:
            return False
        return (
            self.code.startswith(OPERATIONAL_DIAGNOSTIC_PREFIXES)
            or self.code in OPERATIONAL_DIAGNOSTIC_CODES
        )

    @classmethod
    def of(cls, diagnostic) -> "DiagnosticRecord":
        """Accept a domain `Diagnostic`, or a record, or a plain mapping.

        The mutation API takes whatever a service hands it. Refusing anything
        but one exact type there would push conversion out to every call site,
        which is where the two-call-style divergence started.
        """
        if isinstance(diagnostic, cls):
            return diagnostic
        if isinstance(diagnostic, dict):
            return cls(**{k: v for k, v in diagnostic.items() if k in cls.model_fields})
        return cls(
            code=diagnostic.code,
            severity=diagnostic.severity,
            title=diagnostic.title,
            detail=diagnostic.detail,
            source=diagnostic.source,
            location=diagnostic.location,
            hint=diagnostic.hint,
        )


class ExecutionFailure(BaseModel, frozen=True):
    """An exception a run did not survive, kept as a fact about the run.

    Recorded separately from the diagnostics because it is not a finding: no
    detector produced it and no scientific reading of it is possible. `settle`
    reads this first, so a run that raised can never be talked into `passed` by
    whatever diagnostics happened to be appended before the raise.
    """

    model_config = ConfigDict(extra="forbid")

    exception_type: str
    message: str = ""
    stage_label: str = ""
    traceback: str = ""
    at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


class ArtifactValidation(BaseModel, frozen=True):
    """The verdict of a stage's artifact contract on one run.

    `applicable` is False for a step that has no contract registered. That is
    deliberately distinct from `satisfied=True`: "nothing was required" and
    "everything required was verified" are different claims, and only the
    second may be reported to a user as a checked result.
    """

    model_config = ConfigDict(extra="forbid")

    stage: str
    applicable: bool = True
    satisfied: bool = False
    contract_version: int = LIFECYCLE_VERSION
    required_kinds: list[str] = Field(default_factory=list)
    present_kinds: list[str] = Field(default_factory=list)
    missing_kinds: list[str] = Field(default_factory=list)
    diagnostics: list[DiagnosticRecord] = Field(default_factory=list)
    validated_at: str = Field(default_factory=now)

    @classmethod
    def not_applicable(cls, stage: str) -> "ArtifactValidation":
        return cls(stage=stage, applicable=False, satisfied=False)


class RunRecord(BaseModel):
    """One execution of one step, with everything needed to judge it.

    `input_hashes` and `configuration_hash` are what invalidation compares. They
    are recorded when the run *starts*, so a later change is detectable — a run
    that hashed its inputs afterwards would always agree with itself.
    """

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    run_id: str
    step: StepId
    state: RunState = "pending"
    protocol_version: int = PROTOCOL_VERSION

    depends_on: list[str] = Field(default_factory=list)
    input_hashes: dict[str, str] = Field(default_factory=dict)
    configuration_hash: str = ""

    tools: list[ToolRecord] = Field(default_factory=list)
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    progress_label: str = ""

    diagnostics: list[DiagnosticRecord] = Field(default_factory=list)
    artifacts: list[ArtifactRecord] = Field(default_factory=list)

    started_at: str | None = None
    finished_at: str | None = None

    #: Set when the run became `stale`, naming what changed. Without this the
    #: interface can only say "something changed", which is not actionable.
    stale_reason: str = ""
    stale_since: str | None = None

    # ------------------------------------------------------------ lifecycle
    #
    # Everything below is what `settle` reads and what it writes. A run carries
    # its own verdict and the evidence for it, so a record read back from disk
    # can be judged without re-running anything.

    #: True once a cancellation has been requested. Kept as a flag rather than
    #: written straight into `state`, because a run can be cancelled while it is
    #: still unwinding and `state` must not be terminal until `settle` says so.
    cancellation_requested: bool = False

    #: The exception the run did not survive, if any.
    execution_failure: ExecutionFailure | None = None

    #: The contract's verdict on this run's artifacts.
    artifact_validation: ArtifactValidation | None = None

    #: 0 means the record was settled before artifact contracts existed. A
    #: `passed` at version 0 is a weaker claim than a `passed` at version 2, and
    #: migration is allowed to say so rather than having to guess.
    lifecycle_version: int = 0
    artifact_contract_validated: bool = False
    settled_by_version: str = ""

    @property
    def blocking(self) -> list[DiagnosticRecord]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def operational_failures(self) -> list[DiagnosticRecord]:
        return [d for d in self.diagnostics if d.operational]

    @property
    def scientific_blockers(self) -> list[DiagnosticRecord]:
        return [d for d in self.diagnostics if d.blocking and not d.operational]

    @property
    def consumable(self) -> bool:
        return self.state in CONSUMABLE_STATES

    def settle(self, *, artifact_validation: ArtifactValidation | None = None) -> "RunRecord":
        """Decide this run's final state, on this run, from what it holds.

        This used to *return* a state and leave the assignment to the caller,
        which meant two call sites did `record.state = record.settle()`, one did
        `record.settle()` and threw the answer away, and the state that reached
        disk depended on which. It now writes its own verdict and returns
        `self`, so there is nothing for a caller to forget.

        The order is the whole contract, and each rung answers a different
        question:

        1. **stale** — this record is no longer about the current project. That
           supersedes any verdict about the run itself.
        2. **cancelled** — a human stopped it. Not a failure and not a result.
        3. **failed** — it raised, or it reported an *operational* blocker
           (`SESSION.RUN_FAILED` and friends). The machinery broke; there is no
           scientific reading of the outcome.
        4. **blocked** — it ran, read its inputs, and found a condition that
           stops the pipeline. The finding *is* the answer, so its artifacts are
           not demanded.
        5. **failed** — the stage's artifact contract is not satisfied. A step
           that concluded successfully and did not write what it promised did
           not conclude successfully.
        6. **warning** — findings that do not block, over verified artifacts.
        7. **passed** — and only here.

        Idempotent: every rung is derived from stored fields, so settling twice
        reaches the same state, and `finished_at` is stamped once.

        Nothing outside the backend may call this, and no call site may write
        `state` directly.
        """
        if artifact_validation is not None:
            self.artifact_validation = artifact_validation
        validation = self.artifact_validation

        self.finished_at = self.finished_at or now()
        self.lifecycle_version = LIFECYCLE_VERSION
        self.settled_by_version = f"lifecycle/{LIFECYCLE_VERSION}"
        # Only a contract that ran *and* was satisfied counts as validated. A
        # step with no contract is not a verified step.
        self.artifact_contract_validated = bool(
            validation is not None and validation.applicable and validation.satisfied
        )

        if self.state == "stale":
            return self
        if self.cancellation_requested or self.state == "cancelled":
            # Not driven to 1.0. A cancelled run stopped part-way, and a full
            # bar over "Cancelled" claims work that was never done.
            self.state = "cancelled"
            return self

        self.progress = 1.0

        # The contract's own findings are held back from the rungs above.
        #
        # They are operational by code — `ARTIFACT.REQUIRED_MISSING` and the
        # rest — so counting them at rung 3 made every unsatisfied contract
        # `failed`, including runs that had legitimately stopped at rung 4. A
        # blocked inspection produces no artifacts *because* it is blocked, and
        # reporting that as broken machinery sends the user looking for a failed
        # tool instead of reading the finding that stopped the pipeline.
        #
        # Excluding them by key also makes settling twice stable: the keys
        # appended below are exactly the ones excluded here.
        held_back = (
            {(d.code, d.title, d.location) for d in validation.diagnostics}
            if validation is not None
            else set()
        )
        own_failures = [
            d
            for d in self.operational_failures
            if (d.code, d.title, d.location) not in held_back
        ]

        if self.execution_failure is not None or own_failures:
            self.state = "failed"
            return self
        if self.scientific_blockers:
            self.state = "blocked"
            return self

        if validation is not None and validation.applicable and not validation.satisfied:
            # Only now do the contract's findings join the record, so the reason
            # for `failed` travels with it in the list a user actually reads.
            # De-duplicated, so re-settling does not double them.
            seen = {(d.code, d.title, d.location) for d in self.diagnostics}
            for diagnostic in validation.diagnostics:
                key = (diagnostic.code, diagnostic.title, diagnostic.location)
                if key not in seen:
                    self.diagnostics.append(diagnostic)
                    seen.add(key)
            self.state = "failed"
            return self

        if any(d.severity == "warning" for d in self.diagnostics):
            self.state = "warning"
        else:
            self.state = "passed"
        return self


class StepView(BaseModel):
    """A step as the pipeline strip shows it."""

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    step: StepId
    label: str
    state: RunState = "pending"
    depends_on: list[str] = Field(default_factory=list)
    latest_run_id: str | None = None
    available: bool = Field(
        default=True,
        description="False when the backend cannot run this step in this build",
    )
    unavailable_reason: str = ""


class ProjectView(BaseModel):
    """The whole project as one serialisable snapshot."""

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    protocol_version: int = PROTOCOL_VERSION
    project_id: str
    name: str
    root: str
    structure_path: str | None = None
    temporary: bool = False
    steps: list[StepView] = Field(default_factory=list)
    runs: list[RunRecord] = Field(default_factory=list)
    created_at: str = Field(default_factory=now)
    updated_at: str = Field(default_factory=now)

    def run(self, run_id: str) -> RunRecord | None:
        return next((r for r in self.runs if r.run_id == run_id), None)

    def latest(self, step: str) -> RunRecord | None:
        matching = [r for r in self.runs if r.step == step]
        return matching[-1] if matching else None


# ------------------------------------------------------------- messages


EventType = Literal[
    "hello",
    "project.opened",
    "project.updated",
    "project.closed",
    "copilot.progress",
    "run.started",
    "run.progress",
    # Which named phase a run has entered, and whether that phase has a
    # meaningful fraction. `run.progress` alone could not express "propka3 is
    # running and nobody knows how long it will take", so the interface either
    # froze at one number or a timer invented one. `determinate=False` tells it
    # to show activity without a percentage.
    "run.phase",
    "run.log",
    "run.finished",
    "run.cancelled",
    "run.invalidated",
    "structure.opened",
    "error",
]


class Event(BaseModel):
    """One message from the backend to the shell.

    A flat envelope with a typed payload rather than a union, so an older peer
    can log an unrecognised `type` instead of failing to parse the stream.
    """

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    protocol_version: int = PROTOCOL_VERSION
    type: EventType
    at: str = Field(default_factory=now)
    run_id: str | None = None
    project_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)

    def to_line(self) -> str:
        return self.model_dump_json()


class Request(BaseModel):
    """One command from the shell to the backend."""

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    protocol_version: int = PROTOCOL_VERSION
    id: str
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


class Response(BaseModel):
    """The reply to a `Request`. Errors are values, not exceptions on the wire."""

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    protocol_version: int = PROTOCOL_VERSION
    id: str
    ok: bool = True
    result: dict[str, Any] = Field(default_factory=dict)
    error: str = ""
    error_code: str = ""

    def to_line(self) -> str:
        return self.model_dump_json()


class ProtocolMismatch(Exception):
    """The peer speaks a version this build does not understand."""


def check_version(claimed: int) -> None:
    """Refuse a peer on a different contract, loudly and at the handshake.

    A mismatched minor difference is not worth guessing at: the fields whose
    meaning changed are exactly the ones a silent misread would corrupt.
    """
    if claimed != PROTOCOL_VERSION:
        raise ProtocolMismatch(
            f"peer speaks protocol v{claimed}, this build speaks "
            f"v{PROTOCOL_VERSION}. Update the shell and the backend together."
        )
