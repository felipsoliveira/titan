"""Reading `inspection.json` back as the thing that wrote it.

`do_run_prepare` used to consume the inspection report like this:

    report = json.loads(Path(inspection).read_text())
    stored = PreparationPlan.model_validate(report.get("plan", {}))

Two defaults hide in those two lines. `json.loads` accepts any JSON object, so a
scene, a protocol manifest or a half-written file all arrive as a `dict` with no
complaint. And `report.get("plan", {})` turns "this file has no plan" into "the
plan is empty" — which, for a structure whose plan is what makes it buildable,
means preparing it by doing nothing and calling that a result.

This module is the one way in. It parses with `InspectionReport` itself — the
model that produced the file — and then checks the things the model cannot: that
the report is about the structure the caller means, that its plan is about the
same structure, that every operation is addressable by a stable id, and that the
bytes hash to what the artifact record claims.

There is no fallback. A report that fails any of these raises, and the caller
turns that into `INSPECTION.ARTIFACT_INVALID` and a `failed` run. Reading a
different file instead is exactly the behaviour this replaces.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from titan.application.inspector import InspectionReport
from titan.structure.operations import AnyOperation
from titan.structure.plan import PreparationPlan

#: The shape this build writes and reads. Kept beside the contract's
#: `SCHEMA_VERSIONS` entry, which is what a consumer checks before opening it.
INSPECTION_SCHEMA_VERSION = 1


class InspectionArtifactError(ValueError):
    """The file is not a usable inspection report, and the reason is in the message.

    A distinct type so a caller can tell "this artifact is wrong" from "this
    path does not exist" from "the disk is full", and report the right code.
    """


class InspectionArtifact(BaseModel):
    """A validated inspection report, with the file it came from.

    The report is the domain object; everything else here is the evidence that
    it is the *right* report, which the domain object cannot know about itself.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    path: Path
    sha256: str
    schema_version: int = INSPECTION_SCHEMA_VERSION
    report: InspectionReport
    #: Every operation id in the plan, in plan order. The frontend sends ids and
    #: nothing else, so this is the whole vocabulary a decision may use.
    operation_ids: list[str] = Field(default_factory=list)

    @property
    def source(self) -> Path:
        return self.report.source

    @property
    def plan(self) -> PreparationPlan:
        return self.report.plan

    def operation(self, identifier: str) -> AnyOperation | None:
        for candidate, stored_id in zip(self.plan.operations, self.operation_ids):
            if stored_id == identifier:
                return candidate
        return None

    def optional_ids(self) -> list[str]:
        """Ids a human may accept or reject.

        Anything else in the plan preserves identity or composition, and
        dropping one silently changes what the system *is*.
        """
        return [
            identifier
            for identifier, operation in zip(self.operation_ids, self.plan.operations)
            if getattr(operation, "origin", "suggested") == "suggested"
        ]

    def required_ids(self) -> list[str]:
        optional = set(self.optional_ids())
        return [i for i in self.operation_ids if i not in optional]


def operation_id(operation: AnyOperation, index: int) -> str:
    """The stable name for one operation in a plan.

    Positional, and it has to be: the operations do not carry ids of their own,
    and inventing a content hash here would make an id that changed whenever an
    unrelated field of the operation did. `index` is the plan's own order, which
    `apply_plan` also depends on, so the two cannot disagree.
    """
    explicit = getattr(operation, "id", "")
    return explicit or f"op-{index:04d}"


def load_inspection_artifact(
    path: Path | str,
    *,
    expected_sha256: str = "",
    expected_source: Path | str | None = None,
    expected_structure_hash: str = "",
) -> InspectionArtifact:
    """Read and validate an inspection report. Raises rather than degrading.

    `expected_*` are the caller's claims about which report this should be.
    Omitting one skips that check; none of them defaults to a value that would
    make the check pass silently.
    """
    from titan.session.contracts import sha256_of
    from titan.session.project import hash_file

    path = Path(path)

    if not path.exists():
        raise InspectionArtifactError(f"{path} does not exist")
    if not path.is_file():
        raise InspectionArtifactError(f"{path} is not a regular file")
    if path.stat().st_size == 0:
        raise InspectionArtifactError(f"{path} is empty")

    digest = sha256_of(path)
    if expected_sha256 and digest != expected_sha256:
        raise InspectionArtifactError(
            f"{path.name} hashes to {digest[:16]}… and the artifact record says "
            f"{expected_sha256[:16]}…. The file changed after it was recorded, "
            "so it is not the report that run produced."
        )

    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise InspectionArtifactError(
            f"{path.name} is not readable JSON: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(raw, dict):
        raise InspectionArtifactError(
            f"{path.name} holds a {type(raw).__name__}, not an inspection report"
        )

    # The keys are checked before the model runs, so the message names what is
    # missing rather than reporting a pydantic error about a field the reader
    # has never heard of. `plan` is listed first because its absence is the
    # failure that `report.get("plan", {})` used to swallow.
    for required in ("plan", "source", "diagnostics", "composition", "summary"):
        if required not in raw:
            raise InspectionArtifactError(
                f"{path.name} has no {required!r} key, so it is not an inspection "
                f"report. Its top-level keys are: {', '.join(sorted(raw)) or 'none'}."
            )
    if not isinstance(raw["plan"], dict):
        raise InspectionArtifactError(
            f"{path.name} has a {type(raw['plan']).__name__} where its plan "
            "should be"
        )
    if "source" not in raw["plan"]:
        raise InspectionArtifactError(
            f"{path.name} has a plan with no source, so nothing can tell which "
            "structure its operations address"
        )

    try:
        report = InspectionReport.model_validate(raw)
    except Exception as exc:
        raise InspectionArtifactError(
            f"{path.name} does not parse as an inspection report: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    # The report and its plan must be about one structure. They are written
    # together and could only disagree if the file were assembled by hand — but
    # a plan applied to the wrong structure renumbers residues that are not
    # there, and it does it without erroring.
    if Path(report.plan.source) != Path(report.source):
        raise InspectionArtifactError(
            f"{path.name} reports on {report.source} and carries a plan for "
            f"{report.plan.source}. The operations address a different structure."
        )

    if expected_source is not None and Path(report.source) != Path(expected_source):
        raise InspectionArtifactError(
            f"{path.name} is an inspection of {report.source}, and the project's "
            f"structure is {expected_source}."
        )

    if expected_structure_hash:
        current = hash_file(report.source)
        if not current:
            raise InspectionArtifactError(
                f"{report.source} — the structure this report describes — is no "
                "longer on disk, so nothing can confirm the plan still applies."
            )
        if current != expected_structure_hash:
            raise InspectionArtifactError(
                f"{path.name} describes {report.source} as it was when it hashed "
                f"{current[:12]}…; the project's structure now hashes "
                f"{expected_structure_hash[:12]}…. Re-run Inspect."
            )

    identifiers = [
        operation_id(operation, index)
        for index, operation in enumerate(report.plan.operations)
    ]
    duplicates = sorted({i for i in identifiers if identifiers.count(i) > 1})
    if duplicates:
        raise InspectionArtifactError(
            f"{path.name} has operations sharing an id: {', '.join(duplicates)}. "
            "A decision sent by id would apply to more than one operation, and "
            "which ones would depend on plan order."
        )

    return InspectionArtifact(
        path=path,
        sha256=digest,
        schema_version=INSPECTION_SCHEMA_VERSION,
        report=report,
        operation_ids=identifiers,
    )
