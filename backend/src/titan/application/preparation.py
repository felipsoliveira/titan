"""Running Prepare: decisions in, four verified files out.

The Inspector proposes; a human decides; this applies. The three are kept apart
on purpose — the plan is a reviewable artifact precisely because nothing here is
allowed to invent an operation that the Inspector did not propose.

What this module adds over `InspectorService.prepare`, which applies a plan and
writes two files, is everything that makes the result *accountable*:

- decisions arrive as ids and are resolved against the stored plan, so an id
  that names nothing is an error rather than a no-op;
- operations the detectors did not mark `suggested` are applied whether or not
  they were rejected, and the refusal is recorded with the reason it was
  overruled, because dropping one silently changes what the system is;
- four files are written, not two — the structure, the identity mapping, the
  decisions as executed, and the provenance that ties them to the report and
  the structure they came from;
- the result is a type that cannot represent a success with nothing in it.

`PrepareExecutionResult` is that last point. The previous code path could
return `None`, could return having written nothing, and could fall off the end
of a `try` block with the run already marked finished. Every one of those was a
green tick over an empty directory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from titan.application.inspection_artifact import InspectionArtifact, operation_id
from titan.diagnostics import Diagnostic
from titan.structure.plan import (
    PreparationPlan,
    PreparedStructure,
    apply_plan,
    write_pdb,
)
from titan.structure.snapshot import StructureSnapshot

PREPARATION_SCHEMA_VERSION = 1

#: What a human may say about one operation, and what the backend did with it.
#:
#: `required` and `overruled` are different: the first is an operation nobody
#: was asked about, the second is one somebody rejected and the backend applied
#: anyway. Collapsing them would hide the only case where the interface's
#: decision was not honoured.
Decision = Literal["accepted", "rejected", "required", "overruled", "not_selected"]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class AppliedOperation(BaseModel):
    """One operation from the plan, and what became of it."""

    model_config = ConfigDict(extra="forbid")

    operation_id: str
    op: str
    decision: Decision
    applied: bool
    origin: str
    confidence: str
    description: str
    targets: list[str] = Field(default_factory=list)
    #: Filled only for `overruled`. An operation applied against an explicit
    #: rejection has to say, in the record, why it could not be dropped.
    justification: str = ""


class AppliedOperations(BaseModel):
    """The decision record: every operation in the plan, and its fate.

    Written as an artifact rather than kept in memory because it is the only
    thing that can later explain why two residues still share an identity, or
    why a histidine has the tautomer it has.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: int = PREPARATION_SCHEMA_VERSION
    run_id: str
    source: Path
    inspection_report_sha256: str
    created_at: str = Field(default_factory=_now)
    operations: list[AppliedOperation] = Field(default_factory=list)

    @property
    def applied(self) -> list[AppliedOperation]:
        return [o for o in self.operations if o.applied]

    @property
    def overruled(self) -> list[AppliedOperation]:
        return [o for o in self.operations if o.decision == "overruled"]

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for operation in self.operations:
            counts[operation.decision] = counts.get(operation.decision, 0) + 1
        return counts

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path


class ProducedFile(BaseModel):
    """One output, by content."""

    model_config = ConfigDict(extra="forbid")

    kind: str
    path: Path
    sha256: str
    bytes: int


class PreparationProvenance(BaseModel):
    """What this preparation consumed, produced and decided.

    Everything needed to answer "where did this file come from" without the
    project manifest: the structure and its hash, the report and its hash, the
    ids that were accepted and rejected, and the digest of every file written.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: int = PREPARATION_SCHEMA_VERSION
    run_id: str
    created_at: str = Field(default_factory=_now)

    source_structure: Path
    source_structure_hash: str
    inspection_report: Path
    inspection_report_sha256: str

    accepted_operation_ids: list[str] = Field(default_factory=list)
    rejected_operation_ids: list[str] = Field(default_factory=list)
    applied_operation_ids: list[str] = Field(default_factory=list)
    overruled_operation_ids: list[str] = Field(default_factory=list)

    residues_before: int = 0
    residues_after: int = 0
    atoms_discarded: int = 0

    outputs: list[ProducedFile] = Field(default_factory=list)
    lifecycle_version: int = 0

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path


class PrepareExecutionResult(BaseModel):
    """A preparation that produced something, or nothing at all.

    Every field is required and every path is checked to exist at construction.
    There is no `None`, no `{}`, no `[]` and no way to return one of these from
    a code path that wrote nothing — which is the whole reason the type exists
    rather than a tuple of optionals.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    prepared_structure: Path
    preparation_mapping: Path
    applied_operations: Path
    preparation_provenance: Path
    #: The only optional output. See `ArtifactKind.PREPARED_SCENE`.
    prepared_scene: Path | None = None

    diagnostics: list[Diagnostic] = Field(default_factory=list)
    #: `ProducedFile` rather than `ArtifactRecord`: this layer does not know
    #: about runs or projects, and building the session's record here would
    #: put provenance in two places.
    artifacts: list[ProducedFile] = Field(min_length=1)

    prepared: PreparedStructure
    operations_record: AppliedOperations
    provenance: PreparationProvenance

    @model_validator(mode="after")
    def _every_promised_file_is_on_disk(self) -> "PrepareExecutionResult":
        for name in (
            "prepared_structure", "preparation_mapping",
            "applied_operations", "preparation_provenance",
        ):
            path = getattr(self, name)
            if not Path(path).is_file():
                raise ValueError(
                    f"{name} names {path}, which is not a file. A prepare result "
                    "may not describe output that was never written."
                )
            if Path(path).stat().st_size == 0:
                raise ValueError(
                    f"{name} at {path} is empty. An empty file passes an "
                    "existence check and fails every consumer."
                )
        if not self.artifacts:
            raise ValueError(
                "a prepare result with no artifacts is a failure, not a result"
            )
        return self


class PreparationError(RuntimeError):
    """Preparation could not be carried out, and the message says at which step."""


class DecisionError(PreparationError):
    """A decision named an operation the stored plan does not contain."""


def resolve_decisions(
    artifact: InspectionArtifact,
    *,
    accepted: list[str],
    rejected: list[str],
) -> tuple[PreparationPlan, list[AppliedOperation]]:
    """Turn ids into a plan, refusing ids that name nothing.

    The frontend sends ids and only ids — letting it send an operation would let
    it send one the backend never proposed, and TypeScript would be deciding
    chemistry. The other half of that bargain is enforced here: an id the plan
    does not contain is an error, not something to skip. A decision that
    silently does nothing reports success for a choice that was never applied.

    Operations the detectors did not mark `suggested` are applied regardless.
    They preserve identity or composition — a renumbering that stops `tleap`
    merging two residues is not a matter of taste — and one that was explicitly
    rejected is applied and recorded as `overruled`, with the reason.
    """
    known = set(artifact.operation_ids)
    unknown = sorted((set(accepted) | set(rejected)) - known)
    if unknown:
        raise DecisionError(
            f"{len(unknown)} operation id(s) are not in this plan: "
            f"{', '.join(unknown[:8])}"
            + ("…" if len(unknown) > 8 else "")
            + f". The plan offers {len(known)} operations."
        )

    accepted_set, rejected_set = set(accepted), set(rejected)
    both = sorted(accepted_set & rejected_set)
    if both:
        raise DecisionError(
            f"{len(both)} operation id(s) were both accepted and rejected: "
            f"{', '.join(both[:8])}. There is no defensible way to resolve that "
            "here, and picking one would decide chemistry by tie-break."
        )

    plan = PreparationPlan(source=artifact.plan.source)
    record: list[AppliedOperation] = []

    for index, operation in enumerate(artifact.plan.operations):
        identifier = operation_id(operation, index)
        origin = getattr(operation, "origin", "suggested")
        optional = origin == "suggested"
        targets = [str(t) for t in operation.targets]

        if not optional:
            overruled = identifier in rejected_set
            plan.operations.append(operation)
            record.append(
                AppliedOperation(
                    operation_id=identifier, op=operation.op,
                    decision="overruled" if overruled else "required",
                    applied=True, origin=origin,
                    confidence=getattr(operation, "confidence", "moderate"),
                    description=operation.describe(), targets=targets,
                    justification=(
                        "Applied against an explicit rejection. This operation was "
                        f"not a suggestion — its origin is {origin!r}, meaning it "
                        "preserves residue identity or composition. Dropping it "
                        "would change what the system is rather than how it was "
                        "prepared, so the rejection is recorded and overruled."
                        if overruled else ""
                    ),
                )
            )
            continue

        if identifier in rejected_set:
            decision, applied = "rejected", False
        elif identifier in accepted_set:
            decision, applied = "accepted", True
        else:
            decision, applied = "not_selected", False

        if applied:
            # `accept` marks the origin so `apply_plan(only_accepted=True)` sees
            # it. Copying rather than mutating keeps the stored plan untouched.
            plan.operations.append(
                operation.model_copy(update={"origin": "accepted_suggestion"})
            )

        record.append(
            AppliedOperation(
                operation_id=identifier, op=operation.op, decision=decision,
                applied=applied, origin=origin,
                confidence=getattr(operation, "confidence", "moderate"),
                description=operation.describe(), targets=targets,
            )
        )

    return plan, record


class PreparationService:
    """Applies decisions to a structure and writes the four Prepare artifacts.

    Given a directory, it writes into it and nowhere else. The caller decides
    whether that directory is a staging area or the final home; keeping that
    choice outside means the service cannot half-commit.
    """

    #: The file names Prepare writes. Named here so the contract, the writer and
    #: the desktop cannot drift about what `prepared.pdb` is called.
    STRUCTURE_NAME = "prepared.pdb"
    MAPPING_NAME = "prepared.mapping.json"
    OPERATIONS_NAME = "applied_operations.json"
    PROVENANCE_NAME = "preparation.provenance.json"
    SCENE_NAME = "prepared.scene.json"

    def execute(
        self,
        *,
        run_id: str,
        snapshot: StructureSnapshot,
        artifact: InspectionArtifact,
        accepted: list[str],
        rejected: list[str],
        directory: Path,
        structure_hash: str,
        on_progress=None,
    ) -> PrepareExecutionResult:
        """Prepare the structure. Raises `PreparationError` at the failing step.

        Never returns a partial result: the `PrepareExecutionResult` is built
        last, from files already on disk, and its validator re-checks every one.
        """
        from titan.session.contracts import sha256_of

        def step(fraction: float, label: str) -> None:
            if on_progress is not None:
                on_progress(fraction, label)

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        step(0.35, "Resolving decisions against the plan")
        plan, operation_record = resolve_decisions(
            artifact, accepted=accepted, rejected=rejected
        )

        step(0.45, "Applying the accepted operations")
        try:
            prepared = apply_plan(snapshot, plan)
        except Exception as exc:
            raise PreparationError(
                f"applying the plan failed: {type(exc).__name__}: {exc}"
            ) from exc

        structure_path = directory / self.STRUCTURE_NAME
        mapping_path = directory / self.MAPPING_NAME
        operations_path = directory / self.OPERATIONS_NAME
        provenance_path = directory / self.PROVENANCE_NAME

        step(0.55, "Writing the prepared structure")
        prepared.mapping.prepared = structure_path
        try:
            write_pdb(prepared, structure_path)
        except Exception as exc:
            raise PreparationError(
                f"writing the prepared structure failed: {type(exc).__name__}: {exc}"
            ) from exc

        step(0.62, "Writing the identity mapping")
        try:
            prepared.mapping.write(mapping_path)
        except Exception as exc:
            raise PreparationError(
                f"writing the identity mapping failed: {type(exc).__name__}: {exc}"
            ) from exc

        step(0.68, "Writing the decisions as executed")
        operations = AppliedOperations(
            run_id=run_id,
            source=artifact.source,
            inspection_report_sha256=artifact.sha256,
            operations=operation_record,
        )
        try:
            operations.write(operations_path)
        except Exception as exc:
            raise PreparationError(
                f"writing the applied operations failed: {type(exc).__name__}: {exc}"
            ) from exc

        step(0.74, "Hashing the outputs")
        try:
            produced = [
                ProducedFile(
                    kind="prepared_structure", path=structure_path,
                    sha256=sha256_of(structure_path),
                    bytes=structure_path.stat().st_size,
                ),
                ProducedFile(
                    kind="preparation_mapping", path=mapping_path,
                    sha256=sha256_of(mapping_path),
                    bytes=mapping_path.stat().st_size,
                ),
                ProducedFile(
                    kind="applied_operations", path=operations_path,
                    sha256=sha256_of(operations_path),
                    bytes=operations_path.stat().st_size,
                ),
            ]
        except OSError as exc:
            raise PreparationError(
                f"hashing the outputs failed: {type(exc).__name__}: {exc}"
            ) from exc

        step(0.80, "Writing the provenance")
        provenance = PreparationProvenance(
            run_id=run_id,
            source_structure=Path(snapshot.path),
            source_structure_hash=structure_hash,
            inspection_report=artifact.path,
            inspection_report_sha256=artifact.sha256,
            accepted_operation_ids=sorted(accepted),
            rejected_operation_ids=sorted(rejected),
            applied_operation_ids=[o.operation_id for o in operations.applied],
            overruled_operation_ids=[o.operation_id for o in operations.overruled],
            residues_before=len(list(snapshot.residues)),
            residues_after=len(list(prepared.snapshot.residues)),
            atoms_discarded=prepared.mapping.discarded_atoms,
            outputs=produced,
            lifecycle_version=PREPARATION_SCHEMA_VERSION,
        )
        try:
            provenance.write(provenance_path)
        except Exception as exc:
            raise PreparationError(
                f"writing the provenance failed: {type(exc).__name__}: {exc}"
            ) from exc

        try:
            produced.append(
                ProducedFile(
                    kind="preparation_provenance", path=provenance_path,
                    sha256=sha256_of(provenance_path),
                    bytes=provenance_path.stat().st_size,
                )
            )
        except OSError as exc:
            raise PreparationError(
                f"hashing the provenance failed: {type(exc).__name__}: {exc}"
            ) from exc

        step(0.84, "Building the prepared view")
        scene_path = self._write_scene(
            directory=directory, snapshot=snapshot, artifact=artifact,
            prepared=prepared,
        )
        if scene_path is not None:
            try:
                produced.append(
                    ProducedFile(
                        kind="prepared_scene", path=scene_path,
                        sha256=sha256_of(scene_path),
                        bytes=scene_path.stat().st_size,
                    )
                )
            except OSError:
                # Optional output. Losing the toggle is not losing the result,
                # and failing the whole preparation for it would be worse.
                scene_path = None

        step(0.86, "Verifying the prepared structure")
        diagnostics = list(prepared.diagnostics)
        diagnostics.extend(verify_preparation(snapshot, prepared, operations))
        if scene_path is None:
            diagnostics.append(
                Diagnostic(
                    code="PREPARE.NO_PREPARED_VIEW",
                    severity="info",
                    title="The prepared structure has no renderable view",
                    detail=(
                        "The four required artifacts were produced; only the "
                        "scene that drives the Original / Prepared toggle was "
                        "not. The viewport will show the inspection's scene."
                    ),
                    source="application.preparation",
                )
            )

        return PrepareExecutionResult(
            prepared_structure=structure_path,
            preparation_mapping=mapping_path,
            applied_operations=operations_path,
            preparation_provenance=provenance_path,
            prepared_scene=scene_path,
            diagnostics=diagnostics,
            artifacts=produced,
            prepared=prepared,
            operations_record=operations,
            provenance=provenance,
        )

    def _write_scene(
        self, *, directory: Path, snapshot: StructureSnapshot,
        artifact: InspectionArtifact, prepared: PreparedStructure,
    ) -> Path | None:
        """A scene carrying both structures and the mapping between them.

        Built here rather than in the interface because a structure view is a
        projection of a snapshot, and a second implementation of that in
        TypeScript would be a second answer to what an atom's element is.

        Returns None rather than raising: this is the one optional output, and
        the four that matter are already on disk by the time it runs.
        """
        from titan.presentation.scene import build_scene

        try:
            scene = build_scene(
                snapshot,
                artifact.report.diagnostics,
                artifact.plan,
                prepared=prepared,
                detail="backbone",
                source=artifact.source,
            )
            path = directory / self.SCENE_NAME
            path.write_text(scene.model_dump_json())
            return path
        except Exception:
            return None


def verify_preparation(
    snapshot: StructureSnapshot,
    prepared: PreparedStructure,
    operations: AppliedOperations,
) -> list[Diagnostic]:
    """Read the result back rather than trusting that `apply_plan` worked.

    ADR 0001's rule, applied to this step: do not trust the thing that produced
    the output to tell you it is correct.
    """
    findings: list[Diagnostic] = []

    before = len(list(snapshot.residues))
    after = len(list(prepared.snapshot.residues))
    if after != before:
        findings.append(
            Diagnostic(
                code="PREPARE.RESIDUE_COUNT_CHANGED",
                severity="warning" if after < before else "info",
                title=f"Residue count went from {before:,} to {after:,}",
                detail=(
                    "Preparation removed or added residues. That is expected when "
                    "alternate locations are resolved or waters are dropped, and "
                    "is a silent loss otherwise."
                ),
                source="application.preparation",
            )
        )

    if after == 0:
        findings.append(
            Diagnostic(
                code="PREPARE.EMPTY_RESULT",
                severity="critical",
                title="Preparation produced a structure with no residues",
                detail=(
                    f"The input had {before:,}. Nothing downstream can build a "
                    "topology from this, and an empty PDB is a file that exists."
                ),
                source="application.preparation",
            )
        )

    refused = [o for o in operations.operations if o.decision == "rejected"]
    if refused:
        findings.append(
            Diagnostic(
                code="PREPARE.OPERATIONS_REJECTED",
                severity="info",
                title=f"{len(refused)} proposed operations were not applied",
                detail=(
                    "Recorded so the mapping can explain the result:\n\n"
                    + "\n".join(f"  {o.operation_id}  {o.description}" for o in refused[:10])
                ),
                source="application.preparation",
            )
        )

    overruled = operations.overruled
    if overruled:
        findings.append(
            Diagnostic(
                code="PREPARE.REJECTION_OVERRULED",
                severity="warning",
                title=f"{len(overruled)} rejected operations were applied anyway",
                detail=(
                    "These preserve residue identity or composition, so dropping "
                    "one would change what the system is rather than how it was "
                    "prepared:\n\n"
                    + "\n".join(f"  {o.operation_id}  {o.description}" for o in overruled[:10])
                ),
                source="application.preparation",
                hint="Change the structure itself if these must not be applied.",
            )
        )

    # Every operation the record says was applied must appear against a residue
    # in the mapping. The mapping is written from `apply_plan`'s own bookkeeping,
    # so a mismatch means an operation was counted and not carried out.
    described = {
        description
        for entry in prepared.mapping.entries + prepared.mapping.removed
        for description in entry.operations
    }
    unaccounted = [
        o for o in operations.applied if o.description not in described
    ]
    if unaccounted:
        findings.append(
            Diagnostic(
                code="PREPARE.OPERATION_NOT_REFLECTED",
                severity="critical",
                title=f"{len(unaccounted)} applied operations left no trace in the mapping",
                detail=(
                    "The decision record says these were applied and the mapping "
                    "does not mention them, so one of the two is wrong:\n\n"
                    + "\n".join(f"  {o.operation_id}  {o.description}" for o in unaccounted[:10])
                ),
                source="application.preparation",
            )
        )

    return findings
