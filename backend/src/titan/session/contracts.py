"""What a step must have produced before it may call itself finished.

A run used to reach `passed` because its diagnostics contained nothing
blocking. That is a statement about findings, not about output: `do_run_prepare`
reported a green tick having written no file at all, and nothing in the system
disagreed, because nothing in the system had an opinion about what Prepare owes.

A `StageArtifactContract` is that opinion, written down. It names the kinds a
step must produce, the kinds it may produce, and — this is the part that does
the work — it *re-reads every one of them from disk* before the state is
settled. Not "the record mentions a file": the file exists, it is a regular
file, it is inside the project, it is not empty, its bytes still hash to what
the record claims, its schema parses, and a second read returns the same thing.

`allow_empty_artifacts` defaults to False and there is no step for which it is
True. It exists so that turning the check off has to be written down, in a
diff, next to the step it was turned off for.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field

from titan.session.protocol import (
    LIFECYCLE_VERSION,
    ArtifactKind,
    ArtifactRecord,
    ArtifactValidation,
    DiagnosticRecord,
    resolve_kind,
)

#: The shape each kind of file is currently written in. A reader that finds a
#: different number refuses rather than guessing which fields moved.
SCHEMA_VERSIONS: dict[ArtifactKind, int] = {
    ArtifactKind.INSPECTION_REPORT: 1,
    ArtifactKind.INSPECTION_SCENE: 1,
    ArtifactKind.PREPARED_STRUCTURE: 1,
    ArtifactKind.PREPARATION_MAPPING: 1,
    ArtifactKind.APPLIED_OPERATIONS: 1,
    ArtifactKind.PREPARATION_PROVENANCE: 1,
    ArtifactKind.PREPARED_SCENE: 1,
    ArtifactKind.PARAMETERIZATION_MANIFEST: 1,
    ArtifactKind.COMPONENT_INVENTORY: 1,
    ArtifactKind.ROUTE_DECISIONS: 1,
    ArtifactKind.COMPONENT_MAPPINGS: 1,
    ArtifactKind.PARAMETERIZATION_PROVENANCE: 1,
    ArtifactKind.VALIDATION_REPORT: 1,
}

#: The smallest a produced file can plausibly be. A zero-byte PDB and a
#: zero-byte JSON both "exist"; neither is an artifact.
MINIMUM_ARTIFACT_BYTES = 2


def sha256_of(path: Path) -> str:
    """The whole file's digest.

    Deliberately not `session.project.hash_file`, which reads a 1 MiB prefix and
    is an *invalidation* hash — cheap, and allowed to be approximate about a
    3 GB trajectory. An artifact contract is making a claim about the bytes it
    is handing to the next step, so it reads all of them.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class StageArtifactContract(BaseModel, frozen=True):
    """What one step owes the project, and how to check it was paid."""

    model_config = ConfigDict(extra="forbid")

    stage: str
    required_artifact_kinds: tuple[ArtifactKind, ...]
    optional_artifact_kinds: tuple[ArtifactKind, ...] = ()
    #: False everywhere. A step that may finish having written nothing cannot
    #: be distinguished from a step that failed to write anything.
    allow_empty_artifacts: bool = False
    #: Named checks beyond the structural ones every contract runs. The names
    #: resolve through `VALIDATORS`; an unknown name is a failure, not a skip,
    #: because a validator that silently does not exist is a check that silently
    #: does not run.
    validators: tuple[str, ...] = ()
    contract_version: int = LIFECYCLE_VERSION

    @property
    def known_kinds(self) -> frozenset[ArtifactKind]:
        return frozenset(self.required_artifact_kinds) | frozenset(
            self.optional_artifact_kinds
        )


# --------------------------------------------------------------- the registry


STAGE_ARTIFACT_CONTRACTS: dict[str, StageArtifactContract] = {
    "inspect": StageArtifactContract(
        stage="inspect",
        required_artifact_kinds=(
            ArtifactKind.INSPECTION_REPORT,
            ArtifactKind.INSPECTION_SCENE,
        ),
        validators=("inspection_report_schema", "scene_schema"),
    ),
    "prepare": StageArtifactContract(
        stage="prepare",
        required_artifact_kinds=(
            ArtifactKind.PREPARED_STRUCTURE,
            ArtifactKind.PREPARATION_MAPPING,
            ArtifactKind.APPLIED_OPERATIONS,
            ArtifactKind.PREPARATION_PROVENANCE,
        ),
        optional_artifact_kinds=(ArtifactKind.PREPARED_SCENE,),
        validators=(
            "prepared_structure_schema",
            "preparation_mapping_schema",
            "applied_operations_schema",
            "preparation_provenance_schema",
            "prepared_scene_schema",
        ),
    ),
    "parameterize": StageArtifactContract(
        stage="parameterize",
        # Six artifacts every route produces, because they describe the *stage*
        # rather than any one component: what the system is made of, what was
        # decided about each part, where every occurrence's atoms went, what was
        # consumed, and whether the result checks out.
        #
        # Route-specific files — a MOL2 and frcmod for an organic ligand, a
        # library reference for a known component, a parameter set reference for
        # an ion — are recorded *inside* the manifest and validated by the route
        # that produced them. Requiring a MOL2 from every component would mean
        # generating GAFF parameters for alanine.
        required_artifact_kinds=(
            ArtifactKind.PARAMETERIZATION_MANIFEST,
            ArtifactKind.COMPONENT_INVENTORY,
            ArtifactKind.ROUTE_DECISIONS,
            ArtifactKind.COMPONENT_MAPPINGS,
            ArtifactKind.PARAMETERIZATION_PROVENANCE,
            ArtifactKind.VALIDATION_REPORT,
        ),
        validators=(
            "parameterization_manifest_schema",
            "component_inventory_schema",
            "route_decisions_schema",
            "component_mappings_schema",
            "parameterization_provenance_schema",
            "validation_report_schema",
        ),
    ),
}


def contract_for(stage: str) -> StageArtifactContract | None:
    return STAGE_ARTIFACT_CONTRACTS.get(stage)


# ------------------------------------------------------------ schema readers
#
# One per kind. Each one *parses* the file with the model that wrote it rather
# than checking for the presence of keys — a second, looser parser here would be
# a second answer to what an operation is, and the two would drift.


def _diagnostic(code: str, title: str, detail: str, location: str) -> DiagnosticRecord:
    return DiagnosticRecord(
        code=code, severity="critical", title=title, detail=detail,
        source="session.contracts", location=location,
        hint="The producing run must be re-run; this artifact cannot be consumed.",
    )


def _validate_inspection_report(path: Path) -> list[DiagnosticRecord]:
    from titan.application.inspection_artifact import (
        InspectionArtifactError,
        load_inspection_artifact,
    )

    try:
        load_inspection_artifact(path)
    except InspectionArtifactError as exc:
        return [
            _diagnostic(
                "INSPECTION.ARTIFACT_INVALID",
                "The inspection report is not a valid inspection report",
                str(exc),
                str(path),
            )
        ]
    return []


def _validate_scene(path: Path) -> list[DiagnosticRecord]:
    from titan.presentation.scene import Scene

    try:
        scene = Scene.model_validate_json(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The scene does not parse as a scene",
                f"{type(exc).__name__}: {exc}",
                str(path),
            )
        ]
    if not scene.original.atoms:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The scene contains no atoms",
                "A scene with no atoms renders an empty viewport and would be "
                "shown as a successful inspection of nothing.",
                str(path),
            )
        ]
    return []


def _validate_prepared_structure(path: Path) -> list[DiagnosticRecord]:
    """Read the PDB back with the project's own reader.

    Not a line count: `write_pdb` can emit a syntactically plausible file whose
    atom names are shifted by one column, which changes the element `tleap`
    infers. Parsing it with `read_snapshot` is the only check that exercises the
    same path the next step will.
    """
    from titan.structure.snapshot import read_snapshot

    try:
        snapshot = read_snapshot(path)
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The prepared structure could not be read back",
                f"{type(exc).__name__}: {exc}",
                str(path),
            )
        ]
    if not list(snapshot.residues):
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The prepared structure contains no residues",
                "It parsed, and it describes nothing. Preparation that removed "
                "every residue is a failure, not an empty result.",
                str(path),
            )
        ]
    return []


def _validate_preparation_mapping(path: Path) -> list[DiagnosticRecord]:
    from titan.structure.plan import PreparationMapping

    try:
        mapping = PreparationMapping.model_validate_json(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The preparation mapping does not parse",
                f"{type(exc).__name__}: {exc}",
                str(path),
            )
        ]
    if not mapping.entries:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The preparation mapping has no entries",
                "Nothing downstream could relate a prepared residue to the one "
                "the user selected, and a disulfide would address the wrong atom.",
                str(path),
            )
        ]
    return []


def _validate_applied_operations(path: Path) -> list[DiagnosticRecord]:
    from titan.application.preparation import AppliedOperations

    try:
        AppliedOperations.model_validate_json(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The applied-operations record does not parse",
                f"{type(exc).__name__}: {exc}",
                str(path),
            )
        ]
    return []


def _validate_preparation_provenance(path: Path) -> list[DiagnosticRecord]:
    from titan.application.preparation import PreparationProvenance

    try:
        PreparationProvenance.model_validate_json(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The preparation provenance does not parse",
                f"{type(exc).__name__}: {exc}",
                str(path),
            )
        ]
    return []


def _validate_prepared_scene(path: Path) -> list[DiagnosticRecord]:
    """A prepared scene without a prepared structure view is not one.

    The whole point of this artifact is the toggle, and a scene whose `prepared`
    is null renders the original twice — two identical pictures with different
    labels, which reads as "preparation changed nothing".
    """
    from titan.presentation.scene import Scene

    try:
        scene = Scene.model_validate_json(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The prepared scene does not parse as a scene",
                f"{type(exc).__name__}: {exc}", str(path),
            )
        ]
    if scene.prepared is None or not scene.prepared.atoms:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The prepared scene carries no prepared structure",
                "The viewport would show the original under both labels, which "
                "reads as 'preparation changed nothing'.",
                str(path),
            )
        ]
    return []


def _validate_parameterization_manifest(path: Path) -> list[DiagnosticRecord]:
    """The manifest must account for every component, with its route.

    The failure this catches: a manifest listing three components for a system
    with four, which reads as a complete result and builds a system missing a
    molecule.
    """
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The parameterisation manifest does not parse",
                f"{type(exc).__name__}: {exc}", str(path),
            )
        ]

    for key in ("schema_version", "counts", "components", "unsupported", "routes"):
        if key not in data:
            return [
                _diagnostic(
                    "ARTIFACT.SCHEMA_INVALID",
                    f"The parameterisation manifest has no {key!r}",
                    f"Its keys are: {', '.join(sorted(data)) or 'none'}.", str(path),
                )
            ]

    counts = data["counts"]
    accounted = len(data["components"]) + len(data["unsupported"])
    if accounted != counts.get("entities", -1):
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The manifest does not account for every component",
                f"{counts.get('entities')} entities were found and {accounted} are "
                "listed as parameterised or unsupported. A component in the system "
                "and not in the manifest is a molecule the next step will not know "
                "about.",
                str(path),
            )
        ]

    untyped = [
        c["component_id"]
        for c in data["components"]
        if c.get("route") == "organic_ligand"
        and any(not a.get("atom_type") for a in c.get("atoms", []))
    ]
    if untyped:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                f"{len(untyped)} parameterised components have untyped atoms",
                f"An atom with no type has no parameters: {', '.join(untyped[:5])}.",
                str(path),
            )
        ]
    return []


def _validate_component_inventory(path: Path) -> list[DiagnosticRecord]:
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID", "The component inventory does not parse",
                f"{type(exc).__name__}: {exc}", str(path),
            )
        ]
    components = data.get("components")
    if not isinstance(components, list):
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID", "The component inventory lists no components",
                "An inventory of nothing is not an inventory of a system.", str(path),
            )
        ]
    for component in components:
        for key in ("component_id", "category", "identity_key", "occurrences"):
            if key not in component:
                return [
                    _diagnostic(
                        "ARTIFACT.SCHEMA_INVALID",
                        f"A component in the inventory has no {key!r}",
                        f"Component {component.get('component_id', '?')}.", str(path),
                    )
                ]
    return []


def _validate_route_decisions(path: Path) -> list[DiagnosticRecord]:
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID", "The route decisions do not parse",
                f"{type(exc).__name__}: {exc}", str(path),
            )
        ]
    decisions = data.get("decisions")
    if not isinstance(decisions, list) or not decisions:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID", "No route decisions were recorded",
                "Every component gets a route, including the ones that are blocked.",
                str(path),
            )
        ]
    for decision in decisions:
        if "route" not in decision or "component_id" not in decision:
            return [
                _diagnostic(
                    "ARTIFACT.SCHEMA_INVALID",
                    "A route decision names no component or no route",
                    str(decision)[:200], str(path),
                )
            ]
    return []


def _validate_component_mappings(path: Path) -> list[DiagnosticRecord]:
    """Every occurrence must carry an atom mapping.

    This is what lets a charge derived once land on the right atom of the fourth
    copy. An occurrence with an empty mapping is one whose parameters cannot be
    applied.
    """
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID", "The component mappings do not parse",
                f"{type(exc).__name__}: {exc}", str(path),
            )
        ]
    for component in data.get("components", []):
        occurrences = component.get("occurrences", [])
        if not occurrences:
            return [
                _diagnostic(
                    "ARTIFACT.SCHEMA_INVALID",
                    f"{component.get('component_id')} has no occurrences",
                    "A component that is in the inventory occurs somewhere.",
                    str(path),
                )
            ]
        for occurrence in occurrences:
            if not occurrence.get("atom_mapping"):
                return [
                    _diagnostic(
                        "ARTIFACT.SCHEMA_INVALID",
                        f"Occurrence {occurrence.get('occurrence_id')} has no atom "
                        "mapping",
                        "Without it, parameters derived once cannot be applied to "
                        "this copy without guessing which atom is which.",
                        str(path),
                    )
                ]
    return []


def _validate_parameterization_provenance(path: Path) -> list[DiagnosticRecord]:
    from titan.parameterize.execution import ParameterizationProvenance

    try:
        ParameterizationProvenance.model_validate_json(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID",
                "The parameterisation provenance does not parse",
                f"{type(exc).__name__}: {exc}", str(path),
            )
        ]
    return []


def _validate_validation_report(path: Path) -> list[DiagnosticRecord]:
    from titan.parameterize.execution import ValidationReport

    try:
        ValidationReport.model_validate_json(path.read_text())
    except Exception as exc:
        return [
            _diagnostic(
                "ARTIFACT.SCHEMA_INVALID", "The validation report does not parse",
                f"{type(exc).__name__}: {exc}", str(path),
            )
        ]
    return []


VALIDATORS: dict[str, Callable[[Path], list[DiagnosticRecord]]] = {
    "inspection_report_schema": _validate_inspection_report,
    "scene_schema": _validate_scene,
    "prepared_scene_schema": _validate_prepared_scene,
    "parameterization_manifest_schema": _validate_parameterization_manifest,
    "component_inventory_schema": _validate_component_inventory,
    "route_decisions_schema": _validate_route_decisions,
    "component_mappings_schema": _validate_component_mappings,
    "parameterization_provenance_schema": _validate_parameterization_provenance,
    "validation_report_schema": _validate_validation_report,
    "prepared_structure_schema": _validate_prepared_structure,
    "preparation_mapping_schema": _validate_preparation_mapping,
    "applied_operations_schema": _validate_applied_operations,
    "preparation_provenance_schema": _validate_preparation_provenance,
}

#: Which validator each kind is checked by, so a required kind cannot be listed
#: in a contract without its schema ever being read.
KIND_VALIDATORS: dict[ArtifactKind, str] = {
    ArtifactKind.INSPECTION_REPORT: "inspection_report_schema",
    ArtifactKind.INSPECTION_SCENE: "scene_schema",
    ArtifactKind.PREPARED_STRUCTURE: "prepared_structure_schema",
    ArtifactKind.PREPARATION_MAPPING: "preparation_mapping_schema",
    ArtifactKind.APPLIED_OPERATIONS: "applied_operations_schema",
    ArtifactKind.PREPARATION_PROVENANCE: "preparation_provenance_schema",
    ArtifactKind.PREPARED_SCENE: "prepared_scene_schema",
    ArtifactKind.PARAMETERIZATION_MANIFEST: "parameterization_manifest_schema",
    ArtifactKind.COMPONENT_INVENTORY: "component_inventory_schema",
    ArtifactKind.ROUTE_DECISIONS: "route_decisions_schema",
    ArtifactKind.COMPONENT_MAPPINGS: "component_mappings_schema",
    ArtifactKind.PARAMETERIZATION_PROVENANCE: "parameterization_provenance_schema",
    ArtifactKind.VALIDATION_REPORT: "validation_report_schema",
}


# ----------------------------------------------------------------- checking


def validate_artifact(
    artifact: ArtifactRecord,
    *,
    project_root: Path,
    run_id: str,
    stage: str,
    run_input_hashes: dict[str, str],
    contract: StageArtifactContract,
) -> tuple[ArtifactKind | None, list[DiagnosticRecord]]:
    """Every structural check one artifact must pass, in cost order.

    Cheap identity checks first, then the filesystem, then the bytes, then the
    schema. Each failure is reported and the rest are skipped for that artifact,
    because "the schema is invalid" is noise once the file is known to be absent.
    """
    found: list[DiagnosticRecord] = []
    where = artifact.path

    # --- kind -------------------------------------------------------------
    kind = resolve_kind(artifact.kind)
    if kind is None:
        found.append(
            _diagnostic(
                "ARTIFACT.KIND_UNKNOWN",
                f"{artifact.kind!r} is not an artifact kind",
                "Nothing can consume it, because nothing declares what it is. "
                f"The known kinds are: {', '.join(k.value for k in ArtifactKind)}.",
                where,
            )
        )
        return None, found
    if kind not in contract.known_kinds:
        found.append(
            _diagnostic(
                "ARTIFACT.KIND_UNEXPECTED",
                f"{stage} produced a {kind.value}, which its contract does not name",
                "An artifact no contract names is one no consumer can be told "
                "about, and one nothing will ever verify.",
                where,
            )
        )

    # --- stage and producer ----------------------------------------------
    if artifact.stage and artifact.stage != stage:
        found.append(
            _diagnostic(
                "ARTIFACT.STAGE_MISMATCH",
                f"a {kind.value} recorded against {stage} says it came from "
                f"{artifact.stage}",
                "The provenance and the run disagree about who wrote this.",
                where,
            )
        )
    if artifact.producer_run_id and artifact.producer_run_id != run_id:
        found.append(
            _diagnostic(
                "ARTIFACT.PRODUCER_MISMATCH",
                f"a {kind.value} in run {run_id} claims run "
                f"{artifact.producer_run_id} produced it",
                "A run may only claim the files it wrote itself; anything else "
                "would let one run take credit for another's output.",
                where,
            )
        )

    # --- location ---------------------------------------------------------
    path = Path(artifact.path)
    try:
        resolved = path.resolve()
        root = project_root.resolve()
        inside = resolved == root or root in resolved.parents
    except OSError as exc:
        found.append(
            _diagnostic(
                "ARTIFACT.PATH_UNRESOLVABLE",
                f"the path of the {kind.value} cannot be resolved",
                f"{type(exc).__name__}: {exc}", where,
            )
        )
        return kind, found
    if not inside:
        found.append(
            _diagnostic(
                "ARTIFACT.OUTSIDE_PROJECT",
                f"the {kind.value} is outside the project",
                f"{resolved} is not under {root}. A project that references a "
                "file it does not own cannot be moved, archived or reopened "
                "elsewhere without silently losing it.",
                where,
            )
        )
        return kind, found

    # --- existence, kind of file, size -----------------------------------
    if not path.exists():
        found.append(
            _diagnostic(
                "ARTIFACT.MISSING",
                f"the {kind.value} is not on disk",
                f"{path} was recorded as produced and is not there.",
                where,
            )
        )
        return kind, found
    if not path.is_file():
        found.append(
            _diagnostic(
                "ARTIFACT.NOT_A_FILE",
                f"the {kind.value} is not a regular file",
                f"{path} exists and is a directory, a socket or a device.",
                where,
            )
        )
        return kind, found

    size = path.stat().st_size
    if size < MINIMUM_ARTIFACT_BYTES:
        found.append(
            _diagnostic(
                "ARTIFACT.EMPTY",
                f"the {kind.value} is {size} bytes",
                "A file that exists and holds nothing is the signature of a "
                "write that was interrupted, and it reads as a valid artifact "
                "to anything that only checks for existence.",
                where,
            )
        )
        return kind, found
    if artifact.bytes and artifact.bytes != size:
        found.append(
            _diagnostic(
                "ARTIFACT.SIZE_MISMATCH",
                f"the {kind.value} is {size:,} bytes and the record says "
                f"{artifact.bytes:,}",
                "The file changed after it was recorded.",
                where,
            )
        )

    # --- content ----------------------------------------------------------
    try:
        digest = sha256_of(path)
    except OSError as exc:
        found.append(
            _diagnostic(
                "ARTIFACT.UNREADABLE",
                f"the {kind.value} could not be read",
                f"{type(exc).__name__}: {exc}", where,
            )
        )
        return kind, found

    if not artifact.sha256:
        found.append(
            _diagnostic(
                "ARTIFACT.NOT_HASHED",
                f"the {kind.value} was recorded without a hash",
                "An artifact with no hash cannot be verified later, so nothing "
                "downstream can tell whether it is the file this run wrote.",
                where,
            )
        )
    elif artifact.sha256 != digest:
        found.append(
            _diagnostic(
                "ARTIFACT.HASH_MISMATCH",
                f"the {kind.value} does not match its recorded hash",
                f"recorded {artifact.sha256[:16]}…, on disk {digest[:16]}…. "
                "The bytes changed after the run recorded them.",
                where,
            )
        )

    # --- schema version ---------------------------------------------------
    expected_schema = SCHEMA_VERSIONS.get(kind, 0)
    if artifact.schema_version != expected_schema:
        found.append(
            _diagnostic(
                "ARTIFACT.SCHEMA_VERSION_MISMATCH",
                f"the {kind.value} is schema v{artifact.schema_version}, this "
                f"build writes v{expected_schema}",
                "A reader that guessed which fields moved would be a second "
                "answer to what the file means.",
                where,
            )
        )

    # --- input hashes -----------------------------------------------------
    if artifact.input_hashes and run_input_hashes:
        disagreed = [
            name
            for name, digest_ in artifact.input_hashes.items()
            if run_input_hashes.get(name, digest_) != digest_
        ]
        if disagreed:
            found.append(
                _diagnostic(
                    "ARTIFACT.INPUT_HASH_MISMATCH",
                    f"the {kind.value} records different inputs than its run",
                    f"They disagree about: {', '.join(sorted(disagreed))}.",
                    where,
                )
            )

    # --- schema, by re-reading -------------------------------------------
    validator_name = KIND_VALIDATORS.get(kind)
    if validator_name and validator_name in contract.validators:
        validator = VALIDATORS.get(validator_name)
        if validator is None:
            found.append(
                _diagnostic(
                    "ARTIFACT.VALIDATOR_MISSING",
                    f"the contract names a validator {validator_name!r} that "
                    "does not exist",
                    "A check that silently does not run is worse than no check, "
                    "because the contract claims it ran.",
                    where,
                )
            )
        else:
            found.extend(validator(path))

    # --- re-readable ------------------------------------------------------
    # The same bytes, twice. A file being written by another process, or served
    # from a filesystem that has not settled, passes every check above and
    # differs between two reads.
    try:
        if sha256_of(path) != digest:
            found.append(
                _diagnostic(
                    "ARTIFACT.NOT_STABLE",
                    f"the {kind.value} changed between two consecutive reads",
                    "Something is still writing to it. Whatever the next step "
                    "read would be neither of the two versions in full.",
                    where,
                )
            )
    except OSError as exc:
        found.append(
            _diagnostic(
                "ARTIFACT.UNREADABLE",
                f"the {kind.value} could not be read a second time",
                f"{type(exc).__name__}: {exc}", where,
            )
        )

    return kind, found


def validate_stage_artifacts(
    *,
    stage: str,
    run_id: str,
    artifacts: list[ArtifactRecord],
    input_hashes: dict[str, str],
    project_root: Path,
) -> ArtifactValidation:
    """The contract's whole verdict on one run.

    A stage with no registered contract returns `applicable=False` — which is
    not the same as satisfied, and `settle` treats it as neither a pass nor a
    failure. Steps this slice does not drive live there; they are not being
    silently blessed.
    """
    contract = contract_for(stage)
    if contract is None:
        return ArtifactValidation.not_applicable(stage)

    diagnostics: list[DiagnosticRecord] = []
    present: list[ArtifactKind] = []
    seen_paths: dict[str, int] = {}

    if not artifacts and not contract.allow_empty_artifacts:
        diagnostics.append(
            _diagnostic(
                "ARTIFACT.CONTRACT_UNSATISFIED",
                f"{stage} finished having produced no artifacts",
                "Its contract requires "
                f"{', '.join(k.value for k in contract.required_artifact_kinds)}. "
                "A step that concludes successfully and writes nothing did not "
                "conclude successfully.",
                stage,
            )
        )

    for artifact in artifacts:
        kind, found = validate_artifact(
            artifact,
            project_root=project_root,
            run_id=run_id,
            stage=stage,
            run_input_hashes=input_hashes,
            contract=contract,
        )
        diagnostics.extend(found)
        # A kind counts as present only if *nothing* was wrong with it. An
        # artifact that exists but does not hash is not a satisfied requirement.
        if kind is not None and not found:
            present.append(kind)
        seen_paths[artifact.path] = seen_paths.get(artifact.path, 0) + 1

    duplicates = sorted(path for path, count in seen_paths.items() if count > 1)
    for path in duplicates:
        diagnostics.append(
            _diagnostic(
                "ARTIFACT.DUPLICATE",
                "the same file is recorded twice in one run",
                f"{path} appears {seen_paths[path]} times. A consumer asking "
                "for it by kind would have to pick, and any rule for picking "
                "would be arbitrary.",
                path,
            )
        )

    counted: dict[ArtifactKind, int] = {}
    for artifact in artifacts:
        kind = resolve_kind(artifact.kind)
        if kind is not None:
            counted[kind] = counted.get(kind, 0) + 1
    for kind, count in sorted(counted.items(), key=lambda item: item[0].value):
        if count > 1 and kind in contract.known_kinds:
            diagnostics.append(
                _diagnostic(
                    "ARTIFACT.AMBIGUOUS_KIND",
                    f"{stage} produced {count} artifacts of kind {kind.value}",
                    "A consumer asking for one by kind cannot be answered, and "
                    "answering with the first would be a guess.",
                    kind.value,
                )
            )

    missing = [k for k in contract.required_artifact_kinds if k not in present]
    for kind in missing:
        diagnostics.append(
            _diagnostic(
                "ARTIFACT.REQUIRED_MISSING",
                f"{stage} did not produce a verified {kind.value}",
                "It is either absent, or present and failed one of the checks "
                "above. Either way the next step has nothing it can consume.",
                kind.value,
            )
        )

    return ArtifactValidation(
        stage=stage,
        applicable=True,
        satisfied=not diagnostics,
        contract_version=contract.contract_version,
        required_kinds=[k.value for k in contract.required_artifact_kinds],
        present_kinds=[k.value for k in present],
        missing_kinds=[k.value for k in missing],
        diagnostics=diagnostics,
    )


def artifact_record(
    *,
    kind: ArtifactKind,
    path: Path,
    stage: str,
    run_id: str,
    description: str,
    input_hashes: dict[str, str] | None = None,
) -> ArtifactRecord:
    """Build a fully-provenanced record for a file that has just been written.

    The only supported way to make one. Constructing an `ArtifactRecord` by hand
    is how records without hashes, without a producer and without a schema
    version got into manifests in the first place.
    """
    from titan.session.protocol import now

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"refusing to record {kind.value} at {path}: nothing is there. An "
            "artifact record is a claim about a file that exists."
        )
    return ArtifactRecord(
        kind=kind.value,
        stage=stage,
        producer_run_id=run_id,
        path=str(path),
        sha256=sha256_of(path),
        bytes=path.stat().st_size,
        schema_version=SCHEMA_VERSIONS.get(kind, 0),
        input_hashes=dict(input_hashes or {}),
        created_at=now(),
        description=description,
    )


def json_top_level_keys(path: Path) -> list[str]:
    """Used by the migration report, which says what it found rather than fixing it."""
    try:
        return sorted(json.loads(path.read_text()))
    except Exception:
        return []
