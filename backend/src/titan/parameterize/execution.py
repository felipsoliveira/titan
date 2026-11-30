"""Running Parameterize: an inventory in, verified parameters out.

The typed result is the contract. `ParameterizationExecutionResult` cannot be
constructed to describe a success that produced nothing: every parameterised
component must carry the outputs its route declared, every file named must be on
disk and non-empty, and a component that was neither parameterised, covered by a
library nor recorded as unsupported is a validation error rather than an omission.

**A tool exiting 0 is not a result.** antechamber returns 0 having written a
MOL2 for a molecule whose carbons it typed `c1` because it guessed the bond
orders from geometry. Every route that runs something re-reads what it produced
and checks it against what went in — atom count, element composition, total
charge — before the component counts as done.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from titan.diagnostics import Diagnostic
from titan.parameterize.categories import ComponentCategory
from titan.parameterize.forcefield import ProjectForceFieldContext
from titan.parameterize.identity import ChemicalIdentity
from titan.parameterize.inventory import ParameterizationInventory
from titan.parameterize.router import (
    ROUTES_THAT_EXECUTE,
    Route,
    RouteDecision,
    RoutingPlan,
)

PARAMETERIZATION_SCHEMA_VERSION = 1


class ParameterizationSpec(BaseModel, frozen=True):
    """Everything one component's parameterisation depends on.

    Every field here participates in the run's `configuration_hash`, which is
    what invalidation compares. A field that mattered scientifically and was
    left out would mean a run that silently stayed valid after the thing changed.
    """

    model_config = ConfigDict(extra="forbid")

    component_id: str
    route: Route
    force_field: str = ""
    atom_type_scheme: str = ""
    charge_method: str = ""
    net_charge: int = 0
    multiplicity: int = 1
    protonation_state: str = ""
    chemistry_source: str = ""
    chemistry_sha256: str = ""
    identity_key: str = ""
    input_hashes: dict[str, str] = Field(default_factory=dict)
    tool_options: dict[str, str] = Field(default_factory=dict)

    #: Fields that identify *which* component asked rather than *what* was
    #: computed. Excluded from `digest`, because two occurrences of one molecule
    #: in one system are one computation and the whole point of the cache is
    #: that they share it.
    IDENTIFYING_ONLY: tuple[str, ...] = ("component_id",)

    def digest(self) -> str:
        """Everything that would change the answer, and nothing that would not."""
        return hashlib.sha256(
            self.model_dump_json(
                exclude=set(self.IDENTIFYING_ONLY), exclude_none=True
            ).encode()
        ).hexdigest()


class AtomParameters(BaseModel, frozen=True):
    """One atom's typed and charged result."""

    model_config = ConfigDict(extra="forbid")

    index: int
    name: str
    element: str
    atom_type: str = ""
    partial_charge: float = 0.0
    formal_charge: int = 0
    #: Which route produced this. Shown per atom so a mixed system says where
    #: every number came from.
    parameter_source: str = ""


class ComponentParameters(BaseModel):
    """What one component ended up with."""

    model_config = ConfigDict(extra="forbid")

    component_id: str
    route: Route
    spec: ParameterizationSpec
    identity: ChemicalIdentity
    category: ComponentCategory

    atoms: list[AtomParameters] = Field(default_factory=list)
    #: Files this component owns, by the output name its route declared.
    files: dict[str, str] = Field(default_factory=dict)
    #: Parameters the route refers to rather than produces — a library unit, an
    #: ion set, a force field template.
    references: list[str] = Field(default_factory=list)
    cache_hit: bool = False
    occurrence_ids: list[str] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def total_partial_charge(self) -> float:
        return sum(a.partial_charge for a in self.atoms)


class ValidationReport(BaseModel):
    """Whether the parameters describe the molecule that went in."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = PARAMETERIZATION_SCHEMA_VERSION
    components_checked: int = 0
    components_passed: int = 0
    checks: list[dict] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def satisfied(self) -> bool:
        return (
            self.components_checked == self.components_passed
            and not any(d.blocking for d in self.diagnostics)
        )

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path


class ParameterizationExecutionResult(BaseModel):
    """The whole run, typed so an empty success cannot be expressed."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    inventory: ParameterizationInventory
    routing: RoutingPlan
    context: ProjectForceFieldContext

    parameterized_components: list[ComponentParameters] = Field(default_factory=list)
    library_components: list[ComponentParameters] = Field(default_factory=list)
    unsupported_components: list[str] = Field(default_factory=list)

    missing_parameters: list[str] = Field(default_factory=list)
    validation: ValidationReport
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    #: Output name -> path, for the files the whole run owns.
    artifacts: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _every_component_is_accounted_for(self) -> "ParameterizationExecutionResult":
        """No component may be silently dropped.

        The failure this prevents: a component that was routed, never executed,
        and never recorded as unsupported simply vanishes from the result, and
        the run reports success for a system missing a molecule.
        """
        handled = (
            {c.component_id for c in self.parameterized_components}
            | {c.component_id for c in self.library_components}
            | set(self.unsupported_components)
        )
        expected = {e.component_id for e in self.inventory.entries}
        missing = sorted(expected - handled)
        if missing:
            raise ValueError(
                f"{len(missing)} component(s) were neither parameterised, covered "
                f"by a library, nor recorded as unsupported: {', '.join(missing)}. "
                "A component that is in the system and not in the result is a "
                "molecule the next step will not know about."
            )
        for component in self.parameterized_components:
            for name, path in component.files.items():
                if not Path(path).is_file() or Path(path).stat().st_size == 0:
                    raise ValueError(
                        f"{component.component_id} claims a {name} at {path}, which "
                        "is missing or empty."
                    )
        return self

    @property
    def all_components(self) -> list[ComponentParameters]:
        return self.parameterized_components + self.library_components

    def counts(self) -> dict[str, int]:
        return {
            "entities": len(self.inventory.entries),
            "occurrences": self.inventory.total_occurrences,
            "parameterized": len(self.parameterized_components),
            "library": len(self.library_components),
            "unsupported": len(self.unsupported_components),
        }


class ParameterizationProvenance(BaseModel):
    """What this run consumed, decided and produced."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = PARAMETERIZATION_SCHEMA_VERSION
    run_id: str
    created_at: str = ""
    structure_path: str = ""
    structure_sha256: str = ""
    installation_id: str = ""
    force_field_context: dict[str, str] = Field(default_factory=dict)
    component_specs: list[ParameterizationSpec] = Field(default_factory=list)
    tools: list[dict] = Field(default_factory=list)
    outputs: list[dict] = Field(default_factory=list)
    cache_hits: list[str] = Field(default_factory=list)

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path


class ParameterizationError(RuntimeError):
    """Parameterisation could not be carried out; the message names the step."""


# --------------------------------------------------------------------- cache


class ParameterCache:
    """Results keyed on chemical identity, not on a name or a path.

    Two occurrences of one molecule in one project, and the same molecule in a
    different project next week, are the same computation. What makes that safe
    is the key: `ChemicalIdentity.key` closes over the graph, the charges, the
    protonation, the force field, the typing scheme and the charge method, so a
    hit is a hit on all of them.

    A cached entry keeps the raw tool output as well as the files, because a
    user asking "why is this charge what it is" needs the `sqm` output, and
    regenerating it would run the calculation again.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def slot(self, spec: ParameterizationSpec) -> Path:
        # The spec digest rather than the identity key alone: two components
        # with identical chemistry and different requested options are different
        # computations, and the options are in the spec.
        return self.root / spec.identity_key[:2] / spec.digest()[:24]

    def lookup(self, spec: ParameterizationSpec) -> dict[str, str] | None:
        slot = self.slot(spec)
        manifest = slot / "cache.json"
        if not manifest.is_file():
            return None
        try:
            stored = json.loads(manifest.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        files = stored.get("files", {})
        # A cache entry whose files have gone is a miss, not a hit with missing
        # files. Checking here is what stops a stale slot reporting success.
        if not files or not all(Path(p).is_file() for p in files.values()):
            return None
        return stored

    def store(
        self, spec: ParameterizationSpec, files: dict[str, Path], payload: dict
    ) -> dict[str, str]:
        import shutil

        slot = self.slot(spec)
        slot.mkdir(parents=True, exist_ok=True)
        stored: dict[str, str] = {}
        for name, path in files.items():
            destination = slot / Path(path).name
            if Path(path).resolve() != destination.resolve():
                shutil.copy2(path, destination)
            stored[name] = str(destination)
        (slot / "cache.json").write_text(
            json.dumps({**payload, "files": stored, "spec": spec.model_dump(mode="json")},
                       indent=2)
        )
        return stored


# ------------------------------------------------------------------ helpers


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_spec(
    entry, decision: RouteDecision, context: ProjectForceFieldContext,
    *, input_hashes: dict[str, str] | None = None,
) -> ParameterizationSpec:
    """One component's spec, with every scientific input in it."""
    graph = entry.graph
    return ParameterizationSpec(
        component_id=entry.component_id,
        route=decision.route,
        force_field=decision.force_field,
        atom_type_scheme=(
            context.atom_type_scheme.value if context.atom_type_scheme else ""
        ),
        charge_method=context.charge_method.value if context.charge_method else "",
        net_charge=graph.formal_charge,
        multiplicity=entry.identity.multiplicity,
        protonation_state=(
            f"{graph.hydrogen_count} explicit hydrogens, "
            f"formal charge {graph.formal_charge:+d}"
        ),
        chemistry_source=entry.chemistry.source.value,
        chemistry_sha256=entry.chemistry.source_sha256,
        identity_key=entry.identity.key,
        input_hashes=dict(input_hashes or {}),
    )


def validate_component(
    entry, parameters: ComponentParameters
) -> tuple[bool, list[Diagnostic]]:
    """Read the parameters back and compare them with what went in.

    Not a check that the tool exited 0. The three comparisons below are what
    catch the failure this project was calibrated against: a MOL2 that parses,
    loads in tleap without an error, and describes a molecule with the wrong
    number of atoms, the wrong elements or the wrong total charge.
    """
    diagnostics: list[Diagnostic] = []
    graph = entry.graph

    if parameters.route not in ROUTES_THAT_EXECUTE:
        # A referenced route has no atoms of its own to verify; what it owes is
        # a reference, and that is checked by the contract.
        return bool(parameters.references or parameters.files), diagnostics

    if len(parameters.atoms) != len(graph.atoms):
        diagnostics.append(
            Diagnostic(
                code="PARAMETERIZATION.ATOM_COUNT_CHANGED",
                severity="critical",
                title=(
                    f"{entry.component_id}: the parameters describe "
                    f"{len(parameters.atoms)} atoms and the component has "
                    f"{len(graph.atoms)}"
                ),
                detail=(
                    "The tool added or dropped atoms. Hydrogens added silently are "
                    "the usual cause, and they change the protonation state the "
                    "charges describe."
                ),
                source="parameterize.execution", location=entry.component_id,
            )
        )

    produced = {}
    for atom in parameters.atoms:
        produced[atom.element] = produced.get(atom.element, 0) + 1
    if produced and produced != graph.elements:
        diagnostics.append(
            Diagnostic(
                code="PARAMETERIZATION.COMPOSITION_CHANGED",
                severity="critical",
                title=f"{entry.component_id}: the elemental composition changed",
                detail=(
                    f"in {graph.elements}, out {produced}. The parameters describe a "
                    "different molecule."
                ),
                source="parameterize.execution", location=entry.component_id,
            )
        )

    if parameters.atoms:
        total = parameters.total_partial_charge
        expected = float(parameters.spec.net_charge)
        # 0.01 e is the rounding the MOL2 format carries. A larger gap means the
        # charge method solved a different problem from the one requested.
        if abs(total - expected) > 0.01:
            diagnostics.append(
                Diagnostic(
                    code="PARAMETERIZATION.CHARGE_MISMATCH",
                    severity="critical",
                    title=(
                        f"{entry.component_id}: the partial charges sum to "
                        f"{total:+.4f} and {expected:+.1f} was requested"
                    ),
                    detail=(
                        "The charge method was asked for one net charge and produced "
                        "another. Building with these charges gives a system whose "
                        "total charge is not what the neutralisation step assumes."
                    ),
                    source="parameterize.execution", location=entry.component_id,
                )
            )

        untyped = [a for a in parameters.atoms if not a.atom_type]
        if untyped:
            diagnostics.append(
                Diagnostic(
                    code="PARAMETERIZATION.UNTYPED_ATOMS",
                    severity="critical",
                    title=f"{entry.component_id}: {len(untyped)} atoms have no atom type",
                    detail="An atom with no type has no parameters.",
                    source="parameterize.execution", location=entry.component_id,
                )
            )

    return not any(d.blocking for d in diagnostics), diagnostics
