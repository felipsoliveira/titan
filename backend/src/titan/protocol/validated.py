"""Deriving every MD toolkit number from the declared intent, once.

`ProtocolSpec` says "200 ps at 2 fs". `ValidatedProtocol` records that this is
100,000 steps, that the division was exact, and that a 10 ps trajectory interval
is `ntwx=5000` producing 20 frames. Nothing downstream recomputes any of it, so
`describe()` and the generated `.in` files cannot disagree: they read the same
derived values.

Every derivation keeps what was requested alongside what was achieved. When they
differ the protocol does not compile.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.protocol.selection import ResolvedSelection, SelectionResolver
from titan.protocol.spec import ProtocolSpec, StageSpec
from titan.protocol.units import Time, divide, suggest_timesteps

#: Timestep above which bonds to hydrogen must be constrained.
UNCONSTRAINED_TIMESTEP_LIMIT = Time.parse("1 fs")
HYDROGEN_CONSTRAINED_LIMIT = Time.parse("2 fs")

#: A restraint at or above this in production is worth questioning.
STRONG_RESTRAINT = 1.0

#: Temperature jump between consecutive stages that deserves a warning.
LARGE_TEMPERATURE_JUMP = 50.0


class DerivedInterval(BaseModel):
    """An output frequency, in steps, derived from a physical interval."""

    requested: Time
    steps: int
    actual: Time
    exact: bool
    occurrences: int = Field(default=0, description="How many times it fires")

    def describe(self) -> str:
        return f"every {self.actual.format()} ({self.steps:,} steps)"


class DerivedTiming(BaseModel):
    """The core derivation: physical duration into a step count."""

    duration_requested: Time
    timestep: Time
    nstlim: int
    duration_actual: Time
    exact: bool

    @property
    def dt_picoseconds(self):
        return self.timestep.picoseconds


class ValidatedStage(BaseModel):
    """One stage, with every MD toolkit quantity derived and recorded."""

    spec: StageSpec
    timing: DerivedTiming | None = None
    trajectory: DerivedInterval | None = None
    energy: DerivedInterval | None = None
    restart: DerivedInterval | None = None
    restraint: ResolvedSelection | None = None
    replica_seeds: list[int] = Field(default_factory=list)
    output_basename: str = ""
    reads_restart_from: str | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def frames(self) -> int:
        return self.trajectory.occurrences if self.trajectory else 0


class ValidatedProtocol(BaseModel):
    """A protocol that has been checked and fully derived."""

    name: str
    stages: list[ValidatedStage] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    topology_sha256: str | None = None

    @property
    def all_diagnostics(self) -> list[Diagnostic]:
        return self.diagnostics + [d for s in self.stages for d in s.diagnostics]

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.all_diagnostics if d.blocking]

    @property
    def warnings(self) -> list[Diagnostic]:
        return [d for d in self.all_diagnostics if d.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.blocking

    @property
    def total_duration(self) -> Time:
        total = Time(0)
        for stage in self.stages:
            if stage.timing is not None:
                total = total + stage.timing.duration_actual
        return total

    @property
    def total_frames(self) -> int:
        return sum(stage.frames * max(stage.spec.replicas, 1) for stage in self.stages)

    def stage(self, stage_id: str) -> ValidatedStage:
        for candidate in self.stages:
            if candidate.spec.id == stage_id:
                return candidate
        raise LookupError(f"unknown stage {stage_id!r}")

    def digest(self) -> str:
        """A hash identifying this protocol, for reproducible generation."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()


# --------------------------------------------------------------- validation


def validate_protocol(
    spec: ProtocolSpec,
    *,
    resolver: SelectionResolver | None = None,
    topology_sha256: str | None = None,
) -> ValidatedProtocol:
    """Derive and check a protocol. Nothing is rounded, nothing is assumed."""
    validated = ValidatedProtocol(name=spec.name, topology_sha256=topology_sha256)
    active = spec.active

    if not active:
        validated.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.EMPTY",
                severity="error",
                title="The protocol has no enabled stages",
                detail="",
                source="protocol.validation",
            )
        )
        return validated

    seen_basenames: dict[str, str] = {}
    previous: ValidatedStage | None = None

    for index, stage_spec in enumerate(active):
        stage = ValidatedStage(spec=stage_spec)
        stage.output_basename = _basename(stage_spec, index)

        _derive_timing(stage)
        _derive_outputs(stage)
        _derive_seeds(stage)
        _resolve_restraint(stage, resolver)
        _check_ensemble(stage)
        _check_timestep_constraints(stage)
        _check_temperature(stage, previous)
        _check_continuity(stage, previous, index)
        _check_basename(stage, seen_basenames)

        validated.stages.append(stage)
        previous = stage

    _check_protocol_shape(validated)
    return validated


def _basename(spec: StageSpec, index: int) -> str:
    slug = spec.id.removeprefix("stage-") or spec.type
    return f"{index + 1:02d}_{slug}"


# -------------------------------------------------------------- derivations


def _derive_timing(stage: ValidatedStage) -> None:
    spec = stage.spec
    if not spec.is_dynamics:
        return

    assert spec.duration is not None and spec.timestep is not None
    result = divide(spec.duration, spec.timestep)

    stage.timing = DerivedTiming(
        duration_requested=spec.duration,
        timestep=spec.timestep,
        nstlim=result.steps,
        duration_actual=result.actual,
        exact=result.exact,
    )

    if not result.exact:
        alternatives = suggest_timesteps(spec.duration)
        hint = (
            "Timesteps that divide this duration exactly: "
            + ", ".join(t.format() for t in alternatives)
            if alternatives
            else "Adjust the duration to a multiple of the timestep."
        )
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.DURATION_NOT_DIVISIBLE",
                severity="error",
                title=(
                    f"{spec.name}: {spec.duration.format()} is not a whole number of "
                    f"{spec.timestep.format()} steps"
                ),
                detail=result.describe(),
                source="protocol.validation",
                location=spec.id,
                hint=hint,
            )
        )


def _derive_outputs(stage: ValidatedStage) -> None:
    spec = stage.spec
    if not spec.is_dynamics or stage.timing is None:
        return

    for field, attribute, code_name in (
        ("trajectory_interval", "trajectory", "trajectory"),
        ("energy_interval", "energy", "energy"),
        ("restart_interval", "restart", "restart"),
    ):
        requested: Time | None = getattr(spec.output, field)
        if requested is None:
            continue

        result = divide(requested, spec.timestep)
        occurrences = (
            stage.timing.duration_actual.attoseconds // result.actual.attoseconds
            if result.actual.attoseconds
            else 0
        )
        derived = DerivedInterval(
            requested=requested,
            steps=result.steps,
            actual=result.actual,
            exact=result.exact,
            occurrences=occurrences,
        )
        setattr(stage, attribute, derived)

        if not result.exact:
            stage.diagnostics.append(
                Diagnostic(
                    code="PROTOCOL.INTERVAL_NOT_DIVISIBLE",
                    severity="error",
                    title=(
                        f"{spec.name}: the {code_name} interval "
                        f"{requested.format()} is not a whole number of "
                        f"{spec.timestep.format()} steps"
                    ),
                    detail=result.describe(),
                    source="protocol.validation",
                    location=spec.id,
                    hint=(
                        "Output frequencies are declared in physical time so they "
                        "survive a change of timestep; that only works when they "
                        "divide exactly."
                    ),
                )
            )

        if requested > stage.timing.duration_actual:
            stage.diagnostics.append(
                Diagnostic(
                    code="PROTOCOL.INTERVAL_EXCEEDS_DURATION",
                    severity="error",
                    title=(
                        f"{spec.name}: the {code_name} interval "
                        f"{requested.format()} is longer than the stage itself "
                        f"({stage.timing.duration_actual.format()})"
                    ),
                    detail="Nothing would ever be written.",
                    source="protocol.validation",
                    location=spec.id,
                )
            )
        elif derived.occurrences and derived.occurrences > 100_000:
            stage.diagnostics.append(
                Diagnostic(
                    code="PROTOCOL.EXCESSIVE_OUTPUT",
                    severity="warning",
                    title=(
                        f"{spec.name}: writing {derived.occurrences:,} "
                        f"{code_name} records"
                    ),
                    detail=(
                        f"Every {derived.actual.format()} over "
                        f"{stage.timing.duration_actual.format()}. Trajectories at "
                        "this density are usually larger than they are useful."
                    ),
                    source="protocol.validation",
                    location=spec.id,
                )
            )


def _derive_seeds(stage: ValidatedStage) -> None:
    """Give every replica a distinct, reproducible seed.

    Replicas sharing a seed with the same starting coordinates are the same
    trajectory computed twice: the statistics look independent and are not.
    """
    spec = stage.spec
    if not spec.is_dynamics:
        return

    if spec.seed is None:
        base = int(
            hashlib.sha256(f"{spec.id}".encode()).hexdigest()[:8], 16
        ) % 900_000 + 1000
    else:
        base = spec.seed

    stage.replica_seeds = [base + replica * 7919 for replica in range(spec.replicas)]

    if len(set(stage.replica_seeds)) != len(stage.replica_seeds):
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.DUPLICATE_SEEDS",
                severity="error",
                title=f"{spec.name}: replicas share a random seed",
                detail="Replicas with the same seed and coordinates are not independent.",
                source="protocol.validation",
                location=spec.id,
            )
        )


def _resolve_restraint(stage: ValidatedStage, resolver: SelectionResolver | None) -> None:
    spec = stage.spec
    if spec.restraints is None:
        return

    if resolver is None:
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.NO_TOPOLOGY",
                severity="error",
                title=f"{spec.name}: restraints cannot be resolved without a topology",
                detail=(
                    "A restraint mask is compiled against a specific system. Without "
                    "one there is no way to know which atoms it would hold."
                ),
                source="protocol.validation",
                location=spec.id,
                hint="Build the system first, then compile the protocol against it.",
            )
        )
        return

    stage.restraint = resolver.resolve(spec.restraints.selection)
    stage.diagnostics.extend(stage.restraint.diagnostics)
    _cross_overlaps_with_restraint(stage, spec, resolver)

    if (
        spec.type == "production"
        and spec.restraints.force_constant >= STRONG_RESTRAINT
    ):
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.RESTRAINED_PRODUCTION",
                severity="warning",
                title=(
                    f"{spec.name}: production is restrained at "
                    f"{spec.restraints.force_constant:g} kcal/mol/A^2"
                ),
                detail=(
                    "Restraints during production bias every conformational property "
                    "measured from it. Intentional for some questions, and a common "
                    "leftover from the equilibration stage."
                ),
                source="protocol.validation",
                location=spec.id,
            )
        )


# ------------------------------------------------------------------- checks


def _check_ensemble(stage: ValidatedStage) -> None:
    spec = stage.spec
    if not spec.is_dynamics:
        return

    if spec.ensemble == "NPT" and not spec.pressure.enabled:
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.NPT_WITHOUT_BAROSTAT",
                severity="error",
                title=f"{spec.name}: NPT requested with no pressure control",
                detail="Constant pressure needs a barostat; without one this is NVT.",
                source="protocol.validation",
                location=spec.id,
            )
        )

    if spec.ensemble != "NPT" and spec.pressure.enabled:
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.PRESSURE_IN_FIXED_VOLUME",
                severity="error",
                title=f"{spec.name}: pressure control configured in {spec.ensemble}",
                detail=(
                    "A barostat rescales the box, which is precisely what a "
                    f"{spec.ensemble} ensemble does not do."
                ),
                source="protocol.validation",
                location=spec.id,
            )
        )

    if spec.ensemble in ("NVT", "NPT") and spec.temperature.thermostat == "none":
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.NO_THERMOSTAT",
                severity="error",
                title=f"{spec.name}: {spec.ensemble} requested with no thermostat",
                detail="Constant temperature needs one.",
                source="protocol.validation",
                location=spec.id,
            )
        )


def _check_timestep_constraints(stage: ValidatedStage) -> None:
    spec = stage.spec
    if not spec.is_dynamics or spec.timestep is None:
        return

    if spec.bond_constraints == "none" and spec.timestep > UNCONSTRAINED_TIMESTEP_LIMIT:
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.TIMESTEP_TOO_LONG",
                severity="error",
                title=(
                    f"{spec.name}: {spec.timestep.format()} with unconstrained bonds"
                ),
                detail=(
                    "Bond vibrations involving hydrogen have a period near 10 fs. "
                    "Integrating them with a step above 1 fs does not conserve energy."
                ),
                source="protocol.validation",
                location=spec.id,
                hint="Constrain bonds to hydrogen (SHAKE), or use a 1 fs step.",
            )
        )

    if spec.bond_constraints == "hydrogen" and spec.timestep > HYDROGEN_CONSTRAINED_LIMIT:
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.TIMESTEP_NEEDS_HMR",
                severity="warning",
                title=(
                    f"{spec.name}: {spec.timestep.format()} exceeds the usual limit "
                    "for hydrogen-constrained dynamics"
                ),
                detail=(
                    "Above 2 fs, heavy-atom motions become the limiting frequency. "
                    "Hydrogen mass repartitioning is the usual way to justify 4 fs."
                ),
                source="protocol.validation",
                location=spec.id,
                hint="Repartition hydrogen masses in the topology, or reduce the step.",
            )
        )


def _check_temperature(stage: ValidatedStage, previous: ValidatedStage | None) -> None:
    spec = stage.spec
    if not spec.is_dynamics:
        return

    if spec.type == "heating" and not spec.temperature.is_ramp:
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.HEATING_WITHOUT_RAMP",
                severity="error",
                title=(
                    f"{spec.name}: a heating stage with start and end both at "
                    f"{spec.temperature.start_kelvin:g} K"
                ),
                detail="Nothing is being heated.",
                source="protocol.validation",
                location=spec.id,
            )
        )

    if previous is not None and previous.spec.is_dynamics:
        gap = abs(spec.temperature.start_kelvin - previous.spec.temperature.end_kelvin)
        if gap > LARGE_TEMPERATURE_JUMP:
            stage.diagnostics.append(
                Diagnostic(
                    code="PROTOCOL.TEMPERATURE_JUMP",
                    severity="warning",
                    title=(
                        f"{spec.name} starts at {spec.temperature.start_kelvin:g} K "
                        f"after a stage ending at "
                        f"{previous.spec.temperature.end_kelvin:g} K"
                    ),
                    detail=f"A {gap:g} K discontinuity between consecutive stages.",
                    source="protocol.validation",
                    location=spec.id,
                )
            )

        if previous.spec.ensemble != spec.ensemble:
            stage.diagnostics.append(
                Diagnostic(
                    code="PROTOCOL.ENSEMBLE_CHANGE",
                    severity="info",
                    title=(
                        f"{spec.name}: {previous.spec.ensemble} -> {spec.ensemble}"
                    ),
                    detail=(
                        "Switching ensemble between stages is normal; the point at "
                        "which the barostat turns on determines when the density is "
                        "allowed to relax."
                    ),
                    source="protocol.validation",
                    location=spec.id,
                )
            )


def _check_continuity(
    stage: ValidatedStage, previous: ValidatedStage | None, index: int
) -> None:
    spec = stage.spec
    if not spec.continues_previous:
        return

    if previous is None or index == 0:
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.NO_PREVIOUS_STAGE",
                severity="error",
                title=f"{spec.name}: set to continue from a stage that does not exist",
                detail=(
                    "The first stage has no restart to read. The MD toolkit would be told "
                    "irest=1 with no velocities available."
                ),
                source="protocol.validation",
                location=spec.id,
                hint="Start this stage fresh, or place another stage before it.",
            )
        )
        return

    stage.reads_restart_from = previous.output_basename

    if not previous.spec.is_dynamics and spec.is_dynamics:
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.NO_VELOCITIES_TO_CONTINUE",
                severity="info",
                title=f"{spec.name}: continuing from a minimisation",
                detail=(
                    "Minimisation writes coordinates but no velocities, so this stage "
                    "starts from a fresh Maxwell-Boltzmann distribution "
                    "(irest=0, ntx=1) rather than a true continuation."
                ),
                source="protocol.validation",
                location=spec.id,
            )
        )


def _check_basename(stage: ValidatedStage, seen: dict[str, str]) -> None:
    """Guard against two stages writing to the same files.

    Output names carry their position (`01_`, `02_`), so a collision between
    generated files is impossible by construction. The reachable hazard is a
    repeated stage **id**: `protocol.stage(id)` would return only the first, and
    seeds are derived from the id, so two stages sharing one would run identical
    trajectories while appearing to be independent.
    """
    if stage.spec.id in seen:
        stage.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.DUPLICATE_STAGE_ID",
                severity="error",
                title=f"Two stages share the id {stage.spec.id!r}",
                detail=(
                    "Stage ids must be unique: they identify a stage across edits, "
                    "and random seeds are derived from them. Two stages with the same "
                    "id produce the same seed and therefore the same trajectory."
                ),
                source="protocol.validation",
                location=stage.spec.id,
                hint="Give each stage a distinct id.",
            )
        )
    seen[stage.spec.id] = stage.output_basename


def _check_protocol_shape(protocol: ValidatedProtocol) -> None:
    kinds = [s.spec.type for s in protocol.stages]

    if "production" in kinds:
        production = [s for s in protocol.stages if s.spec.type == "production"]
        for stage in production:
            if stage.timing and stage.timing.duration_actual < Time.parse("1 ns"):
                protocol.diagnostics.append(
                    Diagnostic(
                        code="PROTOCOL.SHORT_PRODUCTION",
                        severity="warning",
                        title=(
                            f"{stage.spec.name} runs for "
                            f"{stage.timing.duration_actual.format()}"
                        ),
                        detail=(
                            "Short for most equilibrium properties. Fine for a test, "
                            "and worth confirming it is intentional."
                        ),
                        source="protocol.validation",
                        location=stage.spec.id,
                    )
                )

    barostat_index = next(
        (i for i, s in enumerate(protocol.stages) if s.spec.pressure.enabled), None
    )
    heating_index = next(
        (i for i, s in enumerate(protocol.stages) if s.spec.type == "heating"), None
    )
    if (
        barostat_index is not None
        and heating_index is not None
        and barostat_index <= heating_index
    ):
        protocol.diagnostics.append(
            Diagnostic(
                code="PROTOCOL.BAROSTAT_DURING_HEATING",
                severity="warning",
                title="The barostat is active during or before heating",
                detail=(
                    "The box volume responds to a temperature that is still changing, "
                    "so the density equilibrates against a moving target. The usual "
                    "order is: heat at constant volume, then relax the density."
                ),
                source="protocol.validation",
            )
        )


def _cross_overlaps_with_restraint(stage, spec, resolver) -> None:
    """Ask what this stage's restraint does to the overlaps already found.

    The geometry is searched once for the whole protocol and crossed here with
    each stage's own restrained atoms. A stage with no restraint, or a narrow
    one, can legitimately resolve a clash that a stage freezing both sides
    cannot — so the same 746 overlapping pairs block one stage and not another,
    and the finding has to be per stage rather than per system.
    """
    from titan.structure.overlaps import classify_overlaps, overlap_diagnostics

    report = resolver.overlap_report()
    if report is None or not report.overlaps:
        return

    crossed = classify_overlaps(report, stage.restraint.topology_atom_indices)
    stage.diagnostics.extend(overlap_diagnostics(crossed, stage_id=spec.id))
