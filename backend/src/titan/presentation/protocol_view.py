"""The protocol, as the interface needs it.

Every value here is the effective one — read from `ValidatedProtocol`, the same
source the `.in` files are written from. The panel and the file cannot disagree
because neither recomputes anything.

The generated `mdin` text travels with each stage. It belongs in the interface
for auditing, folded away rather than absent: a user should be able to see the
exact MD toolkit input without leaving the structure, and should not have to read it
to understand the stage.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from titan.presentation.projection import SelectionProjection, project_selection
from titan.presentation.scene import DiagnosticView, StructureView
from titan.protocol.compiler import compile_stage
from titan.protocol.describe import describe_stage
from titan.protocol.validated import ValidatedProtocol, ValidatedStage
from titan.structure.plan import PreparationMapping


class RestraintView(BaseModel):
    """A restraint, with the atoms it actually holds."""

    force_constant: float
    reference: str = "previous_stage"
    projection: SelectionProjection

    @property
    def blocking(self) -> bool:
        return bool(self.projection.blocking)


class StageView(BaseModel):
    """One stage, in effective values."""

    id: str
    name: str
    type: str
    order: int
    enabled: bool = True

    #: Ordered label/value pairs for the contextual panel.
    facts: list[tuple[str, str]] = Field(default_factory=list)
    description: str = Field(default="", description="describe_stage(), verbatim")
    mdin: str = Field(default="", description="The generated MD toolkit input")
    restraint: RestraintView | None = None
    diagnostics: list[DiagnosticView] = Field(default_factory=list)

    @property
    def has_restraint(self) -> bool:
        return self.restraint is not None


class ProtocolView(BaseModel):
    """The protocol as a strip of stages."""

    name: str
    digest: str
    total_duration: str = ""
    total_frames: int = 0
    stages: list[StageView] = Field(default_factory=list)
    diagnostics: list[DiagnosticView] = Field(default_factory=list)
    topology: str | None = None

    def stage(self, stage_id: str) -> StageView | None:
        for candidate in self.stages:
            if candidate.id == stage_id:
                return candidate
        return None


def build_protocol_view(
    protocol: ValidatedProtocol,
    view: StructureView,
    mapping: PreparationMapping,
    *,
    topology: Path | None = None,
) -> ProtocolView:
    """Turn a validated protocol into something the viewer can draw."""
    result = ProtocolView(
        name=protocol.name,
        digest=protocol.digest(),
        total_duration=protocol.total_duration.format(),
        total_frames=protocol.total_frames,
        topology=str(topology) if topology else None,
    )

    for index, stage in enumerate(protocol.stages, start=1):
        result.stages.append(
            _build_stage_view(stage, index, view, mapping, topology)
        )

    result.diagnostics = [
        _diagnostic_view(f"protocol-diag-{i:03d}", diagnostic)
        for i, diagnostic in enumerate(protocol.diagnostics)
    ]
    return result


def _build_stage_view(
    stage: ValidatedStage,
    order: int,
    view: StructureView,
    mapping: PreparationMapping,
    topology: Path | None,
) -> StageView:
    spec = stage.spec
    stage_view = StageView(
        id=spec.id,
        name=spec.name,
        type=spec.type,
        order=order,
        enabled=spec.enabled,
        description=describe_stage(stage, index=order),
        mdin=compile_stage(stage).render(),
        facts=_facts(stage),
    )

    if spec.restraints is not None and stage.restraint is not None:
        projection = project_selection(stage.restraint, view, mapping, topology)
        stage_view.restraint = RestraintView(
            force_constant=spec.restraints.force_constant,
            reference=spec.restraints.reference,
            projection=projection,
        )
        stage_view.diagnostics.extend(
            _diagnostic_view(f"{spec.id}-proj-{i:02d}", d)
            for i, d in enumerate(projection.diagnostics)
        )

    stage_view.diagnostics.extend(
        _diagnostic_view(f"{spec.id}-diag-{i:02d}", d)
        for i, d in enumerate(stage.diagnostics)
    )
    return stage_view


def _facts(stage: ValidatedStage) -> list[tuple[str, str]]:
    """The compact panel: effective values, in reading order."""
    spec = stage.spec
    facts: list[tuple[str, str]] = []

    if spec.type == "minimization":
        minim = spec.minimization
        assert minim is not None
        facts.append(("Cycles", f"{minim.max_cycles:,}"))
        facts.append(
            ("Steepest descent", f"first {minim.steepest_descent_cycles:,} cycles")
        )
        return facts

    timing = stage.timing
    assert timing is not None
    temperature = spec.temperature

    if temperature.is_ramp:
        facts.append(
            ("Temperature", f"{temperature.start_kelvin:g} → {temperature.end_kelvin:g} K")
        )
    else:
        facts.append(("Temperature", f"{temperature.end_kelvin:g} K"))

    facts.append(
        (
            "Duration",
            f"{timing.duration_actual.format()} · {timing.timestep.format()}",
        )
    )
    facts.append(("Steps", f"{timing.nstlim:,}"))
    facts.append(("Ensemble", spec.ensemble))

    if spec.pressure.enabled:
        facts.append(("Pressure", f"{spec.pressure.target_bar:g} bar"))

    if stage.trajectory:
        facts.append(
            (
                "Trajectory",
                f"every {stage.trajectory.actual.format()} · "
                f"{stage.trajectory.occurrences:,} frames",
            )
        )
    if stage.energy:
        facts.append(("Energy", f"every {stage.energy.actual.format()}"))

    if spec.replicas > 1:
        facts.append(("Replicas", f"{spec.replicas} · seeds {stage.replica_seeds}"))
    elif stage.replica_seeds:
        facts.append(("Seed", str(stage.replica_seeds[0])))

    return facts


def _diagnostic_view(identifier: str, diagnostic) -> DiagnosticView:
    return DiagnosticView(
        id=identifier,
        code=diagnostic.code,
        severity=diagnostic.severity,
        title=diagnostic.title,
        detail=diagnostic.detail,
        hint=diagnostic.hint,
        source=diagnostic.source,
        residue_ids=[],
        blocking=diagnostic.blocking,
    )
