"""What the user declares.

A `ProtocolSpec` is the intent: physical durations, temperatures, ensembles.
It contains no MD toolkit variable and no step count. Everything MD toolkit needs is
derived in `validated.py`, from this, once — which is what makes changing `dt`
safe.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from titan.protocol.units import Time

StageType = Literal["minimization", "heating", "equilibration", "production"]
Ensemble = Literal["minimization", "NVE", "NVT", "NPT"]
Thermostat = Literal["none", "berendsen", "andersen", "langevin", "oin"]
Barostat = Literal["none", "berendsen", "monte_carlo"]
BondConstraint = Literal["none", "hydrogen", "all"]

#: Semantic selections the resolver understands. Anything else must come with
#: explicit residues or an expert mask.
SemanticSelection = Literal[
    "solute",
    "solute_heavy_atoms",
    "protein",
    "protein_heavy_atoms",
    "protein_backbone",
    "ligands",
    "ions",
    "water",
    "everything",
    "selected_residues",
    "custom_mask",
]


class SelectionSpec(BaseModel):
    """What to select, said semantically.

    A mask is a compiled artefact, not a specification. `:1-2676&!@H=` means
    nothing without the topology it was compiled against, and the numbers in it
    are tleap unit indices — not PDB residue numbers. Storing only the string is
    how a restraint ends up holding the wrong atoms after a rebuild.
    """

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    semantic: SemanticSelection = "solute_heavy_atoms"
    residue_uids: list[str] = Field(
        default_factory=list,
        description="Canonical ResidueUID keys, for semantic='selected_residues'",
    )
    raw_mask: str | None = Field(
        default=None,
        description="Expert escape hatch, used verbatim for semantic='custom_mask'",
    )
    label: str = ""

    @model_validator(mode="after")
    def _check_inputs(self) -> "SelectionSpec":
        if self.semantic == "selected_residues" and not self.residue_uids:
            raise ValueError("semantic='selected_residues' needs residue_uids")
        if self.semantic == "custom_mask" and not self.raw_mask:
            raise ValueError("semantic='custom_mask' needs raw_mask")
        return self

    def describe(self) -> str:
        if self.label:
            return self.label
        if self.semantic == "selected_residues":
            return f"{len(self.residue_uids)} selected residues"
        if self.semantic == "custom_mask":
            return f"custom mask {self.raw_mask}"
        return self.semantic.replace("_", " ")


class RestraintSpec(BaseModel):
    """Positional restraints on part of the system."""

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    selection: SelectionSpec = Field(default_factory=SelectionSpec)
    force_constant: float = Field(
        default=10.0, gt=0, description="kcal mol^-1 A^-2"
    )
    reference: Literal["previous_stage", "input_coordinates"] = "previous_stage"


class TemperatureSpec(BaseModel):

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")

    start_kelvin: float = Field(default=300.0, ge=0)
    end_kelvin: float = Field(default=300.0, ge=0)
    thermostat: Thermostat = "langevin"
    collision_frequency: float = Field(
        default=2.0, gt=0, description="ps^-1, for Langevin"
    )

    @property
    def is_ramp(self) -> bool:
        return self.start_kelvin != self.end_kelvin


class PressureSpec(BaseModel):

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    target_bar: float = Field(default=1.0, gt=0)
    barostat: Barostat = "monte_carlo"
    relaxation_ps: float = Field(default=1.0, gt=0)


class OutputSpec(BaseModel):
    """Output frequencies, in physical time.

    Declared as intervals rather than step counts so that changing `dt` does not
    silently change how often anything is written.
    """

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    trajectory_interval: Time | None = None
    energy_interval: Time | None = None
    restart_interval: Time | None = None
    write_velocities: bool = False


class MinimizationSpec(BaseModel):
    """Minimisation is counted in cycles, not time."""

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    max_cycles: int = Field(default=5000, gt=0)
    steepest_descent_cycles: int = Field(
        default=1000, ge=0, description="ncyc: cycles before switching to conjugate gradient"
    )
    energy_interval_cycles: int = Field(default=100, gt=0)

    @model_validator(mode="after")
    def _check_cycles(self) -> "MinimizationSpec":
        if self.steepest_descent_cycles > self.max_cycles:
            raise ValueError("steepest_descent_cycles cannot exceed max_cycles")
        return self


class StageSpec(BaseModel):
    """One block of the protocol, as the user thinks of it."""

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    id: str = Field(description="Stable identity, kept across edits and reorders")
    type: StageType
    name: str = ""
    enabled: bool = True

    duration: Time | None = Field(
        default=None, description="Physical duration; None for minimisation"
    )
    timestep: Time | None = None
    ensemble: Ensemble = "NVT"
    temperature: TemperatureSpec = Field(default_factory=TemperatureSpec)
    pressure: PressureSpec = Field(default_factory=PressureSpec)
    restraints: RestraintSpec | None = None
    minimization: MinimizationSpec | None = None
    output: OutputSpec = Field(default_factory=OutputSpec)
    bond_constraints: BondConstraint = "hydrogen"
    cutoff_angstrom: float = Field(default=10.0, gt=0)

    replicas: int = Field(default=1, ge=1)
    seed: int | None = Field(
        default=None,
        description="Base seed; replicas derive distinct seeds from it",
    )
    continues_previous: bool = Field(
        default=True,
        description="Restart from the previous stage rather than starting fresh",
    )

    @model_validator(mode="after")
    def _shape(self) -> "StageSpec":
        if self.type == "minimization":
            if self.minimization is None:
                self.minimization = MinimizationSpec()
            self.ensemble = "minimization"
        elif self.duration is None or self.timestep is None:
            raise ValueError(
                f"stage {self.id!r} of type {self.type!r} needs a duration and a timestep"
            )
        if not self.name:
            self.name = self.type.replace("_", " ").title()
        return self

    @property
    def is_dynamics(self) -> bool:
        return self.type != "minimization"


class ProtocolSpec(BaseModel):
    """An ordered protocol, as declared."""

    # Unknown fields are refused, not ignored.
    #
    # Pydantic's default is to drop them. A `RestraintSpec` passed as
    # `restraint=` instead of `restraints=` was silently discarded and the
    # protocol compiled without any positional restraint at all — the run would
    # have been correct-looking and unrestrained. Every model that carries a
    # scientific decision refuses what it does not understand.
    model_config = ConfigDict(extra="forbid")


    name: str = "protocol"
    stages: list[StageSpec] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def active(self) -> list[StageSpec]:
        return [stage for stage in self.stages if stage.enabled]

    def stage(self, stage_id: str) -> StageSpec:
        for candidate in self.stages:
            if candidate.id == stage_id:
                return candidate
        raise LookupError(f"unknown stage {stage_id!r}")

    @property
    def total_duration(self) -> Time:
        total = Time(0)
        for stage in self.active:
            if stage.duration is not None:
                total = total + stage.duration
        return total


# ------------------------------------------------------------------ presets


def standard_protocol(
    *,
    heating_to: float = 300.0,
    production_length: str = "100 ns",
    timestep: str = "2 fs",
    restraint_selection: SelectionSpec | None = None,
) -> ProtocolSpec:
    """The four-stage protocol, with every value visible rather than implied.

    A preset is a starting point, not a hidden default: everything it sets is
    written into the returned spec and shown by `describe()`.
    """
    selection = restraint_selection or SelectionSpec(semantic="solute_heavy_atoms")
    step = Time.parse(timestep)

    return ProtocolSpec(
        name="standard equilibration and production",
        stages=[
            StageSpec(
                id="stage-min-restrained",
                type="minimization",
                name="Restrained minimisation",
                minimization=MinimizationSpec(
                    max_cycles=5000, steepest_descent_cycles=2000
                ),
                restraints=RestraintSpec(
                    selection=selection,
                    force_constant=10.0,
                    reference="input_coordinates",
                ),
                continues_previous=False,
            ),
            StageSpec(
                id="stage-heat",
                type="heating",
                name="Heating",
                duration=Time.parse("200 ps"),
                timestep=step,
                ensemble="NVT",
                temperature=TemperatureSpec(start_kelvin=0.0, end_kelvin=heating_to),
                restraints=RestraintSpec(selection=selection, force_constant=10.0),
                output=OutputSpec(
                    trajectory_interval=Time.parse("10 ps"),
                    energy_interval=Time.parse("1 ps"),
                    restart_interval=Time.parse("50 ps"),
                ),
                continues_previous=True,
            ),
            StageSpec(
                id="stage-equil-density",
                type="equilibration",
                name="Density equilibration",
                duration=Time.parse("500 ps"),
                timestep=step,
                ensemble="NPT",
                temperature=TemperatureSpec(
                    start_kelvin=heating_to, end_kelvin=heating_to
                ),
                pressure=PressureSpec(enabled=True, target_bar=1.0),
                restraints=RestraintSpec(selection=selection, force_constant=5.0),
                output=OutputSpec(
                    trajectory_interval=Time.parse("10 ps"),
                    energy_interval=Time.parse("1 ps"),
                    restart_interval=Time.parse("100 ps"),
                ),
            ),
            StageSpec(
                id="stage-production",
                type="production",
                name="Production",
                duration=Time.parse(production_length),
                timestep=step,
                ensemble="NPT",
                temperature=TemperatureSpec(
                    start_kelvin=heating_to, end_kelvin=heating_to
                ),
                pressure=PressureSpec(enabled=True, target_bar=1.0),
                restraints=None,
                output=OutputSpec(
                    trajectory_interval=Time.parse("100 ps"),
                    energy_interval=Time.parse("10 ps"),
                    restart_interval=Time.parse("1 ns"),
                ),
            ),
        ],
    )
