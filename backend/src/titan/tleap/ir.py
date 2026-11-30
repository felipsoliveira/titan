"""A typed intermediate representation for tLEAP programs.

`tleap.in` is never produced by concatenating strings. A build first becomes a
`TleapProgram` — a list of typed commands, each carrying the reason it exists —
and only then is rendered to text. That buys three things:

* deterministic output that can be diffed and golden-tested;
* structural ordering guarantees (you cannot `solvateOct` before `loadPdb`);
* the ability to answer "why is this line here?" for every line in the script.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic


class Phase:
    """Execution phases. Commands are emitted in ascending phase order."""

    SETUP = 0
    FORCE_FIELD = 10
    PARAMETERS = 20
    UNITS = 30
    ASSEMBLY = 40
    PRE_CHECK = 50
    SOLVATION = 60
    IONS = 70
    FINALIZE = 80
    POST_CHECK = 90
    SAVE = 100
    QUIT = 110


class TleapCommand(BaseModel):
    """Base class: every command knows its phase and why it was emitted."""

    origin: str = Field(
        default="", description="Human-readable justification rendered as a comment"
    )
    phase_override: int | None = None

    #: Subclasses set this.
    default_phase: int = Field(default=Phase.ASSEMBLY, exclude=True)

    @property
    def phase(self) -> int:
        return self.phase_override if self.phase_override is not None else self.default_phase

    def to_tleap(self) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def referenced_paths(self) -> list[Path]:
        return []


# --------------------------------------------------------------------- setup


class SetDefault(TleapCommand):
    op: Literal["set_default"] = "set_default"
    variable: str
    value: str
    default_phase: int = Field(default=Phase.SETUP, exclude=True)

    def to_tleap(self) -> str:
        return f"set default {self.variable} {self.value}"


class RawCommand(TleapCommand):
    """Escape hatch for expert users. Rendered verbatim, never reinterpreted."""

    op: Literal["raw"] = "raw"
    text: str
    default_phase: int = Field(default=Phase.ASSEMBLY, exclude=True)

    def to_tleap(self) -> str:
        return self.text


# -------------------------------------------------------------- force fields


class SourceLeaprc(TleapCommand):
    op: Literal["source"] = "source"
    leaprc: str
    default_phase: int = Field(default=Phase.FORCE_FIELD, exclude=True)

    def to_tleap(self) -> str:
        return f"source {self.leaprc}"


# ---------------------------------------------------------------- parameters


class LoadAmberParams(TleapCommand):
    op: Literal["load_params"] = "load_params"
    path: str = Field(description="frcmod name resolved from dat/leap/parm, or a project path")
    default_phase: int = Field(default=Phase.PARAMETERS, exclude=True)

    def to_tleap(self) -> str:
        return f"loadAmberParams {self.path}"

    def referenced_paths(self) -> list[Path]:
        return [Path(self.path)] if "/" in self.path else []


class LoadAmberPrep(TleapCommand):
    op: Literal["load_prep"] = "load_prep"
    path: str
    default_phase: int = Field(default=Phase.PARAMETERS, exclude=True)

    def to_tleap(self) -> str:
        return f"loadAmberPrep {self.path}"

    def referenced_paths(self) -> list[Path]:
        return [Path(self.path)]


class LoadOff(TleapCommand):
    op: Literal["load_off"] = "load_off"
    path: str
    default_phase: int = Field(default=Phase.PARAMETERS, exclude=True)

    def to_tleap(self) -> str:
        return f"loadOff {self.path}"

    def referenced_paths(self) -> list[Path]:
        return [Path(self.path)] if "/" in self.path else []


# --------------------------------------------------------------------- units


class LoadMol2(TleapCommand):
    op: Literal["load_mol2"] = "load_mol2"
    variable: str
    path: str
    default_phase: int = Field(default=Phase.UNITS, exclude=True)

    def to_tleap(self) -> str:
        return f"{self.variable} = loadMol2 {self.path}"

    def referenced_paths(self) -> list[Path]:
        return [Path(self.path)]


class LoadPdb(TleapCommand):
    op: Literal["load_pdb"] = "load_pdb"
    variable: str
    path: str
    default_phase: int = Field(default=Phase.UNITS, exclude=True)

    def to_tleap(self) -> str:
        return f"{self.variable} = loadPdb {self.path}"

    def referenced_paths(self) -> list[Path]:
        return [Path(self.path)]


class Combine(TleapCommand):
    op: Literal["combine"] = "combine"
    variable: str
    parts: list[str]
    default_phase: int = Field(default=Phase.ASSEMBLY, exclude=True)

    def to_tleap(self) -> str:
        return f"{self.variable} = combine {{ {' '.join(self.parts)} }}"


class Bond(TleapCommand):
    """An explicit bond, e.g. a disulfide or a covalent ligand linkage."""

    op: Literal["bond"] = "bond"
    atom_a: str = Field(description="e.g. 'mol.123.SG'")
    atom_b: str
    order: str | None = Field(default=None, description="S, D, T or A; omitted means single")
    default_phase: int = Field(default=Phase.ASSEMBLY, exclude=True)

    def to_tleap(self) -> str:
        suffix = f" {self.order}" if self.order else ""
        return f"bond {self.atom_a} {self.atom_b}{suffix}"


# ---------------------------------------------------------------- inspection


class Check(TleapCommand):
    op: Literal["check"] = "check"
    variable: str
    default_phase: int = Field(default=Phase.PRE_CHECK, exclude=True)

    def to_tleap(self) -> str:
        return f"check {self.variable}"


class Charge(TleapCommand):
    op: Literal["charge"] = "charge"
    variable: str
    default_phase: int = Field(default=Phase.PRE_CHECK, exclude=True)

    def to_tleap(self) -> str:
        return f"charge {self.variable}"


# ------------------------------------------------------------------ solvation


class Solvate(TleapCommand):
    op: Literal["solvate"] = "solvate"
    variable: str
    shape: Literal["cubic", "truncated_octahedron"]
    solvent_box: str
    clearance: float
    closeness: float | None = None
    iso: bool = False
    default_phase: int = Field(default=Phase.SOLVATION, exclude=True)

    def to_tleap(self) -> str:
        command = "solvateOct" if self.shape == "truncated_octahedron" else "solvateBox"
        parts = [command, self.variable, self.solvent_box, _number(self.clearance)]
        if self.closeness is not None:
            parts.append(_number(self.closeness))
        if self.iso and self.shape == "cubic":
            parts.append("iso")
        return " ".join(parts)


class SetBox(TleapCommand):
    op: Literal["set_box"] = "set_box"
    variable: str
    mode: Literal["vdw", "centers"] = "vdw"
    default_phase: int = Field(default=Phase.FINALIZE, exclude=True)

    def to_tleap(self) -> str:
        return f"setBox {self.variable} {self.mode}"


# ----------------------------------------------------------------------- ions


class AddIons(TleapCommand):
    """Ion addition. `count=0` means "add exactly enough to neutralise"."""

    op: Literal["add_ions"] = "add_ions"
    variable: str
    ion: str
    count: int
    second_ion: str | None = None
    second_count: int | None = None
    method: Literal["addIons", "addIons2", "addIonsRand"] = "addIonsRand"
    default_phase: int = Field(default=Phase.IONS, exclude=True)

    def to_tleap(self) -> str:
        parts = [self.method, self.variable, self.ion, str(self.count)]
        if self.second_ion is not None:
            parts.extend([self.second_ion, str(self.second_count or 0)])
        return " ".join(parts)


# ----------------------------------------------------------------------- save


class SaveAmberParm(TleapCommand):
    op: Literal["save_parm"] = "save_parm"
    variable: str
    prmtop: str
    inpcrd: str
    default_phase: int = Field(default=Phase.SAVE, exclude=True)

    def to_tleap(self) -> str:
        return f"saveAmberParm {self.variable} {self.prmtop} {self.inpcrd}"


class SavePdb(TleapCommand):
    op: Literal["save_pdb"] = "save_pdb"
    variable: str
    path: str
    default_phase: int = Field(default=Phase.SAVE, exclude=True)

    def to_tleap(self) -> str:
        return f"savePdb {self.variable} {self.path}"


class Quit(TleapCommand):
    op: Literal["quit"] = "quit"
    default_phase: int = Field(default=Phase.QUIT, exclude=True)

    def to_tleap(self) -> str:
        return "quit"


AnyCommand = Annotated[
    Union[
        SetDefault,
        SourceLeaprc,
        LoadAmberParams,
        LoadAmberPrep,
        LoadOff,
        LoadMol2,
        LoadPdb,
        Combine,
        Bond,
        Check,
        Charge,
        Solvate,
        SetBox,
        AddIons,
        SaveAmberParm,
        SavePdb,
        RawCommand,
        Quit,
    ],
    Field(discriminator="op"),
]


class TleapProgram(BaseModel):
    """An ordered, validated tLEAP program."""

    title: str = "TITAN build"
    commands: list[AnyCommand] = Field(default_factory=list)
    #: Free-form provenance lines rendered in the script header.
    header_notes: list[str] = Field(default_factory=list)

    def add(self, command: TleapCommand) -> TleapCommand:
        self.commands.append(command)  # type: ignore[arg-type]
        return command

    def ordered(self) -> list[TleapCommand]:
        """Commands in execution order; stable within a phase."""
        return [c for _, c in sorted(enumerate(self.commands), key=lambda p: (p[1].phase, p[0]))]

    def defined_variables(self) -> set[str]:
        names: set[str] = set()
        for command in self.commands:
            variable = getattr(command, "variable", None)
            if variable and isinstance(command, (LoadMol2, LoadPdb, Combine)):
                names.add(variable)
        return names

    def validate_program(self) -> list[Diagnostic]:
        """Structural checks that do not require running tleap."""
        diagnostics: list[Diagnostic] = []
        ordered = self.ordered()

        if not any(isinstance(c, SourceLeaprc) for c in ordered):
            diagnostics.append(
                Diagnostic(
                    code="TLEAP.NO_FORCE_FIELD",
                    severity="error",
                    title="No force field is sourced",
                    detail="The program contains no `source leaprc.*` command.",
                    source="tleap.ir",
                )
            )

        defined = self.defined_variables()
        for command in ordered:
            # `SetDefault.variable` names a tleap setting, not a unit, so only
            # commands that genuinely consume a unit are checked here.
            if isinstance(command, _UNIT_CONSUMERS):
                variable = command.variable
                if variable not in defined:
                    diagnostics.append(
                        Diagnostic(
                            code="TLEAP.UNDEFINED_UNIT",
                            severity="error",
                            title=f"Unit {variable!r} is used but never created",
                            detail=f"`{command.to_tleap()}` refers to an undefined unit.",
                            source="tleap.ir",
                        )
                    )

            for path in command.referenced_paths():
                if any(ch.isspace() for ch in str(path)):
                    diagnostics.append(
                        Diagnostic(
                            code="TLEAP.PATH_WITH_SPACE",
                            severity="error",
                            title="tleap cannot read paths containing spaces",
                            detail=f"`{path}` would be split into separate arguments.",
                            source="tleap.ir",
                            location=str(path),
                            hint="Move the project to a path without spaces.",
                        )
                    )

        saves = [c for c in ordered if isinstance(c, SaveAmberParm)]
        if not saves:
            diagnostics.append(
                Diagnostic(
                    code="TLEAP.NO_OUTPUT",
                    severity="warning",
                    title="The program saves no topology",
                    detail="No `saveAmberParm` command is present.",
                    source="tleap.ir",
                )
            )

        return diagnostics


#: Commands whose `variable` field must name a unit created earlier.
_UNIT_CONSUMERS = (Check, Charge, Solvate, SetBox, AddIons, SaveAmberParm, SavePdb)


def _number(value: float) -> str:
    """Render floats the way MD toolkit scripts conventionally do."""
    if value == int(value):
        return f"{value:.1f}"
    return f"{value:g}"
