"""Parsing `leap.log` into structured diagnostics and metrics.

The patterns here were read off real logs produced by the installations on this
machine, not inferred from documentation. tLEAP's output is chatty and its
severity labels are unreliable — a solvated system routinely emits five figures
of "Close contact" warnings that mean nothing more than "water is touching the
solute". Reporting those one by one would bury the two lines that matter.

So the parser does three things:

* extracts hard numbers (charge, volume, residues added, ions placed);
* raises real problems to `error`/`warning`;
* aggregates known-noisy classes into a single counted diagnostic.

The raw log is always kept alongside the result.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic

Stage = Literal["load", "pre_check", "solvation", "ions", "post_check", "save", "other"]

_BLOCK_START = re.compile(r"^.*?/teLeap:\s*(Warning|Fatal Error|Error|Note)[!.]?\s*$")
_ECHOED_COMMAND = re.compile(r"^>\s*(?P<command>\S+)")

#: tLEAP does not terminate its message blocks with a blank line reliably — a
#: "Close contact" warning runs straight into "Checking parameters for unit".
#: These prefixes mark the resumption of ordinary output, so a block ends here.
_BLOCK_TERMINATOR = re.compile(
    r"^\s*(Checking|check:|Unit is OK|Building|Loading|Writing|Creating|Adding|Scaling"
    r"|Total|Volume|Solute|Solvent|The number of boxes|Exiting LEaP|Added\s)"
)

_TOTALS = re.compile(
    r"Exiting LEaP:\s*Errors\s*=\s*(?P<errors>\d+);\s*Warnings\s*=\s*(?P<warnings>\d+);"
    r"\s*Notes\s*=\s*(?P<notes>\d+)"
)
_CHARGE = re.compile(r"Total (?P<kind>unperturbed|perturbed) charge:\s*(?P<value>-?[\d.eE+-]+)")
_VOLUME = re.compile(r"Volume:\s*(?P<value>[\d.eE+-]+)\s*A\^3(?:\s*\((?P<shape>\w+)\))?")
_DENSITY = re.compile(r"Total mass\s+(?P<mass>[\d.eE+-]+)\s*amu,\s*Density\s+(?P<density>[\d.]+)")
_ADDED_RESIDUES = re.compile(r"Added\s+(?P<count>\d+)\s+residues")
_SOLUTE_BOX = re.compile(
    r"Solute vdw bounding box:\s+(?P<x>[\d.]+)\s+(?P<y>[\d.]+)\s+(?P<z>[\d.]+)"
)
_TOTAL_BOX = re.compile(
    r"Total bounding box for atom centers:\s+(?P<x>[\d.]+)\s+(?P<y>[\d.]+)\s+(?P<z>[\d.]+)"
)
_IONS_REQUIRED = re.compile(r"(?P<count>\d+)\s+(?P<ion>\S+)\s+ions? required to neutralize")
_IONS_ADDED = re.compile(r'Adding\s+(?P<count>\d+)\s+counter ions to "(?P<unit>\S+)"')
_CHECK_COUNTS = re.compile(r"check:\s+(?:Warnings|Errors):\s+(?P<count>\d+)")
_UNKNOWN_RESIDUE = re.compile(r"Unknown residue:\s+(?P<name>\S+)")
_TEMPLATE_RETRY = re.compile(r"relaxing end constraints|-no luck")
_TERMINAL_RENAME = re.compile(r"Converting [NC]-terminal residue name to PDB format")
_NO_TYPE = re.compile(r"FATAL:\s+Atom\s+(?P<atom>\.R<[^>]+>\.A<[^>]+>)\s+does not have a type")
_MISSING_BOND = re.compile(r"Could not find bond parameter for:\s*(?P<types>.+)")
_MISSING_ANGLE = re.compile(r"Could not find angle parameter:\s*(?P<types>.+)")
_MISSING_TORSION = re.compile(r"No torsion terms for\s+(?P<types>.+)")
_CLOSE_CONTACT = re.compile(r"Close contact of\s+(?P<distance>[\d.]+)\s+angstroms")
_FILE_NOT_FOUND = re.compile(r"[Cc]ould not open file\s+(?P<path>\S+)")
_UNPERTURBED_NOT_ZERO = re.compile(
    r"The unperturbed charge of the unit.*?is not zero", re.IGNORECASE
)

#: Warning classes that are expected in bulk and are aggregated, not listed.
_NOISY_CLASSES = ("close_contact",)


class ChargeReading(BaseModel):
    stage: Stage
    unperturbed: float | None = None
    perturbed: float | None = None


class SolvationReading(BaseModel):
    residues_added: int | None = None
    volume_angstrom3: float | None = None
    shape: str | None = None
    density_g_cc: float | None = None
    total_mass_amu: float | None = None
    solute_box: tuple[float, float, float] | None = None
    total_box: tuple[float, float, float] | None = None


class LeapLogSummary(BaseModel):
    """Everything worth knowing about one tleap run."""

    errors: int = 0
    warnings: int = 0
    notes: int = 0
    completed: bool = Field(default=False, description="Whether the 'Exiting LEaP' line was found")
    unit_ok: bool | None = None
    charges: list[ChargeReading] = Field(default_factory=list)
    solvation: SolvationReading | None = None
    ions_required: dict[str, int] = Field(default_factory=dict)
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    raw_length_lines: int = 0

    @property
    def solute_charge(self) -> float | None:
        for reading in self.charges:
            if reading.stage in ("pre_check", "load"):
                return reading.unperturbed
        return self.charges[0].unperturbed if self.charges else None

    @property
    def final_charge(self) -> float | None:
        for reading in reversed(self.charges):
            if reading.unperturbed is not None:
                return reading.unperturbed
        return None

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]


def parse_leap_log(text: str) -> LeapLogSummary:
    """Parse a `leap.log` into metrics and diagnostics."""
    lines = text.splitlines()
    summary = LeapLogSummary(raw_length_lines=len(lines))
    stage: Stage = "load"
    aggregates: dict[str, list[str]] = {}
    solvation = SolvationReading()
    saw_solvation = False

    index = 0
    while index < len(lines):
        line = lines[index]

        command_match = _ECHOED_COMMAND.match(line)
        if command_match:
            stage = _stage_for(command_match.group("command"), stage)

        block_match = _BLOCK_START.match(line.strip())
        if block_match:
            kind = block_match.group(1)
            body, index = _read_block(lines, index + 1)
            _classify_block(kind, body, stage, summary, aggregates)
            continue

        if match := _TOTALS.search(line):
            summary.errors = int(match.group("errors"))
            summary.warnings = int(match.group("warnings"))
            summary.notes = int(match.group("notes"))
            summary.completed = True

        elif match := _CHARGE.search(line):
            value = _to_float(match.group("value"))
            reading = _current_charge(summary, stage)
            if match.group("kind") == "unperturbed":
                reading.unperturbed = value
            else:
                reading.perturbed = value

        elif match := _VOLUME.search(line):
            saw_solvation = True
            solvation.volume_angstrom3 = _to_float(match.group("value"))
            solvation.shape = match.group("shape")

        elif match := _DENSITY.search(line):
            saw_solvation = True
            solvation.total_mass_amu = _to_float(match.group("mass"))
            solvation.density_g_cc = _to_float(match.group("density"))

        elif match := _ADDED_RESIDUES.search(line):
            saw_solvation = True
            solvation.residues_added = int(match.group("count"))

        elif match := _SOLUTE_BOX.search(line):
            saw_solvation = True
            solvation.solute_box = _triple(match)

        elif match := _TOTAL_BOX.search(line):
            saw_solvation = True
            solvation.total_box = _triple(match)

        elif match := _IONS_REQUIRED.search(line):
            summary.ions_required[match.group("ion")] = int(match.group("count"))

        elif "Unit is OK" in line:
            summary.unit_ok = True

        elif _CHECK_COUNTS.search(line) and "Errors" in line:
            summary.unit_ok = False

        elif match := _UNKNOWN_RESIDUE.search(line):
            summary.diagnostics.append(_unknown_residue(match.group("name"), line))

        elif match := _NO_TYPE.search(line):
            aggregates.setdefault("no_type", []).append(match.group("atom"))

        elif match := _FILE_NOT_FOUND.search(line):
            summary.diagnostics.append(_file_not_found(match.group("path"), line))

        index += 1

    if saw_solvation:
        summary.solvation = solvation

    summary.diagnostics.extend(_flush_aggregates(aggregates))
    summary.diagnostics.extend(_final_checks(summary))
    summary.diagnostics = _collapse_duplicates(summary.diagnostics)
    return summary


def _collapse_duplicates(diagnostics: list[Diagnostic]) -> list[Diagnostic]:
    """Merge identical findings into one, counted.

    tleap repeats the same message once per chain, per terminus, per unit. On a
    tetramer the user would otherwise see the same sentence eight times.
    """
    collapsed: dict[tuple[str, str, str], Diagnostic] = {}
    counts: dict[tuple[str, str, str], int] = {}
    for diagnostic in diagnostics:
        key = (diagnostic.code, diagnostic.severity, diagnostic.title)
        counts[key] = counts.get(key, 0) + 1
        collapsed.setdefault(key, diagnostic)

    result: list[Diagnostic] = []
    for key, diagnostic in collapsed.items():
        count = counts[key]
        if count > 1:
            diagnostic = diagnostic.model_copy(
                update={"title": f"{diagnostic.title} (x{count})"}
            )
        result.append(diagnostic)
    return result


# ----------------------------------------------------------------- internals


def _read_block(lines: list[str], start: int) -> tuple[list[str], int]:
    """Read a teLeap message block: everything up to a blank line or a new block."""
    body: list[str] = []
    index = start
    while index < len(lines):
        line = lines[index]
        if (
            not line.strip()
            or _BLOCK_START.match(line.strip())
            or _ECHOED_COMMAND.match(line)
            or _BLOCK_TERMINATOR.match(line)
        ):
            break
        body.append(line.rstrip())
        index += 1
    return body, index


def _classify_block(
    kind: str,
    body: list[str],
    stage: Stage,
    summary: LeapLogSummary,
    aggregates: dict[str, list[str]],
) -> None:
    text = "\n".join(body)
    if not text.strip():
        return

    if _CLOSE_CONTACT.search(text):
        aggregates.setdefault("close_contact", []).append(text)
        return

    if "charges of the same sign" in text and "can't neutralize" in text:
        # TITAN deliberately emits both a cation and an anion
        # neutralisation command; exactly one of them is always a no-op.
        summary.diagnostics.append(
            Diagnostic(
                code="LEAP.NEUTRALISATION_NOOP",
                severity="info",
                title="One neutralisation command added no ions, as expected",
                detail=(
                    "TITAN issues both a cation and an anion neutralisation step and "
                    "lets tleap pick the one the charge requires."
                ),
                source="tleap",
                raw=text,
            )
        )
        return

    if match := _UNKNOWN_RESIDUE.search(text):
        aggregates.setdefault("unknown_residue", []).append(match.group("name"))
        return

    if _TERMINAL_RENAME.search(text):
        # savePdb renames NALA/CALA back to ALA so the file is standard PDB.
        # One line per terminus per chain: pure noise on a multimer.
        aggregates.setdefault("terminal_rename", []).append(text)
        return

    if _TEMPLATE_RETRY.search(text):
        # Continuation lines of an unknown-residue message ("..relaxing end
        # constraints", "-no luck"). They add nothing on their own.
        return

    if match := _MISSING_BOND.search(text):
        aggregates.setdefault("missing_bond", []).append(match.group("types").strip())
        return
    if match := _MISSING_ANGLE.search(text):
        aggregates.setdefault("missing_angle", []).append(match.group("types").strip())
        return
    if match := _MISSING_TORSION.search(text):
        aggregates.setdefault("missing_torsion", []).append(match.group("types").strip())
        return
    if _UNPERTURBED_NOT_ZERO.search(text):
        # Before the ion stage this is expected: the solute is charged and the
        # counter-ions have not been placed yet. Only a non-zero charge at the
        # end is a real finding, and `_final_checks` reports that separately.
        pre_ions = stage in ("load", "pre_check", "solvation")
        summary.diagnostics.append(
            Diagnostic(
                code="LEAP.UNIT_NOT_NEUTRAL",
                severity="info" if pre_ions else "warning",
                title=(
                    "Solute is charged before neutralisation, as expected"
                    if pre_ions
                    else "The unit carries a non-zero net charge"
                ),
                detail=text,
                source="tleap",
                location=stage,
                hint=(
                    None
                    if pre_ions
                    else "Enable neutralisation, or confirm the charge is intentional."
                ),
                raw=text,
            )
        )
        return

    severity = {
        "Fatal Error": "critical",
        "Error": "error",
        "Warning": "warning",
        "Note": "info",
    }.get(kind, "warning")

    summary.diagnostics.append(
        Diagnostic(
            code=f"LEAP.{kind.upper().replace(' ', '_')}",
            severity=severity,  # type: ignore[arg-type]
            title=body[0].strip() if body else kind,
            detail=text,
            source="tleap",
            location=stage,
            raw=text,
        )
    )


def _flush_aggregates(aggregates: dict[str, list[str]]) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []

    if contacts := aggregates.get("close_contact"):
        sample = "\n\n".join(contacts[:5])
        count = len(contacts)
        diagnostics.append(
            Diagnostic(
                code="LEAP.CLOSE_CONTACTS",
                severity="info" if count > 100 else "warning",
                title=f"{count} close contacts reported",
                detail=(
                    "After solvation, thousands of these are normal: they are water "
                    "molecules packed against the solute and against each other. "
                    "Before solvation, a handful can indicate genuinely clashing atoms."
                    if count > 100
                    else "Check whether these atoms genuinely clash in the input structure."
                ),
                source="tleap",
                hint="Minimisation resolves ordinary packing contacts.",
                raw=sample,
            )
        )

    if renames := aggregates.get("terminal_rename"):
        diagnostics.append(
            Diagnostic(
                code="LEAP.TERMINAL_RENAMED",
                severity="info",
                title=f"{len(renames)} terminal residues renamed for the output PDB",
                detail=(
                    "savePdb writes NALA/CALA back as ALA so the file is standard PDB. "
                    "The topology is unaffected."
                ),
                source="tleap",
                raw="\n".join(renames[:5]),
            )
        )

    for name in dict.fromkeys(aggregates.get("unknown_residue", [])):
        diagnostics.append(_unknown_residue(name, f"Unknown residue: {name}"))

    if atoms := aggregates.get("no_type"):
        diagnostics.append(
            Diagnostic(
                code="LEAP.ATOM_WITHOUT_TYPE",
                severity="critical",
                title=f"{len(atoms)} atoms have no force field type",
                detail=(
                    "tleap matched these atoms to no template. The residue is either "
                    "non-standard and needs parameterisation, or its atom names do not "
                    "match the force field library."
                ),
                source="tleap",
                hint=(
                    "Parameterise the residue with the Ligand Engine, or check the atom "
                    "naming against the MD toolkit template."
                ),
                raw="\n".join(atoms[:20]),
            )
        )

    for key, code, label in (
        ("missing_bond", "LEAP.MISSING_BOND_PARAM", "bond"),
        ("missing_angle", "LEAP.MISSING_ANGLE_PARAM", "angle"),
        ("missing_torsion", "LEAP.MISSING_TORSION_PARAM", "torsion"),
    ):
        if entries := aggregates.get(key):
            unique = sorted(set(entries))
            diagnostics.append(
                Diagnostic(
                    code=code,
                    severity="error" if key != "missing_torsion" else "warning",
                    title=f"Missing {label} parameters for {len(unique)} atom type combinations",
                    detail="\n".join(unique[:20]),
                    source="tleap",
                    hint=(
                        f"Run parmchk2 to generate the missing {label} terms, or check that "
                        "the right frcmod is loaded."
                    ),
                    raw="\n".join(entries[:20]),
                )
            )

    return diagnostics


def _final_checks(summary: LeapLogSummary) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []

    if not summary.completed:
        diagnostics.append(
            Diagnostic(
                code="LEAP.INCOMPLETE",
                severity="critical",
                title="tleap did not finish",
                detail="The log has no 'Exiting LEaP' line; the process died or was killed.",
                source="tleap",
                hint="Check stderr and the tail of leap.log.",
            )
        )

    final = summary.final_charge
    if final is not None and abs(final) > 1e-3:
        diagnostics.append(
            Diagnostic(
                code="LEAP.RESIDUAL_CHARGE",
                severity="warning",
                title=f"System retains a net charge of {final:+.4f}",
                detail="Ewald methods add a neutralising background, which biases energies.",
                source="tleap",
                hint="Verify the neutralisation step and the ligand formal charges.",
            )
        )

    if summary.solvation and summary.solvation.density_g_cc is not None:
        density = summary.solvation.density_g_cc
        if not 0.7 <= density <= 1.2:
            diagnostics.append(
                Diagnostic(
                    code="LEAP.UNUSUAL_DENSITY",
                    severity="warning",
                    title=f"Solvated density of {density:.3f} g/cc is outside the usual range",
                    detail=(
                        "tleap builds boxes below experimental density on purpose; "
                        "equilibration at constant pressure corrects it. A value far from "
                        "~0.85–1.0 g/cc suggests a packing problem."
                    ),
                    source="tleap",
                )
            )

    return diagnostics


def _current_charge(summary: LeapLogSummary, stage: Stage) -> ChargeReading:
    if summary.charges and summary.charges[-1].stage == stage:
        return summary.charges[-1]
    reading = ChargeReading(stage=stage)
    summary.charges.append(reading)
    return reading


def _stage_for(command: str, current: Stage) -> Stage:
    lowered = command.lower()
    if lowered.startswith("solvate"):
        return "solvation"
    if lowered.startswith("addions"):
        return "ions"
    if lowered.startswith("save"):
        return "save"
    if lowered in ("check", "charge"):
        return "post_check" if current in ("solvation", "ions", "post_check") else "pre_check"
    if lowered.startswith("load") or lowered == "source":
        return "load"
    return current


def _triple(match: re.Match[str]) -> tuple[float, float, float]:
    return (
        float(match.group("x")),
        float(match.group("y")),
        float(match.group("z")),
    )


def _to_float(value: str) -> float | None:
    try:
        return float(value)
    except ValueError:
        return None


def _unknown_residue(name: str, raw: str) -> Diagnostic:
    return Diagnostic(
        code="LEAP.UNKNOWN_RESIDUE",
        severity="error",
        title=f"Unknown residue: {name}",
        detail=(
            f"No loaded force field defines a template for {name}. tleap will leave its "
            "atoms untyped and the build will fail."
        ),
        source="tleap",
        location=name,
        hint=(
            f"If {name} is a ligand or cofactor, parameterise it first. If it is a modified "
            "amino acid, load the matching library."
        ),
        raw=raw.strip(),
    )


def _file_not_found(path: str, raw: str) -> Diagnostic:
    return Diagnostic(
        code="LEAP.FILE_NOT_FOUND",
        severity="error",
        title=f"tleap could not open {path}",
        detail="A referenced parameter or structure file is missing from the build directory.",
        source="tleap",
        location=path,
        hint="Check that the parameter set finished generating before the build ran.",
        raw=raw.strip(),
    )
