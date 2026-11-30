"""antechamber and parmchk2.

Two rules govern this module.

**Nothing is inferred silently.** antechamber will happily accept `-nc` guessed
from a structure, and be wrong for any species whose protonation state is not
the one the file happens to encode. The request object therefore requires the
formal charge; the caller may have obtained it from a user, from a suggestion
the user accepted, or from a curated source, but it must say which.

**A PDB input is a warning, not a convenience.** PDB carries no bond orders and
usually no hydrogens, so antechamber must guess both. That guess produced the
broken ADP parameters this project was calibrated against. It is allowed,
because sometimes it is all there is, but it is reported every time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from titan.adapters.execution.runner import ToolResult, ToolRunner
from titan.diagnostics import Diagnostic
from titan.domain.parameters import AtomTypeScheme, ChargeMethod

InputFormat = Literal["sdf", "mol2", "pdb", "mdl", "ac", "prepi"]

#: File extension to the format name antechamber expects after `-fi`.
_FORMAT_BY_SUFFIX: dict[str, InputFormat] = {
    ".sdf": "sdf",
    ".sd": "sdf",
    ".mol": "mdl",
    ".mdl": "mdl",
    ".mol2": "mol2",
    ".pdb": "pdb",
    ".ac": "ac",
    ".prepi": "prepi",
}

#: Formats that carry bond orders and, normally, explicit hydrogens.
_TRUSTWORTHY_FORMATS = {"sdf", "mol2", "mdl"}

CHARGE_METHOD_LABELS: dict[str, str] = {
    "bcc": "AM1-BCC (semiempirical, the GAFF default)",
    "gas": "Gasteiger (fast, crude; not for production MD)",
    "mul": "Mulliken",
    "resp": "RESP (requires a prior QM calculation)",
    "cm2": "CM2",
    "esp": "Kollman ESP",
}


class ParameterizationRequest(BaseModel):
    """Everything antechamber needs, stated rather than guessed."""

    input_path: Path
    residue_name: str = Field(max_length=4)
    formal_charge: int
    multiplicity: int = 1
    atom_type_scheme: AtomTypeScheme = "gaff2"
    charge_method: ChargeMethod = "bcc"
    charge_origin: Literal["user", "accepted_suggestion", "curated_source"] = "user"
    input_format: InputFormat | None = Field(
        default=None, description="Inferred from the extension when omitted"
    )

    def resolved_format(self) -> InputFormat:
        if self.input_format is not None:
            return self.input_format
        suffix = self.input_path.suffix.lower()
        try:
            return _FORMAT_BY_SUFFIX[suffix]
        except KeyError:
            raise ValueError(
                f"Cannot infer an antechamber format from {suffix!r}. "
                f"Known: {', '.join(sorted(_FORMAT_BY_SUFFIX))}"
            ) from None

    def preflight(self) -> list[Diagnostic]:
        """Checks that do not require running anything."""
        diagnostics: list[Diagnostic] = []

        if not self.input_path.is_file():
            diagnostics.append(
                Diagnostic(
                    code="ANTECHMD toolkit.INPUT_MISSING",
                    severity="critical",
                    title=f"Input structure not found: {self.input_path}",
                    detail="",
                    source="antechamber",
                )
            )
            return diagnostics

        try:
            fmt = self.resolved_format()
        except ValueError as exc:
            return [
                Diagnostic(
                    code="ANTECHMD toolkit.UNKNOWN_FORMAT",
                    severity="error",
                    title="Unsupported input format",
                    detail=str(exc),
                    source="antechamber",
                )
            ]

        if fmt not in _TRUSTWORTHY_FORMATS:
            diagnostics.append(
                Diagnostic(
                    code="ANTECHMD toolkit.LOSSY_INPUT",
                    severity="warning",
                    title=f"Parameterising from {fmt.upper()} means guessing the chemistry",
                    detail=(
                        "PDB carries no bond orders and usually no hydrogens, so antechamber "
                        "must infer both from geometry. The failure mode is silent: it "
                        "produces a complete-looking parameter set describing a different "
                        "molecule — typically with sp-hybridised carbons and no hydrogens."
                    ),
                    source="antechamber",
                    location=str(self.input_path),
                    hint=(
                        "Prefer SDF or MOL2 with explicit hydrogens in the protonation "
                        "state you intend to simulate."
                    ),
                )
            )

        if self.charge_method == "gas":
            diagnostics.append(
                Diagnostic(
                    code="ANTECHMD toolkit.WEAK_CHARGE_METHOD",
                    severity="warning",
                    title="Gasteiger charges are not suitable for production MD",
                    detail="Useful for a quick look; AM1-BCC is the GAFF default for a reason.",
                    source="antechamber",
                )
            )

        if abs(self.formal_charge) >= 3:
            diagnostics.append(
                Diagnostic(
                    code="ANTECHMD toolkit.HIGHLY_CHARGED",
                    severity="warning",
                    title=f"{self.residue_name} carries a formal charge of {self.formal_charge:+d}",
                    detail=(
                        "AM1-BCC was parameterised largely on neutral and singly charged "
                        "species. A molecule this charged is where it is least reliable, "
                        "and where the protonation state you chose matters most — the "
                        "charge is usually carried by ionisable groups whose state at "
                        "the simulated pH is a modelling decision rather than something "
                        "readable off a structure file."
                    ),
                    source="antechamber",
                    location=self.residue_name,
                    hint=(
                        "Prefer curated parameters or an explicit RESP fit, and confirm "
                        "the protonation state is the one you intend to simulate."
                    ),
                )
            )

        if self.multiplicity != 1:
            diagnostics.append(
                Diagnostic(
                    code="ANTECHMD toolkit.OPEN_SHELL",
                    severity="warning",
                    title=f"Multiplicity {self.multiplicity} requested",
                    detail="Open-shell species are outside GAFF's intended scope.",
                    source="antechamber",
                )
            )

        return diagnostics


class AntechtoolkitResult(BaseModel):
    mol2_path: Path | None = None
    tool_result: ToolResult | None = None
    sqm_output: Path | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.mol2_path is not None and self.mol2_path.is_file()


class AntechtoolkitAdapter:
    """Runs antechamber and parmchk2 for one species."""

    def __init__(self, runner: ToolRunner) -> None:
        self.runner = runner

    async def run(
        self,
        request: ParameterizationRequest,
        workdir: Path,
        *,
        timeout: float = 3600.0,
    ) -> AntechtoolkitResult:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        result = AntechtoolkitResult()
        result.diagnostics.extend(request.preflight())
        if any(d.blocking for d in result.diagnostics):
            return result

        import shutil

        local_input = workdir / request.input_path.name
        if local_input.resolve() != request.input_path.resolve():
            shutil.copy2(request.input_path, local_input)

        output = workdir / f"{request.residue_name}.mol2"
        args = [
            "-i", local_input.name,
            "-fi", request.resolved_format(),
            "-o", output.name,
            "-fo", "mol2",
            "-c", request.charge_method,
            "-nc", str(request.formal_charge),
            "-m", str(request.multiplicity),
            "-at", request.atom_type_scheme,
            "-rn", request.residue_name,
            "-s", "2",
            "-pf", "y",
        ]

        tool_result = await self.runner.run(
            "antechamber", args, cwd=workdir, timeout=timeout
        )
        result.tool_result = tool_result

        sqm_out = workdir / "sqm.out"
        if sqm_out.is_file():
            result.sqm_output = sqm_out
            result.diagnostics.extend(_check_sqm(sqm_out))

        if output.is_file() and output.stat().st_size > 0:
            result.mol2_path = output
        else:
            result.diagnostics.append(
                Diagnostic(
                    code="ANTECHMD toolkit.NO_OUTPUT",
                    severity="critical",
                    title="antechamber produced no MOL2",
                    detail=(tool_result.combined_output or "No output captured.")[-3000:],
                    source="antechamber",
                    location=str(workdir),
                    hint=(
                        "A charge/multiplicity that does not match the structure is the "
                        "usual cause; check sqm.out."
                    ),
                    raw=tool_result.combined_output[-3000:] or None,
                )
            )

        return result


class Parmchk2Result(BaseModel):
    frcmod_path: Path | None = None
    tool_result: ToolResult | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def succeeded(self) -> bool:
        return self.frcmod_path is not None and self.frcmod_path.is_file()


class Parmchk2Adapter:
    """Generates the frcmod for a typed MOL2."""

    def __init__(self, runner: ToolRunner) -> None:
        self.runner = runner

    async def run(
        self,
        mol2_path: Path,
        workdir: Path,
        *,
        residue_name: str,
        atom_type_scheme: AtomTypeScheme = "gaff2",
        timeout: float = 600.0,
    ) -> Parmchk2Result:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        result = Parmchk2Result()

        output = workdir / f"{residue_name}.frcmod"
        args = [
            "-i", Path(mol2_path).name,
            "-f", "mol2",
            "-o", output.name,
            "-s", atom_type_scheme,
        ]
        tool_result = await self.runner.run("parmchk2", args, cwd=workdir, timeout=timeout)
        result.tool_result = tool_result

        if output.is_file():
            result.frcmod_path = output
        else:
            result.diagnostics.append(
                Diagnostic(
                    code="PARMCHK2.NO_OUTPUT",
                    severity="critical",
                    title="parmchk2 produced no frcmod",
                    detail=(tool_result.combined_output or "No output captured.")[-2000:],
                    source="parmchk2",
                    location=str(workdir),
                )
            )

        return result


def _check_sqm(sqm_out: Path) -> list[Diagnostic]:
    """Read the semiempirical charge calculation's own verdict."""
    try:
        text = sqm_out.read_text(errors="replace")
    except OSError:
        return []

    if "Calculation Completed" in text or "Final Structure" in text:
        return []

    tail = "\n".join(text.splitlines()[-25:])
    return [
        Diagnostic(
            code="SQM.NOT_CONVERGED",
            severity="error",
            title="The AM1 charge calculation did not converge",
            detail=(
                "sqm did not report a completed calculation, so the BCC charges derived "
                "from it are unreliable.\n\n" + tail
            ),
            source="sqm",
            location=str(sqm_out),
            hint=(
                "Often caused by a bad starting geometry or a charge that does not match "
                "the structure's protonation."
            ),
            raw=tail,
        )
    ]
