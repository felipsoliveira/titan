"""The Ligand Engine: three routes, one service.

`validate_existing` is the first-class path. Curated parameters that a user
already trusts get checked, not regenerated — and the check is thorough enough
that trust becomes evidence.

`parameterize` is the automatic GAFF2 path. It runs antechamber and parmchk2 and
then submits the result to exactly the same validation, so a generated parameter
set is held to the same standard as a supplied one.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from titan.adapters.mdtools.antechamber import (
    AntechtoolkitAdapter,
    ParameterizationRequest,
    Parmchk2Adapter,
)
from titan.adapters.mdtools.ligand_check import LigandCheckResult, LigandChecker
from titan.adapters.mdtools.tleap import TleapAdapter
from titan.adapters.execution.runner import ToolRunner
from titan.diagnostics import Diagnostic
from titan.domain.artifacts import Artifact
from titan.domain.parameters import ChemistryConfirmation, ParameterSet
from titan.environment.discovery import ToolkitInstallation
from titan.ligands.chemistry import LigandFacts, check_chemistry, summarise
from titan.ligands.frcmod import FrcmodFile, check_frcmod, read_frcmod
from titan.ligands.mapping import ResidueInstance, check_mapping
from titan.ligands.mol2 import Mol2File, Mol2ParseError, read_mol2


class LigandReport(BaseModel):
    """Everything known about one candidate parameter set."""

    residue_name: str
    mol2_path: Path | None = None
    frcmod_path: Path | None = None
    facts: LigandFacts | None = None
    frcmod_summary: dict[str, int] = Field(default_factory=dict)
    isolated_check: LigandCheckResult | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    parameter_set: ParameterSet | None = None
    artifacts: list[Artifact] = Field(default_factory=list)

    @property
    def errors(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def warnings(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.severity == "warning"]

    @property
    def usable(self) -> bool:
        return not self.errors and self.mol2_path is not None

    @property
    def worst_severity(self) -> str:
        if self.errors:
            return max(d.severity for d in self.errors)
        if self.warnings:
            return "warning"
        return "info"


class LigandService:
    """Validates and generates ligand parameter sets."""

    def __init__(
        self,
        installation: ToolkitInstallation,
        project_root: Path,
        *,
        small_molecule_leaprc: str = "leaprc.gaff2",
    ) -> None:
        self.installation = installation
        self.project_root = Path(project_root)
        self.small_molecule_leaprc = small_molecule_leaprc
        self.runner = ToolRunner(installation=installation)
        self.tleap = TleapAdapter(runner=self.runner)
        self.checker = LigandChecker(self.tleap)
        self.antechamber = AntechtoolkitAdapter(self.runner)
        self.parmchk2 = Parmchk2Adapter(self.runner)

    # ------------------------------------------------------------- inspection

    def inspect(self, mol2_path: Path, frcmod_path: Path | None = None) -> LigandReport:
        """File-level facts and checks, with no subprocess.

        Fast enough to run on every keystroke in a file picker.
        """
        report = LigandReport(residue_name="", mol2_path=Path(mol2_path))
        try:
            mol2 = read_mol2(mol2_path)
        except Mol2ParseError as exc:
            report.diagnostics.append(
                Diagnostic(
                    code="LIGAND.UNREADABLE",
                    severity="critical",
                    title=f"Cannot read {Path(mol2_path).name}",
                    detail=str(exc),
                    source="ligands.service",
                    location=str(mol2_path),
                )
            )
            return report

        facts = summarise(mol2)
        report.facts = facts
        report.residue_name = facts.residue_name
        report.diagnostics.extend(check_chemistry(mol2, label=facts.residue_name))

        if frcmod_path is not None:
            report.frcmod_path = Path(frcmod_path)
            frcmod = read_frcmod(frcmod_path)
            report.frcmod_summary = _frcmod_summary(frcmod)
            report.diagnostics.extend(check_frcmod(frcmod, label=facts.residue_name))

        return report

    # -------------------------------------------------------------- route one

    async def validate_existing(
        self,
        mol2_path: Path,
        frcmod_path: Path | None,
        *,
        workdir: Path,
        declared_charge: int | None = None,
        instances: list[ResidueInstance] | None = None,
        run_isolated_build: bool = True,
        parameter_set_id: str | None = None,
    ) -> LigandReport:
        """Route 1: parameters the user already has."""
        report = self.inspect(mol2_path, frcmod_path)
        if report.facts is None:
            return report

        mol2 = read_mol2(mol2_path)
        residue_name = report.residue_name

        if declared_charge is not None:
            report.diagnostics = [
                d for d in report.diagnostics if d.code != "LIGAND.CHARGE_MISMATCH"
            ]
            report.diagnostics.extend(
                check_chemistry(mol2, declared_charge=declared_charge, label=residue_name)
            )
            report.diagnostics = _dedupe(report.diagnostics)

        if instances is not None:
            report.diagnostics.extend(check_mapping(mol2, instances, label=residue_name))

        if run_isolated_build:
            expected = declared_charge
            if expected is None and report.facts is not None:
                expected = report.facts.nearest_integer_charge
            check = await self.checker.check(
                residue_name=residue_name or "LIG",
                mol2_path=Path(mol2_path),
                frcmod_path=Path(frcmod_path) if frcmod_path else None,
                workdir=Path(workdir),
                small_molecule_leaprc=self.small_molecule_leaprc,
                expected_charge=expected,
            )
            report.isolated_check = check
            report.diagnostics.extend(check.diagnostics)

        report.diagnostics = _dedupe(report.diagnostics)
        report.parameter_set = self._build_parameter_set(
            report,
            parameter_set_id=parameter_set_id,
            declared_charge=declared_charge,
            origin="curated_source",
        )
        return report

    # -------------------------------------------------------------- route two

    async def parameterize(
        self,
        request: ParameterizationRequest,
        *,
        workdir: Path,
        instances: list[ResidueInstance] | None = None,
        parameter_set_id: str | None = None,
    ) -> LigandReport:
        """Route 2: automatic GAFF2 via antechamber and parmchk2."""
        workdir = Path(workdir)
        report = LigandReport(residue_name=request.residue_name)
        report.diagnostics.extend(request.preflight())
        if any(d.blocking for d in report.diagnostics):
            return report

        antechamber = await self.antechamber.run(request, workdir)
        report.diagnostics.extend(antechamber.diagnostics)
        if antechamber.tool_result is not None:
            report.artifacts.extend(
                _artifacts_for(
                    [antechamber.mol2_path],
                    "ligand_mol2",
                    antechamber.tool_result,
                    self.project_root,
                )
            )
        if not antechamber.succeeded:
            return report

        parmchk2 = await self.parmchk2.run(
            antechamber.mol2_path,
            workdir,
            residue_name=request.residue_name,
            atom_type_scheme=request.atom_type_scheme,
        )
        report.diagnostics.extend(parmchk2.diagnostics)
        if parmchk2.tool_result is not None and parmchk2.frcmod_path is not None:
            report.artifacts.extend(
                _artifacts_for(
                    [parmchk2.frcmod_path],
                    "ligand_frcmod",
                    parmchk2.tool_result,
                    self.project_root,
                )
            )
        if not parmchk2.succeeded:
            return report

        # The generated set faces exactly the same validation as a supplied one.
        validated = await self.validate_existing(
            antechamber.mol2_path,
            parmchk2.frcmod_path,
            workdir=workdir / "check",
            declared_charge=request.formal_charge,
            instances=instances,
            parameter_set_id=parameter_set_id,
        )
        validated.diagnostics = _dedupe(report.diagnostics + validated.diagnostics)
        validated.artifacts = report.artifacts + validated.artifacts
        if validated.parameter_set is not None:
            validated.parameter_set.charge_method = request.charge_method
            validated.parameter_set.atom_type_scheme = request.atom_type_scheme
            validated.parameter_set.chemistry.confirmed_by_user = (
                request.charge_origin in ("user", "accepted_suggestion")
            )
        return validated

    # -------------------------------------------------------------- internals

    def _build_parameter_set(
        self,
        report: LigandReport,
        *,
        parameter_set_id: str | None,
        declared_charge: int | None,
        origin: str,
    ) -> ParameterSet | None:
        if report.facts is None or not report.usable:
            return None
        facts = report.facts
        guessed: list[str] = []
        if report.frcmod_path is not None:
            frcmod = read_frcmod(report.frcmod_path)
            guessed = [
                entry.line.strip()
                for entry in frcmod.entries
                if entry.penalty or entry.empirical or entry.default_value
            ]

        return ParameterSet(
            id=parameter_set_id or f"param-{facts.residue_name or 'LIG'}",
            residue_name=(facts.residue_name or "LIG")[:4],
            label=facts.residue_name or "ligand",
            source_artifact_id=str(report.mol2_path),
            chemistry=ChemistryConfirmation(
                net_charge=(
                    declared_charge
                    if declared_charge is not None
                    else facts.nearest_integer_charge
                ),
                confirmed_by_user=declared_charge is not None,
            ),
            guessed_parameters=guessed,
            validated=report.isolated_check is not None and report.isolated_check.ok,
        )


def _frcmod_summary(frcmod: FrcmodFile) -> dict[str, int]:
    return {
        "entries": len(frcmod.entries),
        "needs_revision": len(frcmod.needs_revision),
        "high_penalty": len(frcmod.high_penalty),
        "empirical": len(frcmod.empirical),
        "defaulted": len(frcmod.defaulted),
    }


def _artifacts_for(paths, kind, tool_result, project_root) -> list[Artifact]:
    artifacts: list[Artifact] = []
    for path in paths:
        if path is not None and Path(path).is_file():
            artifacts.append(
                Artifact.from_path(
                    Path(path),
                    kind,
                    produced_by=tool_result.invocation,
                )
            )
    return artifacts


def _dedupe(diagnostics: list[Diagnostic]) -> list[Diagnostic]:
    seen: set[tuple[str, str]] = set()
    unique: list[Diagnostic] = []
    for diagnostic in diagnostics:
        key = (diagnostic.code, diagnostic.title)
        if key not in seen:
            seen.add(key)
            unique.append(diagnostic)
    return unique
