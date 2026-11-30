"""The build service: recipe in, validated topology out.

A build is a transaction with four stages:

1. **Preflight** — check the recipe against what the installation provides.
   A recipe asking for a force field this MD toolkit does not ship fails here,
   in milliseconds, instead of after a twenty-minute solvation.
2. **Staging** — copy every input into an isolated build directory. tleap only
   ever sees basenames in its own working directory, so a build cannot be
   affected by, or affect, anything outside it.
3. **Execution** — one pass, or two when a salt concentration has to be turned
   into an ion count.
4. **Verification** — re-read the result with ParmEd and compare it against what
   tleap claimed.
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from pydantic import BaseModel

from titan.adapters.mdtools.tleap import TleapAdapter, TleapRunResult
from titan.adapters.mdtools.topology import reconcile_composition, validate_topology
from titan.adapters.execution.runner import StreamCallback, ToolRunner
from titan.diagnostics import Diagnostic
from titan.domain.artifacts import Artifact
from titan.domain.build import BuildMetrics, BuildRevision
from titan.domain.ids import stable_hash
from titan.domain.system import SystemRecipe, check_compatibility
from titan.environment.discovery import ToolkitInstallation
from titan.ligands.chemistry import check_chemistry
from titan.ligands.frcmod import check_frcmod, read_frcmod
from titan.ligands.mapping import check_residue_name_collisions, scan_structure
from titan.ligands.mol2 import Mol2File, Mol2ParseError, read_mol2
from titan.tleap.compiler import (
    BuildInputs,
    LigandInput,
    compile_probe_program,
    compile_program,
)


class BuildOptions(BaseModel):
    """Knobs that affect how the build runs, not what it produces."""

    timeout_seconds: float = 3600.0
    run_probe_pass: bool = True
    keep_probe_artifacts: bool = True


class BuildSystemService:
    """Turns a `SystemRecipe` into a `BuildRevision`."""

    def __init__(
        self,
        installation: ToolkitInstallation,
        project_root: Path,
        *,
        options: BuildOptions | None = None,
    ) -> None:
        self.installation = installation
        self.project_root = Path(project_root)
        self.options = options or BuildOptions()
        self.runner = ToolRunner(installation=installation)
        self.tleap = TleapAdapter(runner=self.runner)

    # ------------------------------------------------------------------ build

    async def build(
        self,
        recipe: SystemRecipe,
        inputs: BuildInputs,
        *,
        build_id: str,
        on_line: StreamCallback | None = None,
    ) -> BuildRevision:
        started = time.monotonic()
        workdir = self.project_root / "builds" / build_id
        revision = BuildRevision(
            id=build_id,
            recipe_hash=stable_hash(recipe.model_dump(mode="json")),
            structure_revision_id=recipe.structure_revision_id,
            installation_id=self.installation.id,
            installation_version=self.installation.version,
            workdir=workdir,
            status="running",
        )

        preflight = self._preflight(recipe, inputs)
        revision.diagnostics.extend(preflight)
        if any(d.blocking for d in preflight):
            revision.status = "failed"
            revision.duration_seconds = round(time.monotonic() - started, 3)
            return revision

        workdir.mkdir(parents=True, exist_ok=True)
        try:
            staged, staging_diagnostics = self._stage(inputs, workdir)
        except FileNotFoundError as exc:
            revision.diagnostics.append(
                Diagnostic(
                    code="BUILD.INPUT_MISSING",
                    severity="critical",
                    title="A required input file is missing",
                    detail=str(exc),
                    source="build.service",
                    hint="Regenerate the structure revision or the ligand parameters.",
                )
            )
            revision.status = "failed"
            revision.duration_seconds = round(time.monotonic() - started, 3)
            return revision

        revision.diagnostics.extend(staging_diagnostics)

        if self._needs_probe(recipe):
            probe = await self._run_probe(recipe, staged, workdir, on_line=on_line)
            revision.diagnostics.extend(_probe_diagnostics(probe))
            water_count = (
                probe.summary.solvation.residues_added if probe.summary.solvation else None
            )
            if water_count:
                staged.probe_water_count = water_count
                staged.resolved_salt_pairs = recipe.ionization.pairs_for(water_count)
            else:
                revision.diagnostics.append(
                    Diagnostic(
                        code="BUILD.PROBE_INCONCLUSIVE",
                        severity="warning",
                        title="Could not measure the water count",
                        detail=(
                            "The probe pass produced no solvation report, so the requested "
                            "salt concentration could not be converted into an ion count."
                        ),
                        source="build.service",
                        hint="The system will be built neutral, without background salt.",
                    )
                )

        program = compile_program(recipe, staged)
        result = await self.tleap.execute(
            program,
            workdir,
            timeout=self.options.timeout_seconds,
            on_line=on_line,
        )
        revision.diagnostics.extend(result.diagnostics)

        self._collect_artifacts(revision, recipe, result, workdir)
        self._verify(revision, recipe, workdir, workdir / staged.structure_pdb)

        revision.metrics = self._metrics(recipe, result, revision)
        revision.status = "succeeded" if not revision.errors else "failed"
        revision.duration_seconds = round(time.monotonic() - started, 3)
        return revision

    # ------------------------------------------------------------- internals

    def _preflight(self, recipe: SystemRecipe, inputs: BuildInputs) -> list[Diagnostic]:
        diagnostics = list(check_compatibility(recipe, self.installation.capabilities))
        if not self.installation.usable:
            diagnostics.append(
                Diagnostic(
                    code="BUILD.INSTALLATION_INCOMPLETE",
                    severity="critical",
                    title="The selected MD toolkit installation is incomplete",
                    detail=self.installation.display_name,
                    source="build.service",
                    hint="Select a different installation in the environment settings.",
                )
            )
        diagnostics.extend(self._preflight_ligands(inputs))
        return diagnostics

    def _preflight_ligands(self, inputs: BuildInputs) -> list[Diagnostic]:
        """Validate every ligand's chemistry before a single tleap command runs.

        This is where a placeholder parameter stops being an academic concern.
        An frcmod line marked `ATTN, need revision` produces a topology tleap is
        perfectly happy with and a simulation whose numbers are meaningless for
        those terms, so it blocks the build rather than warning about it.
        """
        diagnostics: list[Diagnostic] = []
        templates: dict[str, Mol2File] = {}

        for ligand in inputs.ligands:
            label = ligand.label or ligand.residue_name
            mol2_path = self._resolve(ligand.mol2_path)
            frcmod_path = self._resolve(ligand.frcmod_path)

            if not mol2_path.is_file():
                diagnostics.append(
                    Diagnostic(
                        code="BUILD.LIGAND_MOL2_MISSING",
                        severity="critical",
                        title=f"{label}: MOL2 not found",
                        detail=str(mol2_path),
                        source="build.service",
                    )
                )
                continue

            try:
                mol2 = read_mol2(mol2_path)
            except Mol2ParseError as exc:
                diagnostics.append(
                    Diagnostic(
                        code="BUILD.LIGAND_UNREADABLE",
                        severity="critical",
                        title=f"{label}: cannot read the MOL2",
                        detail=str(exc),
                        source="build.service",
                        location=str(mol2_path),
                    )
                )
                continue

            templates[ligand.residue_name] = mol2
            diagnostics.extend(check_chemistry(mol2, label=label))

            declared = mol2.residue_names[0] if mol2.residue_names else ""
            if declared and declared != ligand.residue_name:
                diagnostics.append(
                    Diagnostic(
                        code="BUILD.LIGAND_NAME_MISMATCH",
                        severity="error",
                        title=(
                            f"{label}: the recipe calls it {ligand.residue_name!r} but the "
                            f"MOL2 declares {declared!r}"
                        ),
                        detail=(
                            "tleap names the unit from the recipe and matches PDB residues "
                            "by the name inside the file. A mismatch means the ligand is "
                            "loaded but never attaches to the structure."
                        ),
                        source="build.service",
                        location=label,
                    )
                )

            if frcmod_path.is_file():
                diagnostics.extend(check_frcmod(read_frcmod(frcmod_path), label=label))
            else:
                diagnostics.append(
                    Diagnostic(
                        code="BUILD.LIGAND_FRCMOD_MISSING",
                        severity="critical",
                        title=f"{label}: frcmod not found",
                        detail=str(frcmod_path),
                        source="build.service",
                    )
                )

        diagnostics.extend(check_residue_name_collisions(templates))
        return diagnostics

    def _resolve(self, relative: str) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else self.project_root / path

    def _expected_composition(self, structure_pdb: Path) -> dict[str, int]:
        """Non-polymer residues in the input, counted by name."""
        try:
            scan = scan_structure(structure_pdb)
        except Exception:
            # Reconciliation is a safety net; if the structure cannot be
            # re-read the build is not failed on that account.
            return {}
        counts: dict[str, int] = {}
        for instance in scan.instances:
            counts[instance.name] = counts.get(instance.name, 0) + 1
        return counts

    def _stage(self, inputs: BuildInputs, workdir: Path) -> tuple[BuildInputs, list[Diagnostic]]:
        """Copy inputs into the build directory and rewrite paths.

        Inputs go into `inputs/` rather than beside the outputs. They used to
        share a directory, which meant a structure called `system.pdb` was
        silently overwritten by the `system.pdb` that `savePdb` writes — the
        input no longer existed by the time anything tried to read it back.
        Keeping the two apart removes the whole class of collision.
        """
        diagnostics: list[Diagnostic] = []
        staging = workdir / "inputs"
        staging.mkdir(parents=True, exist_ok=True)
        seen: dict[str, Path] = {}

        def place(relative: str) -> str:
            source = Path(relative)
            if not source.is_absolute():
                source = self.project_root / source
            if not source.is_file():
                raise FileNotFoundError(f"{source} (referenced as {relative!r})")
            name = source.name
            if name in seen and seen[name] != source.resolve():
                diagnostics.append(
                    Diagnostic(
                        code="BUILD.NAME_COLLISION",
                        severity="error",
                        title=f"Two different inputs are both named {name}",
                        detail=f"{seen[name]} and {source}",
                        source="build.service",
                        hint="Rename one of them; tleap resolves inputs by filename.",
                    )
                )
            seen[name] = source.resolve()
            shutil.copy2(source, staging / name)
            return f"inputs/{name}"

        staged = BuildInputs(
            structure_pdb=place(inputs.structure_pdb),
            ligands=[
                LigandInput(
                    residue_name=ligand.residue_name,
                    mol2_path=place(ligand.mol2_path),
                    frcmod_path=place(ligand.frcmod_path),
                    label=ligand.label,
                )
                for ligand in inputs.ligands
            ],
            explicit_bonds=list(inputs.explicit_bonds),
            resolved_salt_pairs=inputs.resolved_salt_pairs,
            probe_water_count=inputs.probe_water_count,
        )
        return staged, diagnostics

    def _needs_probe(self, recipe: SystemRecipe) -> bool:
        return (
            self.options.run_probe_pass
            and recipe.periodic
            and recipe.ionization.salt_concentration_molar > 0
        )

    async def _run_probe(
        self,
        recipe: SystemRecipe,
        inputs: BuildInputs,
        workdir: Path,
        *,
        on_line: StreamCallback | None,
    ) -> TleapRunResult:
        probe_dir = workdir / "probe"
        probe_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(workdir / "inputs", probe_dir / "inputs", dirs_exist_ok=True)
        return await self.tleap.execute(
            compile_probe_program(recipe, inputs),
            probe_dir,
            script_name="tleap.probe.in",
            timeout=self.options.timeout_seconds,
            on_line=on_line,
        )

    def _collect_artifacts(
        self,
        revision: BuildRevision,
        recipe: SystemRecipe,
        result: TleapRunResult,
        workdir: Path,
    ) -> None:
        invocation = result.tool_result.invocation
        base = recipe.output_basename
        candidates: list[tuple[Path, str]] = [
            (result.script_path, "tleap_script"),
            (workdir / f"{base}.prmtop", "prmtop"),
            (workdir / f"{base}.inpcrd", "inpcrd"),
            (workdir / f"{base}.pdb", "pdb"),
        ]
        if result.log_path is not None:
            candidates.append((result.log_path, "tleap_log"))

        for path, kind in candidates:
            if path.is_file():
                revision.artifacts.append(
                    Artifact.from_path(
                        path,
                        kind,  # type: ignore[arg-type]
                        project_root=self.project_root,
                        produced_by=invocation if kind != "tleap_script" else None,
                    )
                )

    def _verify(
        self,
        revision: BuildRevision,
        recipe: SystemRecipe,
        workdir: Path,
        structure_pdb: Path | None = None,
    ) -> None:
        base = recipe.output_basename
        prmtop = workdir / f"{base}.prmtop"
        inpcrd = workdir / f"{base}.inpcrd"
        report = validate_topology(prmtop, inpcrd, expect_box=recipe.periodic)
        revision.diagnostics.extend(report.diagnostics)

        if structure_pdb is not None and report.verified:
            revision.diagnostics.extend(
                reconcile_composition(self._expected_composition(structure_pdb), report)
            )

        if report.verified:
            for artifact in revision.artifacts:
                if artifact.kind in ("prmtop", "inpcrd"):
                    artifact.validated = True

        revision.metrics.atom_count = report.atom_count
        revision.metrics.residue_count = report.residue_count
        revision.metrics.water_count = report.water_count
        revision.metrics.final_charge = report.total_charge
        revision.metrics.box_dimensions = report.box_dimensions
        revision.metrics.box_angles = report.box_angles
        if report.ion_counts:
            revision.metrics.ions_added = report.ion_counts

    def _metrics(
        self, recipe: SystemRecipe, result: TleapRunResult, revision: BuildRevision
    ) -> BuildMetrics:
        metrics = revision.metrics
        summary = result.summary
        if metrics.solute_charge is None:
            metrics.solute_charge = summary.solute_charge
        if summary.solvation is not None:
            metrics.box_volume_angstrom3 = summary.solvation.volume_angstrom3
            if metrics.water_count is None:
                metrics.water_count = summary.solvation.residues_added
        if metrics.final_charge is None:
            metrics.final_charge = summary.final_charge
        return metrics


def _probe_diagnostics(probe: TleapRunResult) -> list[Diagnostic]:
    """Only surface probe failures; its warnings duplicate the real build's."""
    if probe.succeeded:
        return []
    return [
        Diagnostic(
            code="BUILD.PROBE_FAILED",
            severity="warning",
            title="The solvation probe pass failed",
            detail="The final build will continue, but without background salt.",
            source="build.service",
            hint="See tleap.probe.in and leap.log in the build's probe/ directory.",
        )
    ]
