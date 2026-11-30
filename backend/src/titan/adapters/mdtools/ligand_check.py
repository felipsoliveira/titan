"""Validating one ligand in isolation, with a real tleap run.

File-level checks catch what is written in the files. This catches what tleap
thinks of them — which is not the same thing, because tleap resolves atom types
against the loaded force field and only then discovers that a bond, angle or
torsion has no parameters.

The ligand is built alone, in its own directory, with nothing but GAFF and its
own frcmod. If it cannot produce a topology by itself it will not produce one
inside a protein either, and finding that out here costs a second instead of a
failed solvation.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from titan.adapters.mdtools.tleap import TleapAdapter
from titan.adapters.mdtools.topology import validate_topology
from titan.diagnostics import Diagnostic
from titan.tleap.ir import (
    Charge,
    Check,
    LoadAmberParams,
    LoadMol2,
    Quit,
    SaveAmberParm,
    SourceLeaprc,
    TleapProgram,
)


#: Diagnostics that are meaningful for a solvated system and meaningless here.
#: A ligand built on its own is *expected* to carry its formal charge — nobody
#: neutralises a lone ADP³⁻ — so the neutrality findings would be pure noise.
#: The charge is still checked, against the declared value, in `check()`.
_IRRELEVANT_IN_ISOLATION = frozenset(
    {
        "LEAP.RESIDUAL_CHARGE",
        "LEAP.UNIT_NOT_NEUTRAL",
        "TOPOLOGY.NET_CHARGE",
        "LEAP.NOTE",
    }
)


class LigandCheckResult(BaseModel):
    """Outcome of building one ligand on its own."""

    residue_name: str
    built: bool = False
    atom_count: int | None = None
    charge_from_tleap: float | None = None
    charge_from_topology: float | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)
    workdir: Path | None = None

    @property
    def ok(self) -> bool:
        return self.built and not any(d.blocking for d in self.diagnostics)


class LigandChecker:
    """Runs an isolated tleap build for a single parameter set."""

    def __init__(self, tleap: TleapAdapter) -> None:
        self.tleap = tleap

    async def check(
        self,
        *,
        residue_name: str,
        mol2_path: Path,
        frcmod_path: Path | None,
        workdir: Path,
        small_molecule_leaprc: str = "leaprc.gaff2",
        expected_charge: int | None = None,
        timeout: float = 300.0,
    ) -> LigandCheckResult:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        result = LigandCheckResult(residue_name=residue_name, workdir=workdir)

        import shutil

        local_mol2 = workdir / Path(mol2_path).name
        shutil.copy2(mol2_path, local_mol2)
        local_frcmod = None
        if frcmod_path is not None:
            local_frcmod = workdir / Path(frcmod_path).name
            shutil.copy2(frcmod_path, local_frcmod)

        # tleap unit names cannot start with a digit or contain punctuation, and
        # a residue name like "1AB" is legal in a PDB. Use a safe alias.
        unit = "lig"
        program = TleapProgram(title=f"TITAN ligand check: {residue_name}")
        program.header_notes.append(
            "Builds this ligand alone to find missing parameters before it is combined "
            "with a protein."
        )
        program.add(
            SourceLeaprc(
                leaprc=small_molecule_leaprc,
                origin="General force field the ligand's atom types belong to.",
            )
        )
        if local_frcmod is not None:
            program.add(
                LoadAmberParams(
                    path=local_frcmod.name,
                    origin="Parameters parmchk2 generated for this species.",
                )
            )
        program.add(
            LoadMol2(
                variable=unit,
                path=local_mol2.name,
                origin="Atom types and partial charges.",
            )
        )
        program.add(Check(variable=unit, origin="Reports missing bond, angle and torsion terms."))
        program.add(Charge(variable=unit, origin="Net charge as tleap computes it."))
        program.add(
            SaveAmberParm(
                variable=unit,
                prmtop="ligand.prmtop",
                inpcrd="ligand.inpcrd",
                origin="Proves the ligand can produce a topology on its own.",
            )
        )
        program.add(Quit())

        run = await self.tleap.execute(
            program, workdir, script_name="tleap.ligand.in", timeout=timeout
        )
        result.diagnostics.extend(run.diagnostics)
        result.charge_from_tleap = run.summary.final_charge

        prmtop = workdir / "ligand.prmtop"
        inpcrd = workdir / "ligand.inpcrd"
        if prmtop.is_file() and prmtop.stat().st_size > 0:
            report = validate_topology(prmtop, inpcrd, expect_box=False)
            result.diagnostics.extend(report.diagnostics)
            result.built = report.readable
            result.atom_count = report.atom_count
            result.charge_from_topology = report.total_charge
        else:
            result.diagnostics.append(
                Diagnostic(
                    code="LIGAND.BUILD_FAILED",
                    severity="critical",
                    title=f"{residue_name} cannot be built on its own",
                    detail=(
                        "tleap produced no topology for the ligand in isolation. It will "
                        "not build inside the protein either."
                    ),
                    source="ligands.check",
                    location=residue_name,
                    hint=f"See {workdir / 'leap.log'} for the parameters it could not find.",
                )
            )

        result.diagnostics = [
            d for d in result.diagnostics if d.code not in _IRRELEVANT_IN_ISOLATION
        ]

        if result.built and result.charge_from_topology is not None:
            result.diagnostics.append(
                Diagnostic(
                    code="LIGAND.BUILT_ALONE",
                    severity="info",
                    title=(
                        f"{residue_name} builds on its own: {result.atom_count} atoms, "
                        f"charge {result.charge_from_topology:+.3f}"
                    ),
                    detail=(
                        "Every bond, angle and torsion term it needs is available. A "
                        "charged ligand is expected to be charged here; neutralisation "
                        "happens when the full system is assembled."
                    ),
                    source="ligands.check",
                    location=residue_name,
                )
            )

        if expected_charge is not None and result.charge_from_topology is not None:
            if round(result.charge_from_topology) != expected_charge:
                result.diagnostics.append(
                    Diagnostic(
                        code="LIGAND.BUILT_CHARGE_MISMATCH",
                        severity="error",
                        title=(
                            f"{residue_name} builds with charge "
                            f"{result.charge_from_topology:+.3f}, not the declared "
                            f"{expected_charge:+d}"
                        ),
                        detail="Read back from the ligand-only topology.",
                        source="ligands.check",
                        location=residue_name,
                    )
                )

        return result
