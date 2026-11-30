"""End-to-end smoke run: PDB in, verified topology out.

Run it directly:

    PYTHONPATH=backend/src python tests/smoke_build.py
"""

from __future__ import annotations

import asyncio
import shutil
import sys
from pathlib import Path

from titan.application import BuildSystemService
from titan.domain.system import (
    ForceFieldSelection,
    IonizationSpec,
    SolvationSpec,
    SystemRecipe,
)
from titan.environment import discover
from titan.tleap import BuildInputs

PROJECT = Path("/tmp/as-test/proj")
FIXTURE = Path(__file__).parent / "fixtures" / "charged_peptide.pdb"


async def main() -> int:
    installations = [i for i in discover() if i.usable]
    if not installations:
        print("No usable MD toolkit installation found.")
        return 1
    installation = installations[0]
    print(f"Using {installation.display_name}\n")

    project = PROJECT
    (project / "inputs").mkdir(parents=True, exist_ok=True)
    if FIXTURE.is_file():
        shutil.copy2(FIXTURE, project / "inputs" / "peptide.pdb")
    if not (project / "inputs" / "peptide.pdb").is_file():
        print(f"Missing fixture: {FIXTURE}")
        return 1
    shutil.rmtree(project / "builds", ignore_errors=True)

    recipe = SystemRecipe(
        structure_revision_id="structure-0001",
        force_fields=ForceFieldSelection(
            protein="leaprc.protein.ff19SB",
            water="leaprc.water.opc",
            small_molecule=None,
        ),
        solvation=SolvationSpec(shape="truncated_octahedron", clearance_angstrom=10.0),
        ionization=IonizationSpec(
            neutralize=True,
            cation="Na+",
            anion="Cl-",
            salt_concentration_molar=0.15,
        ),
    )

    service = BuildSystemService(installation, project)
    build = await service.build(
        recipe,
        BuildInputs(structure_pdb="inputs/peptide.pdb"),
        build_id="build-0001",
    )

    print(f"status           : {build.status}  ({build.duration_seconds}s)")
    m = build.metrics
    print(f"atoms / residues : {m.atom_count} / {m.residue_count}")
    print(f"waters           : {m.water_count}")
    print(f"ions             : {m.ions_added}")
    print(f"solute charge    : {m.solute_charge}")
    print(f"final charge     : {m.final_charge}")
    print(f"box volume       : {m.box_volume_angstrom3} A^3")
    print(f"box dimensions   : {m.box_dimensions}")
    print(f"box angles       : {m.box_angles}")

    print("\nartifacts:")
    for artifact in build.artifacts:
        flag = "verified" if artifact.validated else "-"
        print(f"  {artifact.kind:14s} {artifact.path.name:22s} {artifact.size_bytes:>10,} B  {flag}")

    print("\ndiagnostics:")
    for diagnostic in build.diagnostics:
        print(f"  [{diagnostic.severity:8s}] {diagnostic.code:28s} {diagnostic.title}")

    return 0 if build.succeeded else 2


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
