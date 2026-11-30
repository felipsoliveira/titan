"""Compiling a `SystemRecipe` into a `TleapProgram`.

This is the only place that knows tLEAP idioms. The recipe stays declarative;
everything about command choice and ordering lives here, in one testable
function.

Salt concentration deserves a note. tLEAP cannot convert mol/L into a number of
ion pairs, because the count depends on how many waters the box ends up holding
— which is only known *after* solvation. The usual workaround is what the user
does by hand: run tleap, read the water count from the log, edit the script, run
it again. TITAN automates exactly that as a two-pass build: a probe
program that stops after solvation, then the final program with a resolved
count.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from titan.domain.system import SystemRecipe
from titan.tleap.ir import (
    AddIons,
    Bond,
    Charge,
    Check,
    LoadAmberParams,
    LoadMol2,
    LoadPdb,
    Phase,
    Quit,
    SaveAmberParm,
    SavePdb,
    SetDefault,
    Solvate,
    SourceLeaprc,
    TleapProgram,
)

UNIT = "mol"
"""Name of the main tLEAP unit. Fixed so masks and logs are predictable."""


class LigandInput(BaseModel):
    """A parameterised species to load before the structure."""

    residue_name: str
    mol2_path: str
    frcmod_path: str
    label: str = ""


class ExplicitBond(BaseModel):
    """A bond tleap will not infer on its own, e.g. a disulfide."""

    atom_a: str
    atom_b: str
    reason: str = ""


class BuildInputs(BaseModel):
    """Filesystem-level inputs, all relative to the build working directory."""

    structure_pdb: str
    ligands: list[LigandInput] = Field(default_factory=list)
    explicit_bonds: list[ExplicitBond] = Field(default_factory=list)
    resolved_salt_pairs: int | None = Field(
        default=None,
        description="Ion pairs computed from the probe pass; None means not resolved yet",
    )
    probe_water_count: int | None = None


def compile_program(recipe: SystemRecipe, inputs: BuildInputs) -> TleapProgram:
    """Build the final program that produces topology and coordinates."""
    program = _base_program(recipe, inputs, title="TITAN system build")

    if recipe.periodic:
        _emit_solvation(program, recipe)
        _emit_ions(program, recipe, inputs)

    if recipe.set_pb_radii:
        program.add(
            SetDefault(
                variable="PBRadii",
                value=recipe.set_pb_radii,
                phase_override=Phase.FINALIZE,
                origin=(
                    f"Implicit-solvent radii set to {recipe.set_pb_radii}; must be set "
                    "before saveAmberParm to be written into the topology."
                ),
            )
        )

    program.add(
        Check(
            variable=UNIT,
            phase_override=Phase.POST_CHECK,
            origin="Final consistency check on the assembled system.",
        )
    )
    program.add(
        Charge(
            variable=UNIT,
            phase_override=Phase.POST_CHECK,
            origin="Reports the net charge actually achieved, to compare against the target.",
        )
    )

    base = recipe.output_basename
    program.add(
        SaveAmberParm(
            variable=UNIT,
            prmtop=f"{base}.prmtop",
            inpcrd=f"{base}.inpcrd",
            origin="Topology and coordinates consumed by sander/pmemd.",
        )
    )
    program.add(
        SavePdb(
            variable=UNIT,
            path=f"{base}.pdb",
            origin="Human-readable snapshot of exactly what was built.",
        )
    )
    program.add(Quit())
    return program


def compile_probe_program(recipe: SystemRecipe, inputs: BuildInputs) -> TleapProgram:
    """Build the probe program: solvate, report, stop.

    It writes no topology. Its only purpose is to make tleap tell us how many
    waters the box holds so the salt count can be computed from a real number
    instead of an estimate.
    """
    program = _base_program(recipe, inputs, title="TITAN solvation probe")
    program.header_notes.append(
        "Probe pass: solvates the system to measure the water count and box "
        "volume, then exits. No topology is written."
    )
    if recipe.periodic:
        _emit_solvation(program, recipe)
        _emit_neutralisation(program, recipe)
        program.add(
            Charge(
                variable=UNIT,
                phase_override=Phase.POST_CHECK,
                origin="Net charge after neutralisation, before background salt.",
            )
        )
    program.add(Quit())
    return program


# ----------------------------------------------------------------- internals


def _base_program(recipe: SystemRecipe, inputs: BuildInputs, *, title: str) -> TleapProgram:
    program = TleapProgram(title=title)
    program.header_notes.append(
        f"Force field: {recipe.force_fields.protein_label} | "
        f"water: {recipe.force_fields.water_key} | "
        f"box: {recipe.solvation.shape if recipe.periodic else 'vacuum'}"
    )

    for leaprc in recipe.force_fields.ordered_leaprc():
        program.add(
            SourceLeaprc(leaprc=leaprc, origin=_leaprc_origin(leaprc, recipe))
        )

    for frcmod in recipe.force_fields.extra_frcmod:
        program.add(
            LoadAmberParams(
                path=frcmod,
                origin="Extra parameter set requested in the recipe.",
            )
        )

    for ligand in inputs.ligands:
        label = ligand.label or ligand.residue_name
        program.add(
            LoadAmberParams(
                path=ligand.frcmod_path,
                origin=f"Missing parameters for {label}, generated by parmchk2.",
            )
        )
        program.add(
            LoadMol2(
                variable=ligand.residue_name,
                path=ligand.mol2_path,
                origin=f"{label}: atom types and charges from antechamber.",
            )
        )

    program.add(
        LoadPdb(
            variable=UNIT,
            path=inputs.structure_pdb,
            origin="Structure with every residue-level decision already applied.",
        )
    )

    for bond in inputs.explicit_bonds:
        program.add(
            Bond(
                atom_a=bond.atom_a,
                atom_b=bond.atom_b,
                origin=bond.reason or "Explicit bond requested by the user.",
            )
        )

    program.add(
        Check(
            variable=UNIT,
            origin="Catches missing parameters and close contacts before solvation, "
            "when the log is still small enough to read.",
        )
    )
    program.add(
        Charge(
            variable=UNIT,
            origin="Solute net charge; the number the ion counts are derived from.",
        )
    )
    return program


def _leaprc_origin(leaprc: str, recipe: SystemRecipe) -> str:
    fields = recipe.force_fields
    if leaprc == fields.protein:
        return "Protein force field."
    if leaprc == fields.water:
        return "Water model, plus the matching monovalent and divalent ion sets."
    if leaprc == fields.small_molecule:
        return "General force field for non-standard residues and ligands."
    if leaprc == fields.dna:
        return "DNA force field."
    if leaprc == fields.rna:
        return "RNA force field."
    if leaprc == fields.lipid:
        return "Lipid force field."
    if leaprc == fields.carbohydrate:
        return "Carbohydrate force field."
    return "Additional force field requested in the recipe."


def _emit_solvation(program: TleapProgram, recipe: SystemRecipe) -> None:
    box = recipe.solvation.resolved_box(recipe.force_fields.water_key)
    shape_label = (
        "truncated octahedron" if recipe.solvation.shape == "truncated_octahedron" else "cube"
    )
    program.add(
        Solvate(
            variable=UNIT,
            shape=recipe.solvation.shape,  # type: ignore[arg-type]
            solvent_box=box,
            clearance=recipe.solvation.clearance_angstrom,
            closeness=recipe.solvation.closeness,
            iso=recipe.solvation.iso,
            origin=(
                f"{shape_label} of {box} with {recipe.solvation.clearance_angstrom:g} Å "
                "between the solute and the box edge."
            ),
        )
    )


def _emit_neutralisation(program: TleapProgram, recipe: SystemRecipe) -> None:
    ionization = recipe.ionization
    if not ionization.neutralize:
        return
    method = "addIonsRand" if ionization.placement == "random" else "addIons"
    # A count of 0 asks tleap to compute the number needed. tleap rejects a
    # second ion in the same command when the count is 0, so both signs are
    # emitted as separate commands and tleap adds only the one that is needed.
    program.add(
        AddIons(
            variable=UNIT,
            ion=ionization.cation,
            count=0,
            method=method,  # type: ignore[arg-type]
            origin=(
                f"Neutralisation: tleap adds as many {ionization.cation} as the solute "
                "charge requires. It is a no-op if the charge is already non-negative."
            ),
        )
    )
    program.add(
        AddIons(
            variable=UNIT,
            ion=ionization.anion,
            count=0,
            method=method,  # type: ignore[arg-type]
            origin=(
                f"Neutralisation of a positively charged solute with {ionization.anion}. "
                "One of these two commands always adds nothing."
            ),
        )
    )


def _emit_ions(program: TleapProgram, recipe: SystemRecipe, inputs: BuildInputs) -> None:
    _emit_neutralisation(program, recipe)

    ionization = recipe.ionization
    pairs = inputs.resolved_salt_pairs
    if ionization.salt_concentration_molar <= 0 or not pairs:
        return

    water_note = (
        f"{inputs.probe_water_count} waters measured in the probe pass"
        if inputs.probe_water_count
        else "water count from the probe pass"
    )
    program.add(
        AddIons(
            variable=UNIT,
            ion=ionization.cation,
            count=pairs,
            second_ion=ionization.anion,
            second_count=pairs,
            method="addIonsRand" if ionization.placement == "random" else "addIons",
            origin=(
                f"Background salt at {ionization.salt_concentration_molar:g} mol/L: "
                f"{pairs} pairs, from {water_note} "
                f"(n = C x N_water / {ionization.water_molarity:g})."
            ),
        )
    )


def program_paths(inputs: BuildInputs) -> list[Path]:
    """Every project file the program will try to read."""
    paths = [Path(inputs.structure_pdb)]
    for ligand in inputs.ligands:
        paths.append(Path(ligand.mol2_path))
        paths.append(Path(ligand.frcmod_path))
    return paths
