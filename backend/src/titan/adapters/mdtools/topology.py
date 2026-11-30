"""Independent validation of the topology tleap produced.

tleap reporting success is not proof that the topology is usable. This module
re-reads the files with ParmEd — a completely separate implementation — and
checks the things that actually break a simulation: parseable topology,
matching atom counts between prmtop and coordinates, box information present
when the system is periodic, no zero-mass or untyped atoms.

ParmEd is an optional dependency. When it is unavailable the build still
succeeds, but it is reported as unverified rather than silently trusted.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic


class TopologyReport(BaseModel):
    """What an independent reader found in the built topology."""

    readable: bool = False
    verified: bool = Field(
        default=False, description="False when ParmEd is not installed: unchecked, not invalid"
    )
    atom_count: int | None = None
    residue_count: int | None = None
    water_count: int | None = None
    ion_counts: dict[str, int] = Field(default_factory=dict)
    residue_counts: dict[str, int] = Field(
        default_factory=dict, description="Every residue name in the topology, counted"
    )
    total_charge: float | None = None
    has_box: bool = False
    box_dimensions: tuple[float, float, float] | None = None
    box_angles: tuple[float, float, float] | None = None
    coordinate_atom_count: int | None = None
    diagnostics: list[Diagnostic] = Field(default_factory=list)


#: Residue names treated as solvent when counting waters.
_WATER_RESIDUES = {"WAT", "HOH", "TIP3", "TP3", "OPC", "SPC", "T4E", "O3P"}

#: Common monatomic ion residue names in MD toolkit libraries.
_ION_RESIDUES = {
    "Na+", "Cl-", "K+", "Mg2+", "MG", "Ca2+", "Zn2+", "ZN", "Br-", "F-", "I-",
    "Li+", "Rb+", "Cs+", "NA", "CL", "K",
}


def validate_topology(
    prmtop: Path,
    inpcrd: Path | None = None,
    *,
    expect_box: bool = True,
) -> TopologyReport:
    """Read and sanity-check a prmtop/inpcrd pair."""
    report = TopologyReport()

    for label, path in (("topology", prmtop), ("coordinates", inpcrd)):
        if path is None:
            continue
        if not Path(path).is_file():
            report.diagnostics.append(
                Diagnostic(
                    code="TOPOLOGY.MISSING_FILE",
                    severity="critical",
                    title=f"tleap did not write the {label} file",
                    detail=f"{path} does not exist.",
                    source="topology.validation",
                    location=str(path),
                    hint="tleap can exit successfully after failing to save; check leap.log.",
                )
            )
            return report
        if Path(path).stat().st_size == 0:
            report.diagnostics.append(
                Diagnostic(
                    code="TOPOLOGY.EMPTY_FILE",
                    severity="critical",
                    title=f"The {label} file is empty",
                    detail=f"{path} has zero bytes.",
                    source="topology.validation",
                    location=str(path),
                )
            )
            return report

    try:
        import parmed
    except ImportError as exc:
        report.readable = True
        report.diagnostics.append(
            Diagnostic(
                code="TOPOLOGY.UNVERIFIED",
                severity="warning",
                title="Topology not independently verified",
                detail=(
                    f"ParmEd could not be imported ({type(exc).__name__}: {exc}), so only "
                    "file existence could be checked."
                ),
                source="topology.validation",
                hint=(
                    "Install the 'validation' extra. If ParmEd is installed, a foreign "
                    "PYTHONPATH is probably shadowing it."
                ),
            )
        )
        return report

    try:
        structure = parmed.load_file(str(prmtop), xyz=str(inpcrd) if inpcrd else None)
    except Exception as exc:  # ParmEd raises a wide range of exceptions
        report.diagnostics.append(
            Diagnostic(
                code="TOPOLOGY.UNREADABLE",
                severity="critical",
                title="The topology could not be parsed",
                detail=f"{type(exc).__name__}: {exc}",
                source="topology.validation",
                location=str(prmtop),
                hint="The file is truncated or was written by an incompatible tleap version.",
            )
        )
        return report

    report.readable = True
    report.verified = True
    report.atom_count = len(structure.atoms)
    report.residue_count = len(structure.residues)

    waters = 0
    ions: dict[str, int] = {}
    counts: dict[str, int] = {}
    for residue in structure.residues:
        name = residue.name
        counts[name] = counts.get(name, 0) + 1
        if name in _WATER_RESIDUES:
            waters += 1
        elif name in _ION_RESIDUES and len(residue.atoms) == 1:
            ions[name] = ions.get(name, 0) + 1
    report.water_count = waters
    report.ion_counts = ions
    report.residue_counts = counts

    report.total_charge = round(sum(atom.charge for atom in structure.atoms), 6)

    if structure.box is not None:
        report.has_box = True
        box = list(structure.box)
        report.box_dimensions = (box[0], box[1], box[2])
        report.box_angles = (box[3], box[4], box[5])

    report.diagnostics.extend(_check(report, structure, expect_box=expect_box))
    return report


def reconcile_composition(
    expected: dict[str, int], report: TopologyReport
) -> list[Diagnostic]:
    """Compare the residues that went in with the residues that came out.

    This exists because of a failure observed on a real structure. Four K⁺ ions,
    one per chain of a tetramer, all carried residue number 704 — they differed
    only by chain ID. tleap's PDB reader merged them into a single residue of
    four identically named atoms, kept the first and discarded the rest:

        Atom names in each residue should be unique.
             (Same-name atoms are handled by using the first
              occurrence and by ignoring the rest.

    That is a *warning*. tleap exited 0, wrote a topology, and the system was
    short three potassium ions and three charge units. The same structure
    renumbered globally builds all four.

    No amount of reading tleap's log reliably catches this class of loss.
    Counting what went in and what came out does.
    """
    diagnostics: list[Diagnostic] = []
    if not report.residue_counts:
        return diagnostics

    for name, wanted in sorted(expected.items()):
        if name in _WATER_RESIDUES:
            continue  # solvation legitimately changes the water count
        built = report.residue_counts.get(name, 0)
        if built >= wanted:
            continue
        lost = wanted - built
        diagnostics.append(
            Diagnostic(
                code="TOPOLOGY.RESIDUES_LOST",
                severity="critical",
                title=f"{lost} of {wanted} {name} residues are missing from the topology",
                detail=(
                    f"The input structure contains {wanted} copies of {name}; the built "
                    f"topology contains {built}.\n\n"
                    "tleap discards atoms it considers duplicates without failing. The "
                    "usual cause is several copies of a residue sharing a residue number "
                    "and differing only by chain ID, which tleap's PDB reader merges into "
                    "one residue."
                ),
                source="topology.validation",
                location=name,
                hint=(
                    f"Renumber the {name} residues so that every copy has a distinct "
                    "residue number, then rebuild."
                ),
            )
        )

    return diagnostics


def _check(report: TopologyReport, structure, *, expect_box: bool) -> list[Diagnostic]:
    diagnostics: list[Diagnostic] = []

    if expect_box and not report.has_box:
        diagnostics.append(
            Diagnostic(
                code="TOPOLOGY.NO_BOX",
                severity="error",
                title="The topology carries no box information",
                detail=(
                    "The recipe asked for a solvated, periodic system, but the topology has "
                    "no unit cell. Constant-pressure MD would fail immediately."
                ),
                source="topology.validation",
                hint="Check that solvation ran before saveAmberParm.",
            )
        )

    if report.total_charge is not None and abs(report.total_charge) > 1e-3:
        diagnostics.append(
            Diagnostic(
                code="TOPOLOGY.NET_CHARGE",
                severity="warning",
                title=f"Topology net charge is {report.total_charge:+.4f}",
                detail="Read back from the prmtop, independently of what tleap reported.",
                source="topology.validation",
            )
        )

    if structure.coordinates is not None:
        report.coordinate_atom_count = len(structure.coordinates)
        if report.coordinate_atom_count != report.atom_count:
            diagnostics.append(
                Diagnostic(
                    code="TOPOLOGY.ATOM_COUNT_MISMATCH",
                    severity="critical",
                    title="Topology and coordinates describe different systems",
                    detail=(
                        f"prmtop has {report.atom_count} atoms, "
                        f"the coordinate file has {report.coordinate_atom_count}."
                    ),
                    source="topology.validation",
                    hint="The two files came from different builds; rebuild the system.",
                )
            )

    # Extra points (TIP4P/OPC lone pairs) are massless by construction and
    # carry atomic number 0. Only real elements with no mass are a defect.
    massless = [a for a in structure.atoms if a.mass <= 0 and a.atomic_number > 0]
    if massless:
        diagnostics.append(
            Diagnostic(
                code="TOPOLOGY.ZERO_MASS_ATOM",
                severity="error",
                title=f"{len(massless)} atoms have zero mass",
                detail=", ".join(f"{a.residue.name}:{a.name}" for a in massless[:10]),
                source="topology.validation",
                hint="A real element with no mass means the atom was typed incorrectly.",
            )
        )

    return diagnostics
