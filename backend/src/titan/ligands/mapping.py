"""Mapping the residues in a structure onto ligand templates.

tleap matches a PDB residue to a template by **atom name**, not by element or
position. So a template whose atoms are called `O1P/O2P/O3P` will not match a
structure that calls them `OP1/OP2/OP3`, and tleap's complaint about it arrives
buried in a log after the force fields have loaded.

This module answers, before anything runs: for every copy of this residue in the
structure, do the atom names line up with the template?

The asymmetry between missing hydrogens and missing heavy atoms is deliberate.
tleap builds hydrogens from the template, so a crystallographic structure
lacking them is normal. A missing heavy atom is a hole in the model.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.domain.structure import ResidueKey
from titan.ligands.chemistry import element_of_name
from titan.ligands.mol2 import Mol2File

#: Residue names that are solvent, not ligands.
WATER_NAMES = {"HOH", "WAT", "H2O", "DOD", "TIP", "TP3", "SOL"}


class ResidueInstance(BaseModel):
    """One copy of a residue as it appears in the input structure."""

    key: ResidueKey
    name: str
    atom_names: list[str] = Field(default_factory=list)
    elements: list[str] = Field(default_factory=list)
    hetero: bool = True

    @property
    def heavy_atom_names(self) -> list[str]:
        return [
            name
            for name, element in zip(self.atom_names, self.elements)
            if element not in ("H", "D")
        ]

    @property
    def label(self) -> str:
        return f"{self.name} {self.key}"


class StructureScan(BaseModel):
    """Every non-polymer residue found in a structure, grouped by name."""

    path: Path
    instances: list[ResidueInstance] = Field(default_factory=list)
    polymer_residue_names: list[str] = Field(default_factory=list)
    chains: list[str] = Field(default_factory=list)

    def by_name(self) -> dict[str, list[ResidueInstance]]:
        grouped: dict[str, list[ResidueInstance]] = {}
        for instance in self.instances:
            grouped.setdefault(instance.name, []).append(instance)
        return grouped

    @property
    def hetero_names(self) -> list[str]:
        return sorted(self.by_name())

    def waters(self) -> list[ResidueInstance]:
        return [i for i in self.instances if i.name.upper() in WATER_NAMES]

    def non_water(self) -> list[ResidueInstance]:
        return [i for i in self.instances if i.name.upper() not in WATER_NAMES]


def scan_structure(path: Path | str) -> StructureScan:
    """List the non-polymer residues in a PDB or mmCIF file.

    Uses gemmi, which understands both formats and the difference between a
    polymer chain and the heteroatoms hanging off it.
    """
    import gemmi

    path = Path(path)
    structure = gemmi.read_structure(str(path))
    structure.setup_entities()

    scan = StructureScan(path=path)
    if not structure:
        return scan

    model = structure[0]
    polymer_names: set[str] = set()

    for chain in model:
        if chain.name not in scan.chains:
            scan.chains.append(chain.name)
        polymer = chain.get_polymer()
        polymer_seqids = {
            (residue.seqid.num, residue.seqid.icode) for residue in polymer
        }
        for residue in polymer:
            polymer_names.add(residue.name)

        for residue in chain:
            if (residue.seqid.num, residue.seqid.icode) in polymer_seqids:
                continue
            scan.instances.append(
                ResidueInstance(
                    key=ResidueKey(
                        model=1,
                        chain=chain.name,
                        seq=residue.seqid.num,
                        icode=residue.seqid.icode.strip(),
                    ),
                    name=residue.name.strip(),
                    atom_names=[atom.name.strip() for atom in residue],
                    elements=[_element_of(atom) for atom in residue],
                )
            )

    scan.polymer_residue_names = sorted(polymer_names)
    return scan


def _element_of(atom) -> str:
    name = atom.element.name if atom.element.name else ""
    return name or (element_of_name(atom.name) or "")


def check_mapping(
    template: Mol2File,
    instances: list[ResidueInstance],
    *,
    label: str | None = None,
) -> list[Diagnostic]:
    """Compare every instance of a residue against its template."""
    where = label or (template.residue_names[0] if template.residue_names else "ligand")
    diagnostics: list[Diagnostic] = []

    if not instances:
        return [
            Diagnostic(
                code="MAPPING.NO_INSTANCES",
                severity="warning",
                title=f"No residue named {where} appears in the structure",
                detail="The parameter set would be loaded but never used.",
                source="ligands.mapping",
                location=where,
            )
        ]

    template_names = set(template.atom_names)
    template_heavy = {
        atom.name for atom in template.atoms if not atom.is_hydrogen
    }

    unexpected: dict[str, list[str]] = {}
    missing_heavy: dict[str, list[str]] = {}
    missing_hydrogen_count = 0
    duplicate_instances: list[str] = []

    for instance in instances:
        names = instance.atom_names
        if len(names) != len(set(names)):
            duplicate_instances.append(instance.label)

        extra = [name for name in names if name not in template_names]
        if extra:
            unexpected.setdefault(",".join(sorted(set(extra))), []).append(instance.label)

        present = set(names)
        absent_heavy = sorted(template_heavy - present)
        if absent_heavy:
            missing_heavy.setdefault(",".join(absent_heavy), []).append(instance.label)

        absent_hydrogen = {
            atom.name for atom in template.atoms if atom.is_hydrogen
        } - present
        missing_hydrogen_count += len(absent_hydrogen)

    if unexpected:
        details = "\n".join(
            f"{atoms} — in {len(where_list)} copies, e.g. {where_list[0]}"
            for atoms, where_list in list(unexpected.items())[:6]
        )
        diagnostics.append(
            Diagnostic(
                code="MAPPING.UNKNOWN_ATOMS",
                severity="error",
                title=f"{where}: the structure has atoms the template does not define",
                detail=(
                    "tleap matches by atom name. These atoms would be left untyped and "
                    "the build would fail.\n\n" + details
                ),
                source="ligands.mapping",
                location=where,
                hint=(
                    "Usually an atom naming convention mismatch (O1P vs OP1). Rename in "
                    "the structure, or regenerate the template from this structure."
                ),
            )
        )

    if missing_heavy:
        details = "\n".join(
            f"{atoms} — missing in {len(where_list)} copies, e.g. {where_list[0]}"
            for atoms, where_list in list(missing_heavy.items())[:6]
        )
        diagnostics.append(
            Diagnostic(
                code="MAPPING.MISSING_HEAVY_ATOMS",
                severity="error",
                title=f"{where}: heavy atoms defined in the template are absent",
                detail=(
                    "tleap builds missing hydrogens from the template, but not missing "
                    "heavy atoms — it would place them at arbitrary internal "
                    "coordinates.\n\n" + details
                ),
                source="ligands.mapping",
                location=where,
                hint="Model the missing atoms, or use a template for the truncated species.",
            )
        )

    if missing_hydrogen_count:
        diagnostics.append(
            Diagnostic(
                code="MAPPING.HYDROGENS_TO_BUILD",
                severity="info",
                title=(
                    f"{where}: tleap will build {missing_hydrogen_count} hydrogens "
                    f"across {len(instances)} copies"
                ),
                detail=(
                    "Normal for a crystallographic structure. Their positions come from "
                    "the template geometry and are refined by minimisation."
                ),
                source="ligands.mapping",
                location=where,
            )
        )

    if duplicate_instances:
        diagnostics.append(
            Diagnostic(
                code="MAPPING.DUPLICATE_ATOM_NAMES",
                severity="error",
                title=f"{where}: repeated atom names within a residue copy",
                detail="Affected: " + ", ".join(duplicate_instances[:10]),
                source="ligands.mapping",
                location=where,
            )
        )

    return diagnostics


def check_residue_name_collisions(
    templates: dict[str, Mol2File],
) -> list[Diagnostic]:
    """Two different parameter sets claiming the same residue name.

    The classic case is two ligands both exported as `LIG`. Whichever loads last
    wins in tleap, silently, and one ligand is built with the other's chemistry.
    """
    by_residue: dict[str, list[str]] = {}
    for set_id, template in templates.items():
        names = template.residue_names or [template.molecule_name]
        for name in names:
            by_residue.setdefault(name, []).append(set_id)

    diagnostics: list[Diagnostic] = []
    for residue_name, owners in sorted(by_residue.items()):
        if len(owners) > 1:
            diagnostics.append(
                Diagnostic(
                    code="MAPPING.RESIDUE_NAME_COLLISION",
                    severity="error",
                    title=f"{len(owners)} parameter sets all claim residue name {residue_name!r}",
                    detail=(
                        "tleap keeps only the last definition. Every copy of the residue "
                        "would be built from it, whichever ligand it actually "
                        "describes.\n\nClaimed by: " + ", ".join(owners)
                    ),
                    source="ligands.mapping",
                    location=residue_name,
                    hint="Give each species a distinct residue name and rename it consistently.",
                )
            )
    return diagnostics
