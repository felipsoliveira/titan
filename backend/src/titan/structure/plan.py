"""Applying a reviewed plan to produce a prepared structure.

The plan is the reviewable artefact: a list of typed operations that can be
printed, edited and rejected before anything is written. Applying it produces a
new snapshot plus a mapping back to the original identity of every residue.

The mapping is not a convenience. Once residues are renumbered, nothing else in
the project can relate a prepared residue to the one the user selected in the
viewer, or to the numbering in the paper they are working from. It also carries
the **tleap sequential index**, because `bond mol.123.SG` in a tleap script
addresses the 123rd residue of the unit — not residue 123 of the PDB. Emitting
disulfides against PDB numbering silently bonds the wrong atoms.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.structure.identity import ResidueUID
from titan.structure.operations import (
    AddMissingAtom,
    AnyOperation,
    AssignHistidineState,
    CreateDisulfideBond,
    PreserveIon,
    RemoveResidue,
    RenameResidue,
    RenumberResidue,
    SelectAlternateLocation,
    SetTerminus,
)
from titan.structure.snapshot import Atom, Residue, StructureSnapshot

#: The thiol hydrogen must go when a cysteine joins a disulfide.
_THIOL_HYDROGENS = {"HG", "HG1", "HSG"}


class ResidueMappingEntry(BaseModel):
    """One residue, before and after."""

    original_chain: str
    original_resseq: int
    original_icode: str = ""
    original_resname: str
    original_occurrence: int = 1

    prepared_chain: str
    prepared_resseq: int
    prepared_icode: str = ""
    prepared_resname: str
    #: The canonical class the Inspector assigned, carried forward so nothing
    #: downstream has to classify a residue again from its name. The trajectory
    #: module reads this; re-deriving it there would be a second definition of
    #: what counts as water, and the two would drift.
    residue_class: str = "unknown"
    #: The component role decided where it was knowable — before `tleap`
    #: flattened the file. Carried, never rediscovered downstream.
    component_role: str = "unknown_nonpolymer"
    classification_source: str = "unresolved"
    tleap_index: int = Field(
        description="1-based position in the unit, which is how tleap masks address it"
    )
    operations: list[str] = Field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.operations)

    @property
    def original_uid_key(self) -> str:
        """The canonical identity this entry came from.

        Defined here so the selection resolver and the scene projection cannot
        drift apart: both join on it, and a mismatch would silently produce an
        empty selection rather than an error.
        """
        icode = self.original_icode.strip()
        return (
            f"1/{self.original_chain}/{self.original_resseq}{icode}"
            f"#{self.original_occurrence}"
        )

    @property
    def prepared_uid_key(self) -> str:
        """The identity this residue has *after* preparation.

        Distinct from `original_uid_key` precisely for the residues that were
        renumbered — the non-polymer ones. Joining a prepared structure on the
        original key silently matches only the polymer, which is the same class
        of identity error the rest of the project exists to prevent.
        """
        icode = self.prepared_icode.strip()
        return f"1/{self.prepared_chain}/{self.prepared_resseq}{icode}#1"


class PreparationMapping(BaseModel):
    """The complete before/after record."""

    source: Path
    prepared: Path | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    entries: list[ResidueMappingEntry] = Field(default_factory=list)
    removed: list[ResidueMappingEntry] = Field(default_factory=list)
    discarded_atoms: int = 0

    def by_original(self) -> dict[tuple[str, int, str, int], ResidueMappingEntry]:
        return {
            (e.original_chain, e.original_resseq, e.original_icode, e.original_occurrence): e
            for e in self.entries
        }

    def tleap_index_of(self, uid: ResidueUID) -> int | None:
        key = (uid.chain, uid.resseq, uid.icode, uid.occurrence)
        entry = self.by_original().get(key)
        return entry.tleap_index if entry else None

    @property
    def changed_entries(self) -> list[ResidueMappingEntry]:
        return [e for e in self.entries if e.changed]

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path


class PreparationPlan(BaseModel):
    """Operations proposed for one structure, reviewable before application."""

    source: Path
    operations: list[AnyOperation] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    # ------------------------------------------------------------- review

    @property
    def accepted(self) -> list[AnyOperation]:
        return [op for op in self.operations if op.accepted]

    @property
    def pending(self) -> list[AnyOperation]:
        return [op for op in self.operations if not op.accepted]

    def accept_all(self, note: str = "accepted wholesale") -> "PreparationPlan":
        """Confirm every suggestion. Used by the `--auto-*` policy flags."""
        self.operations = [
            op.model_copy(update={"origin": "policy"}) if not op.accepted else op
            for op in self.operations
        ]
        self.notes.append(note)
        return self

    def accept(self, predicate) -> "PreparationPlan":
        """Confirm the operations matching `predicate`."""
        self.operations = [
            op.model_copy(update={"origin": "accepted_suggestion"})
            if (not op.accepted and predicate(op))
            else op
            for op in self.operations
        ]
        return self

    def drop(self, predicate) -> "PreparationPlan":
        self.operations = [op for op in self.operations if not predicate(op)]
        return self

    def of_type(self, *types) -> list[AnyOperation]:
        return [op for op in self.operations if isinstance(op, types)]

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for op in self.operations:
            counts[op.op] = counts.get(op.op, 0) + 1
        return counts

    def describe(self) -> list[str]:
        return [op.describe() for op in self.operations]

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2))
        return path

    @classmethod
    def load(cls, path: Path) -> "PreparationPlan":
        return cls.model_validate_json(Path(path).read_text())


class PreparedStructure(BaseModel):
    """The result of applying a plan."""

    snapshot: StructureSnapshot
    mapping: PreparationMapping
    disulfides: list[tuple[ResidueUID, ResidueUID]] = Field(default_factory=list)
    preserved_ions: list[ResidueUID] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    def disulfide_masks(self) -> list[tuple[str, str]]:
        """tleap atom masks for the bridges, using the unit's own numbering."""
        masks: list[tuple[str, str]] = []
        for first, second in self.disulfides:
            a = self.mapping.tleap_index_of(first)
            b = self.mapping.tleap_index_of(second)
            if a is None or b is None:
                continue
            masks.append((f"mol.{a}.SG", f"mol.{b}.SG"))
        return masks


def apply_plan(
    snapshot: StructureSnapshot, plan: PreparationPlan, *, only_accepted: bool = True
) -> PreparedStructure:
    """Apply a plan, producing a new structure and its mapping.

    Order is fixed and matters: removals, then alternate-location filtering,
    then renames, then renumbering. Renaming after filtering means a disulfide
    rename applies to the conformation that was kept; renumbering last means
    every earlier operation still refers to the original identity.
    """
    operations = plan.accepted if only_accepted else list(plan.operations)
    diagnostics: list[Diagnostic] = []

    removals = {op.target for op in operations if isinstance(op, RemoveResidue)}
    altlocs = {
        op.target: op for op in operations if isinstance(op, SelectAlternateLocation)
    }
    renames: dict[ResidueUID, str] = {}
    for op in operations:
        if isinstance(op, (RenameResidue, AssignHistidineState)):
            renames[op.target] = op.to_name
    renumbers = {op.target: op for op in operations if isinstance(op, RenumberResidue)}

    disulfides: list[tuple[ResidueUID, ResidueUID]] = []
    for op in operations:
        if isinstance(op, CreateDisulfideBond):
            disulfides.append((op.residue_a, op.residue_b))
            renames.setdefault(op.residue_a, "CYX")
            renames.setdefault(op.residue_b, "CYX")

    preserved = [op.target for op in operations if isinstance(op, PreserveIon)]

    applied_by_uid: dict[ResidueUID, list[str]] = {}
    for op in operations:
        for target in op.targets:
            applied_by_uid.setdefault(target, []).append(op.describe())

    prepared = StructureSnapshot(
        path=snapshot.path,
        source_format=snapshot.source_format,
        header_lines=list(snapshot.header_lines),
        models_present=list(snapshot.models_present),
    )
    mapping = PreparationMapping(source=snapshot.path)

    order = 0
    tleap_index = 0
    discarded_atoms = 0

    for residue in sorted(snapshot.residues, key=lambda r: r.order):
        entry_operations = applied_by_uid.get(residue.uid, [])

        if residue.uid in removals:
            mapping.removed.append(
                _mapping_entry(residue, residue.name, residue.uid, 0, entry_operations)
            )
            discarded_atoms += len(residue.atoms)
            continue

        atoms = list(residue.atoms)
        selection = altlocs.get(residue.uid)
        if selection is not None:
            kept = [
                a
                for a in atoms
                if not a.altloc.strip() or a.altloc.strip() == selection.keep
            ]
            discarded_atoms += len(atoms) - len(kept)
            atoms = [a.model_copy(update={"altloc": ""}) for a in kept]
        elif residue.has_altloc:
            diagnostics.append(
                Diagnostic(
                    code="PREPARE.ALTLOC_UNRESOLVED",
                    severity="error",
                    title=f"{residue.label} still has alternate locations",
                    detail=(
                        "No selection was accepted for this residue, so both "
                        "conformations would be written and tleap would silently keep "
                        "the first atom of each name."
                    ),
                    source="structure.plan",
                    location=str(residue.uid),
                    hint="Accept an alternate-location selection for it.",
                )
            )

        new_name = renames.get(residue.uid, residue.name)
        if new_name == "CYX":
            before = len(atoms)
            atoms = [a for a in atoms if a.name not in _THIOL_HYDROGENS]
            discarded_atoms += before - len(atoms)

        renumber = renumbers.get(residue.uid)
        new_uid = (
            residue.uid.renumbered(
                renumber.to_resseq, chain=renumber.to_chain or residue.uid.chain
            )
            if renumber
            else residue.uid.model_copy(update={"occurrence": 1})
        )

        new_residue = Residue(
            uid=new_uid,
            name=new_name,
            atoms=atoms,
            order=order,
            residue_class=residue.residue_class,
        )
        prepared.residues.append(new_residue)
        if new_uid.chain not in prepared.chain_order:
            prepared.chain_order.append(new_uid.chain)

        order += 1
        tleap_index += 1
        mapping.entries.append(
            _mapping_entry(residue, new_name, new_uid, tleap_index, entry_operations)
        )

    mapping.discarded_atoms = discarded_atoms

    diagnostics.extend(_verify_prepared(prepared, snapshot))

    return PreparedStructure(
        snapshot=prepared,
        mapping=mapping,
        disulfides=disulfides,
        preserved_ions=preserved,
        diagnostics=diagnostics,
    )


def _mapping_entry(
    residue: Residue,
    new_name: str,
    new_uid: ResidueUID,
    tleap_index: int,
    operations: list[str],
) -> ResidueMappingEntry:
    return ResidueMappingEntry(
        original_chain=residue.uid.chain,
        original_resseq=residue.uid.resseq,
        original_icode=residue.uid.icode,
        original_resname=residue.name,
        original_occurrence=residue.uid.occurrence,
        prepared_chain=new_uid.chain,
        prepared_resseq=new_uid.resseq,
        prepared_icode=new_uid.icode,
        prepared_resname=new_name,
        tleap_index=tleap_index,
        operations=operations,
    )


def _verify_prepared(
    prepared: StructureSnapshot, original: StructureSnapshot
) -> list[Diagnostic]:
    """Confirm the preparation actually removed the hazard it was for."""
    diagnostics: list[Diagnostic] = []

    residues = sorted(prepared.residues, key=lambda r: r.order)
    remaining = [
        (previous, current)
        for previous, current in zip(residues, residues[1:])
        if previous.name == current.name
        and previous.uid.chainless_key == current.uid.chainless_key
    ]
    if remaining:
        diagnostics.append(
            Diagnostic(
                code="PREPARE.MERGE_HAZARD_REMAINS",
                severity="critical",
                title=(
                    f"{len(remaining)} adjacent residue pairs still share an identity "
                    "tleap would merge"
                ),
                detail="\n".join(
                    f"{a.label} and {b.label}" for a, b in remaining[:10]
                ),
                source="structure.plan",
                hint="Accept the proposed renumbering operations.",
            )
        )

    lost = {
        name: count - prepared.composition().get(name, 0)
        for name, count in original.composition().items()
        if count > prepared.composition().get(name, 0)
    }
    if lost:
        diagnostics.append(
            Diagnostic(
                code="PREPARE.RESIDUES_DROPPED",
                severity="info",
                title=f"{sum(lost.values())} non-polymer residues removed by the plan",
                detail=", ".join(f"{name} x{count}" for name, count in sorted(lost.items())),
                source="structure.plan",
            )
        )

    return diagnostics


# --------------------------------------------------------------- PDB output


def write_pdb(prepared: PreparedStructure, path: Path, *, header: bool = True) -> Path:
    """Write the prepared structure as a PDB tleap can read.

    Serial numbers are reassigned sequentially. Alternate location codes are
    blank, because a prepared structure has exactly one conformation.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []

    if header:
        lines.append(
            "REMARK   1 Prepared by TITAN from " + str(prepared.mapping.source)
        )
        lines.append(
            "REMARK   1 Residue identity mapping is recorded alongside this file"
        )

    serial = 0
    previous_chain: str | None = None
    previous_polymer = False

    for residue in sorted(prepared.snapshot.residues, key=lambda r: r.order):
        if (
            previous_chain is not None
            and residue.uid.chain != previous_chain
            and previous_polymer
        ):
            serial += 1
            lines.append(f"TER   {serial:5d}")

        record = "ATOM  " if residue.is_polymer else "HETATM"
        for atom in residue.atoms:
            serial += 1
            lines.append(_pdb_line(record, serial, atom, residue))

        previous_chain = residue.uid.chain
        previous_polymer = residue.is_polymer

    if previous_polymer:
        serial += 1
        lines.append(f"TER   {serial:5d}")
    lines.append("END")

    path.write_text("\n".join(lines) + "\n")
    return path


def _pdb_line(record: str, serial: int, atom: Atom, residue: Residue) -> str:
    name = atom.name
    # Atom names shorter than four characters are indented by one, unless the
    # element symbol itself is two characters. Getting this wrong changes the
    # element tleap infers.
    if len(name) < 4 and len(atom.element) < 2:
        name = f" {name:<3}"
    else:
        name = f"{name:<4}"

    return (
        f"{record}"
        f"{serial % 100000:5d} "
        f"{name}"
        f"{'':1}"
        f"{residue.name:>3} "
        f"{residue.uid.chain[:1]:1}"
        f"{residue.uid.resseq % 10000:4d}"
        f"{residue.uid.icode[:1] if residue.uid.icode else '':1}   "
        f"{atom.x:8.3f}{atom.y:8.3f}{atom.z:8.3f}"
        f"{atom.occupancy:6.2f}{atom.bfactor:6.2f}"
        f"{'':10}"
        f"{atom.element.upper():>2}"
    )


def write_mapping(prepared: PreparedStructure, path: Path) -> Path:
    """Write the identity mapping as JSON."""
    return prepared.mapping.write(Path(path))


def mapping_as_records(prepared: PreparedStructure) -> list[dict]:
    """The mapping in the flat shape the UI and the CLI display."""
    return [
        {
            "original": {
                "chain": entry.original_chain,
                "resseq": entry.original_resseq,
                "resname": entry.original_resname,
            },
            "prepared": {
                "chain": entry.prepared_chain,
                "resseq": entry.prepared_resseq,
                "resname": entry.prepared_resname,
            },
            "tleap_index": entry.tleap_index,
            "operations": entry.operations,
        }
        for entry in prepared.mapping.changed_entries
    ]


def dump_mapping_json(prepared: PreparedStructure) -> str:
    return json.dumps(mapping_as_records(prepared), indent=2)
