"""An immutable reading of the input structure.

The snapshot is parsed from the PDB columns directly rather than through a
structure library. That is deliberate: libraries normalise as they read —
merging alternate locations, renumbering, inferring entities — and the whole
point of this layer is to see the file exactly as tleap will see it, duplicates
and ambiguities included.

Nothing here modifies anything. Every change is an operation in `operations.py`
applied to produce a new structure; the snapshot itself is the record of what
arrived.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Literal

from pydantic import BaseModel, Field

from titan.structure.identity import AtomRef, ResidueUID

ResidueClass = Literal[
    "amino_acid", "nucleic_acid", "water", "ion", "ligand", "modified", "unknown"
]

#: Standard amino acids, plus the protonation and linkage variants MD toolkit uses.
AMINO_ACIDS = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN", "TYM", "ARN",
    "HYP", "SEC", "PYL",
}

#: Capping groups; they are polymer members but have no alpha carbon.
CAPS = {"ACE", "NME", "NHE", "NH2", "FOR"}

NUCLEIC_ACIDS = {
    "DA", "DC", "DG", "DT", "DI", "A", "C", "G", "U", "I",
    "DA5", "DA3", "DC5", "DC3", "DG5", "DG3", "DT5", "DT3",
    "A5", "A3", "C5", "C3", "G5", "G3", "U5", "U3",
    "RA", "RC", "RG", "RU",
}

WATERS = {"HOH", "WAT", "H2O", "DOD", "TIP", "TP3", "SOL", "OH2"}

#: Residues that are one atom of a metal or halide. Checked against the
#: installation's ion library too, but this covers the common PDB names.
COMMON_IONS = {
    "MG", "ZN", "CA", "NA", "K", "CL", "MN", "FE", "FE2", "CU", "CU1", "CO",
    "NI", "CD", "HG", "BA", "SR", "LI", "RB", "CS", "AL", "PB", "PT", "AG",
    "BR", "IOD", "F", "SE", "NA+", "K+", "CL-", "MG2+", "ZN2+", "CA2+",
}

#: Modified residues that are part of the polymer despite being HETATM.
COMMON_MODIFIED = {"MSE", "SEP", "TPO", "PTR", "CSO", "CME", "MLY", "KCX", "LLP"}

_BACKBONE_BOND_MAX = 2.0  # Å, C(i)-N(i+1); a real peptide bond is ~1.33
_SG_SG_MAX = 2.5  # Å, generous upper bound for a disulfide


class Atom(BaseModel, frozen=True):
    """One ATOM/HETATM record, as written."""

    serial: int
    name: str
    altloc: str = ""
    element: str = ""
    x: float
    y: float
    z: float
    occupancy: float = 1.0
    bfactor: float = 0.0
    charge: str = ""
    line_number: int = 0

    @property
    def is_hydrogen(self) -> bool:
        return self.element.upper() in ("H", "D")

    def distance_to(self, other: "Atom") -> float:
        return math.dist((self.x, self.y, self.z), (other.x, other.y, other.z))


class Residue(BaseModel):
    """One residue, with every alternate location it declares."""

    uid: ResidueUID
    name: str
    atoms: list[Atom] = Field(default_factory=list)
    order: int = Field(default=0, description="Position in the file, from 0")
    residue_class: ResidueClass = "unknown"

    @property
    def altlocs(self) -> list[str]:
        seen: list[str] = []
        for atom in self.atoms:
            code = atom.altloc.strip()
            if code and code not in seen:
                seen.append(code)
        return sorted(seen)

    @property
    def has_altloc(self) -> bool:
        return bool(self.altlocs)

    @property
    def atom_names(self) -> list[str]:
        return [atom.name for atom in self.atoms]

    @property
    def heavy_atoms(self) -> list[Atom]:
        return [a for a in self.atoms if not a.is_hydrogen]

    @property
    def has_hydrogens(self) -> bool:
        return any(a.is_hydrogen for a in self.atoms)

    @property
    def is_polymer(self) -> bool:
        return self.residue_class in ("amino_acid", "nucleic_acid", "modified")

    def atom(self, name: str, altloc: str = "") -> Atom | None:
        for candidate in self.atoms:
            if candidate.name == name and (
                not altloc or candidate.altloc.strip() == altloc
            ):
                return candidate
        return None

    def ref(self, atom_name: str, altloc: str = "") -> AtomRef:
        return AtomRef(residue=self.uid, name=atom_name, altloc=altloc)

    @property
    def label(self) -> str:
        return f"{self.name} {self.uid}"


class Chain(BaseModel):
    """Residues sharing a chain identifier, in file order."""

    name: str
    residues: list[Residue] = Field(default_factory=list)

    @property
    def polymer_residues(self) -> list[Residue]:
        return [r for r in self.residues if r.is_polymer]

    @property
    def is_polymer(self) -> bool:
        return len(self.polymer_residues) >= 2


class StructureSnapshot(BaseModel):
    """The input structure, read and never modified."""

    path: Path
    source_format: Literal["pdb", "mmcif"] = "pdb"
    residues: list[Residue] = Field(default_factory=list)
    chain_order: list[str] = Field(default_factory=list)
    header_lines: list[str] = Field(default_factory=list)
    ssbond_records: list[str] = Field(default_factory=list)
    models_present: list[int] = Field(default_factory=lambda: [1])

    # ------------------------------------------------------------- accessors

    def __iter__(self) -> Iterator[Residue]:  # type: ignore[override]
        return iter(self.residues)

    def by_uid(self) -> dict[ResidueUID, Residue]:
        return {residue.uid: residue for residue in self.residues}

    def get(self, uid: ResidueUID) -> Residue | None:
        for residue in self.residues:
            if residue.uid == uid:
                return residue
        return None

    def chains(self) -> list[Chain]:
        grouped: dict[str, Chain] = {}
        for residue in self.residues:
            chain = grouped.setdefault(
                residue.uid.chain, Chain(name=residue.uid.chain)
            )
            chain.residues.append(residue)
        return [grouped[name] for name in self.chain_order if name in grouped]

    def of_class(self, *classes: ResidueClass) -> list[Residue]:
        wanted = set(classes)
        return [r for r in self.residues if r.residue_class in wanted]

    def named(self, *names: str) -> list[Residue]:
        wanted = set(names)
        return [r for r in self.residues if r.name in wanted]

    @property
    def polymer_residues(self) -> list[Residue]:
        return [r for r in self.residues if r.is_polymer]

    @property
    def non_polymer_residues(self) -> list[Residue]:
        return [r for r in self.residues if not r.is_polymer]

    @property
    def atom_count(self) -> int:
        return sum(len(r.atoms) for r in self.residues)

    def composition(self, *, non_polymer_only: bool = True) -> dict[str, int]:
        counts: dict[str, int] = {}
        for residue in self.residues:
            if non_polymer_only and residue.is_polymer:
                continue
            counts[residue.name] = counts.get(residue.name, 0) + 1
        return counts

    def summary(self) -> dict[str, int]:
        return {
            "chains": len(self.chain_order),
            "residues": len(self.residues),
            "atoms": self.atom_count,
            "polymer_residues": len(self.polymer_residues),
            "non_polymer_residues": len(self.non_polymer_residues),
            "hydrogens": sum(
                1 for r in self.residues for a in r.atoms if a.is_hydrogen
            ),
        }


# ------------------------------------------------------------------- parsing


def classify_residue(name: str, hetero: bool, atom_count: int) -> ResidueClass:
    """Assign a residue class from its name and shape."""
    upper = name.strip().upper()
    if upper in WATERS:
        return "water"
    if upper in AMINO_ACIDS or upper in CAPS:
        return "amino_acid"
    if upper in NUCLEIC_ACIDS:
        return "nucleic_acid"
    if upper in COMMON_MODIFIED:
        return "modified"
    if upper in COMMON_IONS and atom_count == 1:
        return "ion"
    if atom_count == 1 and not hetero:
        return "unknown"
    if hetero:
        return "ligand"
    return "unknown"


def read_snapshot(path: Path | str) -> StructureSnapshot:
    """Read a PDB or mmCIF file into a snapshot."""
    path = Path(path)
    if path.suffix.lower() in (".cif", ".mmcif", ".bcif"):
        return _read_mmcif(path)
    return _read_pdb(path)


def _read_pdb(path: Path) -> StructureSnapshot:
    snapshot = StructureSnapshot(path=path, source_format="pdb")
    current: Residue | None = None
    current_key: tuple | None = None
    occurrences: dict[tuple, int] = {}
    model = 1
    order = 0

    for line_number, raw in enumerate(path.read_text(errors="replace").splitlines(), 1):
        record = raw[:6].strip()

        if record == "MODEL":
            try:
                model = int(raw[10:14])
            except ValueError:
                model += 1
            if model not in snapshot.models_present:
                snapshot.models_present.append(model)
            current = None
            current_key = None
            continue

        if record == "SSBOND":
            snapshot.ssbond_records.append(raw)
            continue

        if record in ("HEADER", "TITLE", "COMPND", "REMARK", "CRYST1", "SEQRES"):
            snapshot.header_lines.append(raw)
            continue

        if record in ("TER", "ENDMDL"):
            current = None
            current_key = None
            continue

        if record not in ("ATOM", "HETATM"):
            continue

        atom = _parse_atom_line(raw, line_number)
        if atom is None:
            continue

        hetero = record == "HETATM"
        chain = raw[21] if len(raw) > 21 else " "
        chain = chain.strip() or " "
        try:
            resseq = int(raw[22:26])
        except ValueError:
            continue
        icode = raw[26:27].strip() if len(raw) > 26 else ""
        name = raw[17:20].strip()

        key = (model, chain, resseq, icode, name, hetero)
        if key != current_key:
            # A residue with the same PDB identity may legitimately reappear
            # later in the file; each appearance is a distinct residue.
            occurrences[key] = occurrences.get(key, 0) + 1
            uid = ResidueUID(
                model=model,
                chain=chain,
                resseq=resseq,
                icode=icode,
                hetero=hetero,
                occurrence=occurrences[key],
            )
            current = Residue(uid=uid, name=name, order=order)
            order += 1
            snapshot.residues.append(current)
            if chain not in snapshot.chain_order:
                snapshot.chain_order.append(chain)
            current_key = key

        if current is not None:
            current.atoms.append(atom)

    for residue in snapshot.residues:
        residue.residue_class = classify_residue(
            residue.name, residue.uid.hetero, len(residue.atoms)
        )

    if not snapshot.models_present:
        snapshot.models_present = [1]
    return snapshot


def _parse_atom_line(raw: str, line_number: int) -> Atom | None:
    if len(raw) < 54:
        return None
    try:
        x = float(raw[30:38])
        y = float(raw[38:46])
        z = float(raw[46:54])
    except ValueError:
        return None

    try:
        serial = int(raw[6:11])
    except ValueError:
        serial = 0

    element = raw[76:78].strip() if len(raw) >= 78 else ""
    name = raw[12:16].strip()
    if not element:
        element = _element_from_name(raw[12:16])

    return Atom(
        serial=serial,
        name=name,
        altloc=raw[16:17].strip() if len(raw) > 16 else "",
        element=element.capitalize(),
        x=x,
        y=y,
        z=z,
        occupancy=_float_or(raw[54:60], 1.0),
        bfactor=_float_or(raw[60:66], 0.0),
        charge=raw[78:80].strip() if len(raw) >= 80 else "",
        line_number=line_number,
    )


def _float_or(text: str, default: float) -> float:
    try:
        return float(text)
    except ValueError:
        return default


def _element_from_name(columns: str) -> str:
    """Infer the element from the PDB atom name columns.

    Column 13 is blank for single-letter elements in well-formed files, which is
    the only reliable signal when the element column is missing.
    """
    if len(columns) >= 2 and columns[0] == " ":
        return columns[1]
    stripped = columns.strip()
    if not stripped:
        return ""
    two = stripped[:2].capitalize()
    if two in ("Cl", "Br", "Mg", "Zn", "Fe", "Mn", "Ca", "Na", "Se", "Cu", "Ni"):
        return two
    return stripped[0]


def _read_mmcif(path: Path) -> StructureSnapshot:
    """mmCIF via gemmi, converted into the same snapshot shape."""
    import gemmi

    structure = gemmi.read_structure(str(path))
    snapshot = StructureSnapshot(path=path, source_format="mmcif")
    occurrences: dict[tuple, int] = {}
    order = 0
    serial = 0

    for model_index, model in enumerate(structure, start=1):
        if model_index not in snapshot.models_present:
            snapshot.models_present.append(model_index)
        for chain in model:
            if chain.name not in snapshot.chain_order:
                snapshot.chain_order.append(chain.name)
            for residue in chain:
                hetero = residue.het_flag == "H"
                key = (
                    model_index,
                    chain.name,
                    residue.seqid.num,
                    residue.seqid.icode.strip(),
                    residue.name,
                    hetero,
                )
                occurrences[key] = occurrences.get(key, 0) + 1
                uid = ResidueUID(
                    model=model_index,
                    chain=chain.name,
                    resseq=residue.seqid.num,
                    icode=residue.seqid.icode.strip(),
                    hetero=hetero,
                    occurrence=occurrences[key],
                )
                record = Residue(uid=uid, name=residue.name.strip(), order=order)
                order += 1
                for atom in residue:
                    serial += 1
                    record.atoms.append(
                        Atom(
                            serial=serial,
                            name=atom.name.strip(),
                            # gemmi spells "no alternate location" as NUL, which is truthy and survives strip()
                            altloc=atom.altloc.strip("\x00 ") if atom.altloc else "",
                            element=atom.element.name,
                            x=atom.pos.x,
                            y=atom.pos.y,
                            z=atom.pos.z,
                            occupancy=atom.occ,
                            bfactor=atom.b_iso,
                        )
                    )
                record.residue_class = classify_residue(
                    record.name, hetero, len(record.atoms)
                )
                snapshot.residues.append(record)

    snapshot.models_present = snapshot.models_present or [1]
    return snapshot


# ------------------------------------------------------------- connectivity


def peptide_bonded(previous: Residue, following: Residue) -> float | None:
    """Distance of the C(i)-N(i+1) bond, or None when it is absent."""
    carbon = previous.atom("C")
    nitrogen = following.atom("N")
    if carbon is None or nitrogen is None:
        return None
    distance = carbon.distance_to(nitrogen)
    return distance if distance <= _BACKBONE_BOND_MAX else None


def sulfur_pairs(residues: list[Residue], cutoff: float = _SG_SG_MAX) -> list[tuple]:
    """All SG–SG pairs within `cutoff`, as (residue_a, residue_b, distance)."""
    candidates = []
    for residue in residues:
        if residue.name in ("CYS", "CYX", "CYM"):
            sg = residue.atom("SG")
            if sg is not None:
                candidates.append((residue, sg))

    pairs = []
    for index, (residue_a, sg_a) in enumerate(candidates):
        for residue_b, sg_b in candidates[index + 1 :]:
            distance = sg_a.distance_to(sg_b)
            if distance <= cutoff:
                pairs.append((residue_a, residue_b, distance))
    return sorted(pairs, key=lambda item: item[2])
