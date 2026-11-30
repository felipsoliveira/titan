"""Reading TRIPOS MOL2 files.

Deliberately dependency-free. RDKit is used later for chemistry that genuinely
needs a cheminformatics toolkit, but the facts this module extracts — names,
types, charges, connectivity — must be readable even when RDKit is unavailable,
because they are what the validator reports on.

The parser is tolerant of the dialect antechamber writes and keeps the original
text, so a file can be inspected without being rewritten.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

#: MOL2 bond orders. Anything else is kept verbatim and reported as unknown.
BOND_ORDERS = {"1": 1.0, "2": 2.0, "3": 3.0, "ar": 1.5, "am": 1.5, "du": 0.0, "un": 0.0, "nc": 0.0}


class Mol2Atom(BaseModel):
    serial: int
    name: str
    x: float
    y: float
    z: float
    atom_type: str = Field(description="Force field type, e.g. 'c3', 'os', 'p5'")
    subst_id: int = 1
    subst_name: str = ""
    charge: float = 0.0

    @property
    def is_hydrogen(self) -> bool:
        return self.atom_type.lower().startswith("h")


class Mol2Bond(BaseModel):
    serial: int
    origin: int
    target: int
    order: str = "1"

    @property
    def numeric_order(self) -> float:
        return BOND_ORDERS.get(self.order.lower(), 1.0)


class Mol2File(BaseModel):
    """The facts a MOL2 file states about one molecule."""

    path: Path | None = None
    molecule_name: str = ""
    charge_method: str = ""
    atoms: list[Mol2Atom] = Field(default_factory=list)
    bonds: list[Mol2Bond] = Field(default_factory=list)
    substructures: list[str] = Field(default_factory=list)

    # -------------------------------------------------------------- accessors

    @property
    def total_charge(self) -> float:
        return sum(atom.charge for atom in self.atoms)

    @property
    def hydrogen_count(self) -> int:
        return sum(1 for atom in self.atoms if atom.is_hydrogen)

    @property
    def heavy_atom_count(self) -> int:
        return len(self.atoms) - self.hydrogen_count

    @property
    def residue_names(self) -> list[str]:
        seen: list[str] = []
        for atom in self.atoms:
            if atom.subst_name and atom.subst_name not in seen:
                seen.append(atom.subst_name)
        return seen

    @property
    def atom_names(self) -> list[str]:
        return [atom.name for atom in self.atoms]

    @property
    def bond_orders_present(self) -> set[str]:
        return {bond.order.lower() for bond in self.bonds}

    def degree(self) -> dict[int, int]:
        """Number of bonded neighbours per atom serial."""
        counts: dict[int, int] = {atom.serial: 0 for atom in self.atoms}
        for bond in self.bonds:
            for serial in (bond.origin, bond.target):
                if serial in counts:
                    counts[serial] += 1
        return counts

    def neighbours(self) -> dict[int, list[int]]:
        adjacency: dict[int, list[int]] = {atom.serial: [] for atom in self.atoms}
        for bond in self.bonds:
            if bond.origin in adjacency and bond.target in adjacency:
                adjacency[bond.origin].append(bond.target)
                adjacency[bond.target].append(bond.origin)
        return adjacency

    def fragments(self) -> list[list[int]]:
        """Connected components, by atom serial.

        More than one means the file holds several disconnected species, which
        parameterisation must refuse rather than silently average over.
        """
        adjacency = self.neighbours()
        unseen = set(adjacency)
        components: list[list[int]] = []
        while unseen:
            start = unseen.pop()
            stack = [start]
            component = [start]
            while stack:
                current = stack.pop()
                for neighbour in adjacency.get(current, ()):
                    if neighbour in unseen:
                        unseen.remove(neighbour)
                        component.append(neighbour)
                        stack.append(neighbour)
            components.append(sorted(component))
        return sorted(components, key=len, reverse=True)


class Mol2ParseError(ValueError):
    pass


def read_mol2(path: Path | str) -> Mol2File:
    """Parse the first MOLECULE record of a MOL2 file."""
    path = Path(path)
    try:
        text = path.read_text(errors="replace")
    except OSError as exc:
        raise Mol2ParseError(f"cannot read {path}: {exc}") from exc
    parsed = parse_mol2(text)
    parsed.path = path
    return parsed


def parse_mol2(text: str) -> Mol2File:
    result = Mol2File()
    section: str | None = None
    molecule_lines: list[str] = []
    seen_molecule = False

    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith("@<TRIPOS>"):
            new_section = line[len("@<TRIPOS>") :].strip().upper()
            if new_section == "MOLECULE":
                if seen_molecule:
                    break  # multi-molecule file: only the first record is ours
                seen_molecule = True
            section = new_section
            continue
        if not line.strip() or line.lstrip().startswith("#"):
            continue

        if section == "MOLECULE":
            molecule_lines.append(line.strip())
        elif section == "ATOM":
            atom = _parse_atom(line)
            if atom is not None:
                result.atoms.append(atom)
        elif section == "BOND":
            bond = _parse_bond(line)
            if bond is not None:
                result.bonds.append(bond)
        elif section == "SUBSTRUCTURE":
            result.substructures.append(line.strip())

    if not seen_molecule:
        raise Mol2ParseError("no @<TRIPOS>MOLECULE record found")

    if molecule_lines:
        result.molecule_name = molecule_lines[0]
    # Line 1 is the name, line 2 the counts, line 3 the type, line 4 the
    # charge method as written by antechamber.
    if len(molecule_lines) >= 4:
        result.charge_method = molecule_lines[3]

    return result


def _parse_atom(line: str) -> Mol2Atom | None:
    fields = line.split()
    if len(fields) < 6:
        return None
    try:
        return Mol2Atom(
            serial=int(fields[0]),
            name=fields[1],
            x=float(fields[2]),
            y=float(fields[3]),
            z=float(fields[4]),
            atom_type=fields[5],
            subst_id=int(fields[6]) if len(fields) > 6 else 1,
            subst_name=fields[7] if len(fields) > 7 else "",
            charge=float(fields[8]) if len(fields) > 8 else 0.0,
        )
    except ValueError:
        return None


def _parse_bond(line: str) -> Mol2Bond | None:
    fields = line.split()
    if len(fields) < 4:
        return None
    try:
        return Mol2Bond(
            serial=int(fields[0]),
            origin=int(fields[1]),
            target=int(fields[2]),
            order=fields[3],
        )
    except ValueError:
        return None
