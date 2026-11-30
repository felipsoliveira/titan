"""What a selection contains, and what it leaves out that touches it.

A semantic selection reports one number. `solute_heavy_atoms · 22,052 atoms` is
true and is not enough: it does not say that the 22,052 include four ADP and
four PEP, and it does not say that the eight Mg²⁺ coordinating those ADP
phosphates are **not** among them. A restrained minimisation over that mask
holds the cofactor rigid and lets the metals that position it move freely. That
may be exactly right. It must not be invisible.

The hard part is deciding which excluded ions matter, and the honest answer is
that this module does not decide. Classifying by element fails in both
directions: Mg²⁺ is usually structural and sometimes a spectator, Na⁺ is usually
a counter-ion — and in this very project four K⁺ sit in the PfPK2 active sites
and are structural. Guessing from a residue name would be a chemical claim made
from a string.

So it measures. An ion within coordination distance of an atom the selection
*did* take is in contact with what you selected; one sitting in bulk solvent is
not. The report says which, with the distance, and leaves the judgement where it
belongs.

Distances are minimum-image. A metal at the edge of the box is otherwise
measured to a partner 60 Å away that is really 2.1 Å away through the boundary,
and the contact disappears.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Literal

import numpy as np
from pydantic import BaseModel, Field

if TYPE_CHECKING:  # pragma: no cover - types only
    # Imported for annotations only. At runtime this module must not pull in
    # `titan.trajectory`, which imports the protocol package, which imports
    # the selection resolver, which imports this module. The cell is passed in by
    # the caller; nothing here constructs one.
    from titan.trajectory.imaging import UnitCell

#: What a selection is made of, at the granularity a user reasons about.
#:
#: Finer than the resolver's ion/not-ion split, because "ion" covers a Mg²⁺ in a
#: catalytic site and a Na⁺ added to neutralise the box, and those two are not
#: the same thing to a restraint.
CompositionCategory = Literal[
    "protein",
    "nucleic",
    "ligand",
    "metal",
    "counterion",
    "solvent",
    "other",
]

COMPOSITION_CATEGORIES: tuple[CompositionCategory, ...] = (
    "protein",
    "nucleic",
    "ligand",
    "metal",
    "counterion",
    "solvent",
    "other",
)

#: Elements that are metals in the sense that matters here: they coordinate, they
#: sit in defined sites, and losing one changes the chemistry. Group 1 alkali
#: metals are deliberately absent — Na⁺ and K⁺ are usually counter-ions, and the
#: cases where they are not are found by measuring contact, not by this list.
COORDINATING_METALS: frozenset[str] = frozenset(
    {"MG", "ZN", "CA", "MN", "FE", "CU", "CO", "NI", "CD", "MO", "W", "V", "CR"}
)

#: Monatomic species added to neutralise or to set ionic strength.
COUNTERION_ELEMENTS: frozenset[str] = frozenset(
    {"NA", "K", "LI", "RB", "CS", "CL", "BR", "I", "F"}
)

#: How far apart two atoms may be and still be called coordinated.
#:
#: 3.0 Å is generous for a first coordination shell — Mg–O is ~2.1 Å, Zn–N ~2.0,
#: K–O ~2.8 — and generous is the right error to make. This number decides
#: whether something is *mentioned*, never whether it is included, so a false
#: positive costs a line of text and a false negative hides a catalytic metal.
COORDINATION_RADIUS_ANGSTROM = 3.0

#: Below this, a non-bonded contact is not coordination — it is an overlap.
#:
#: The shortest real coordination bonds are around 1.9 A (Zn-N, Mg-O ~2.1). A
#: separation under 1.8 A between atoms that are not bonded is two atoms placed
#: on top of each other, which is what ion placement does when it does not check.
#: Measured in this project's own PfPK2 build: Mg 1.35 A from a water oxygen and
#: K+ 1.14 A from an amide hydrogen, in `system.rst7` as tleap wrote it. Those
#: relax in minimisation, which is the point of minimising — but a restraint that
#: holds one side of the clash rigid changes which side moves, and that is worth
#: seeing before the run rather than in the energies afterwards.
CLASH_RADIUS_ANGSTROM = 1.8


class CategoryCount(BaseModel, frozen=True):
    """One category's share of a selection."""

    category: CompositionCategory
    atoms: int
    residues: int
    #: The residue names behind the count, so "ligand · 148 atoms" can be read as
    #: "4 ADP and 4 PEP" without opening the topology.
    residue_names: list[str] = Field(default_factory=list)

    def describe(self) -> str:
        names = ", ".join(self.residue_names[:6])
        if len(self.residue_names) > 6:
            names += f", +{len(self.residue_names) - 6} more"
        return f"{self.category}: {self.atoms:,} atoms in {self.residues:,} residues" + (
            f" ({names})" if names else ""
        )


class Contact(BaseModel, frozen=True):
    """An excluded residue in contact with something the selection took.

    Carries both sides. "8 Mg²⁺ excluded" is a fact about the mask; "each within
    2.1 Å of an ADP phosphate oxygen that *is* restrained" is the fact that tells
    someone whether the mask is what they meant.
    """

    residue_name: str
    tleap_index: int
    topology_atom_index: int
    category: CompositionCategory
    #: The nearest selected atom, and how near.
    partner_topology_atom_index: int
    partner_residue_name: str
    partner_atom_name: str
    distance_angstrom: float
    #: Whether the shortest path crossed a periodic boundary. If it did, the
    #: number is only meaningful because the search was minimum-image.
    across_boundary: bool = False

    @property
    def is_clash(self) -> bool:
        """Too close to be a bond. Overlap, not coordination."""
        return self.distance_angstrom < CLASH_RADIUS_ANGSTROM

    def describe(self) -> str:
        kind = "overlaps" if self.is_clash else "coordinates"
        return (
            f"{self.residue_name} {self.tleap_index} {kind} "
            f"{self.partner_atom_name} of {self.partner_residue_name} "
            f"at {self.distance_angstrom:.2f} Å"
        )


class SelectionComposition(BaseModel):
    """What a resolved selection holds, and what touches it but is left out."""

    semantic: str = ""
    tool_mask: str = ""
    selected_atoms: int = 0
    included: list[CategoryCount] = Field(default_factory=list)
    excluded: list[CategoryCount] = Field(default_factory=list)
    #: Excluded residues within `coordination_radius_angstrom` of a selected
    #: atom. This is the finding, not the counts.
    contacts: list[Contact] = Field(default_factory=list)
    coordination_radius_angstrom: float = COORDINATION_RADIUS_ANGSTROM
    #: False when no coordinates were available, in which case `contacts` is
    #: empty because none were looked for — not because none exist.
    contacts_searched: bool = False
    periodic: bool = False

    @property
    def coordinated_metals(self) -> list[Contact]:
        """Excluded metals in contact — the case worth interrupting someone for."""
        return [c for c in self.contacts if c.category == "metal"]

    @property
    def clashes(self) -> list[Contact]:
        """Contacts too short to be chemistry. A different problem entirely."""
        return [c for c in self.contacts if c.is_clash]

    def category(self, name: str, *, included: bool = True) -> CategoryCount | None:
        source = self.included if included else self.excluded
        return next((c for c in source if c.category == name), None)

    def describe(self) -> str:
        lines = [f"{self.semantic}: {self.selected_atoms:,} atoms"]
        lines += [f"  + {c.describe()}" for c in self.included]
        if self.contacts:
            lines.append(f"  excluded but in contact ({len(self.contacts)}):")
            lines += [f"    - {c.describe()}" for c in self.contacts[:8]]
        return "\n".join(lines)


def classify_residue(residue) -> CompositionCategory:
    """One residue's category, from its composition rather than its name.

    A monatomic residue is an ion, and which kind is decided by the element. Two
    atoms or more with carbon is organic. Everything else falls through to
    `other` rather than being guessed at.
    """
    from titan.structure.snapshot import AMINO_ACIDS, CAPS, NUCLEIC_ACIDS, WATERS

    name = residue.name.strip()
    if name in WATERS:
        return "solvent"
    if name in AMINO_ACIDS or name in CAPS:
        return "protein"
    if name in NUCLEIC_ACIDS:
        return "nucleic"

    atoms = list(residue.atoms)
    if len(atoms) == 1:
        # Monatomic. The element decides, and the residue name is not consulted:
        # `MG`, `Mg+2` and `MG2` are the same magnesium and different strings.
        symbol = (atoms[0].element_name or "").upper().strip()
        if symbol in COORDINATING_METALS:
            return "metal"
        if symbol in COUNTERION_ELEMENTS:
            return "counterion"
        return "other"
    if any(a.atomic_number == 6 for a in atoms):
        return "ligand"
    return "other"


def _residue_index_of(structure) -> np.ndarray:
    """Residue index per atom, once, as an array."""
    return np.fromiter(
        (a.residue.idx for a in structure.atoms), dtype=np.int64, count=len(structure.atoms)
    )


def analyse_composition(
    structure,
    selected_topology_indices: Iterable[int],
    *,
    coordinates=None,
    cell: "UnitCell | None" = None,
    semantic: str = "",
    tool_mask: str = "",
    radius: float = COORDINATION_RADIUS_ANGSTROM,
    max_contacts: int = 200,
) -> SelectionComposition:
    """Break a selection down, and find what it excludes that touches it.

    `structure` is a loaded ParmEd topology. `coordinates` is optional: without
    it the categories are still reported and the contact search is skipped, and
    `contacts_searched` says which happened.
    """
    selected = np.asarray(sorted(set(int(i) for i in selected_topology_indices)), dtype=np.int64)
    total_atoms = len(structure.atoms)
    membership = np.zeros(total_atoms, dtype=bool)
    if len(selected):
        membership[selected] = True

    residues = list(structure.residues)
    categories = [classify_residue(r) for r in residues]
    residue_of_atom = _residue_index_of(structure)

    composition = SelectionComposition(
        semantic=semantic,
        tool_mask=tool_mask,
        selected_atoms=int(membership.sum()),
        coordination_radius_angstrom=radius,
        periodic=cell is not None,
    )

    # --- what is in, and what is out, by category ---------------------------
    #
    # A residue counts as included when *any* of its atoms is selected. That is
    # deliberate: `solute_heavy_atoms` takes an ADP's 27 heavy atoms and none of
    # its hydrogens, and reporting ADP as "excluded" would be false.
    def tally(mask: np.ndarray) -> list[CategoryCount]:
        counts: dict[str, dict] = {}
        touched = np.zeros(len(residues), dtype=bool)
        np.logical_or.at(touched, residue_of_atom, mask)
        for index, residue in enumerate(residues):
            if not touched[index]:
                continue
            entry = counts.setdefault(
                categories[index], {"atoms": 0, "residues": 0, "names": set()}
            )
            entry["atoms"] += int(mask[residue_of_atom == index].sum())
            entry["residues"] += 1
            entry["names"].add(residue.name.strip())
        return [
            CategoryCount(
                category=name,  # type: ignore[arg-type]
                atoms=data["atoms"],
                residues=data["residues"],
                residue_names=sorted(data["names"]),
            )
            for name, data in sorted(counts.items())
        ]

    composition.included = tally(membership)
    composition.excluded = tally(~membership)

    if coordinates is None or not len(selected):
        return composition

    # --- what is excluded and in contact ------------------------------------
    #
    # Only residues with no selected atom at all are candidates: a partially
    # selected residue is already reported as included, and its own atoms would
    # otherwise dominate the contact list at bonded distances.
    xyz = np.asarray(coordinates, dtype="f8").reshape(-1, 3)
    if len(xyz) != total_atoms:
        raise ValueError(
            f"coordinates describe {len(xyz):,} atoms and the topology has "
            f"{total_atoms:,}. They are not the same system."
        )

    touched = np.zeros(len(residues), dtype=bool)
    np.logical_or.at(touched, residue_of_atom, membership)
    candidate_residues = [
        index
        for index, residue in enumerate(residues)
        # Solvent is excluded from the search rather than reported: 77,000 waters
        # in contact with a protein is not a finding, it is a solvation shell.
        if not touched[index] and categories[index] != "solvent"
    ]

    selected_xyz = xyz[selected]
    composition.contacts_searched = True
    contacts: list[Contact] = []

    for index in candidate_residues:
        atom_indices = np.asarray(
            [a.idx for a in residues[index].atoms], dtype=np.int64
        )
        best = None
        for atom_index in atom_indices:
            displacement = selected_xyz - xyz[atom_index]
            imaged = cell.minimum_image(displacement) if cell is not None else displacement
            distances = np.linalg.norm(imaged, axis=1)
            nearest = int(np.argmin(distances))
            distance = float(distances[nearest])
            if best is None or distance < best[0]:
                shifted = bool(
                    cell is not None
                    and not np.allclose(imaged[nearest], displacement[nearest], atol=1e-6)
                )
                best = (distance, int(selected[nearest]), int(atom_index), shifted)
        if best is None or best[0] > radius:
            continue

        distance, partner_index, atom_index, shifted = best
        partner = structure.atoms[partner_index]
        contacts.append(
            Contact(
                residue_name=residues[index].name.strip(),
                tleap_index=index + 1,
                topology_atom_index=atom_index,
                category=categories[index],
                partner_topology_atom_index=partner_index,
                partner_residue_name=partner.residue.name.strip(),
                partner_atom_name=partner.name.strip(),
                distance_angstrom=distance,
                across_boundary=shifted,
            )
        )
        if len(contacts) >= max_contacts:
            break

    composition.contacts = sorted(contacts, key=lambda c: c.distance_angstrom)
    return composition


def composition_diagnostics(composition: SelectionComposition):
    """Findings a composition implies, in the words a user needs.

    Two of them, and neither blocks. Excluding a coordinated metal is a legitimate
    choice — metals often need to relax into their site while the protein is held
    — so this reports and does not refuse. What it will not do is stay silent: an
    interface that shows "22,052 atoms" and nothing else lets someone restrain a
    cofactor while the metals positioning it move freely, without ever being told
    that is what they configured.
    """
    from titan.diagnostics import Diagnostic

    findings = []

    metals = composition.coordinated_metals
    if metals:
        names = sorted({c.residue_name for c in metals})
        lines = [f"  {c.describe()}" for c in metals[:8]]
        if len(metals) > 8:
            lines.append(f"  +{len(metals) - 8} more")
        findings.append(
            Diagnostic(
                code="SELECTION.EXCLUDES_COORDINATED_METAL",
                severity="warning",
                title=(
                    f"{len(metals)} coordinated "
                    f"{'metal' if len(metals) == 1 else 'metals'} "
                    f"({', '.join(names)}) are outside this selection"
                ),
                detail=(
                    f"`{composition.tool_mask}` selects "
                    f"{composition.selected_atoms:,} atoms and does not include "
                    f"these, each within "
                    f"{composition.coordination_radius_angstrom:g} A of an atom "
                    "it does select:\n\n" + "\n".join(lines) + "\n\n"
                    "Under a positional restraint the selected side is held and "
                    "these are free to move. That is often what is wanted; it is "
                    "not what 'solute' sounds like."
                ),
                source="structure.composition",
                hint=(
                    "To hold them too, select the residues explicitly or extend "
                    "the mask. To let them relax, no change is needed."
                ),
            )
        )

    clashes = composition.clashes
    if clashes:
        worst = min(c.distance_angstrom for c in clashes)
        lines = [f"  {c.describe()}" for c in clashes[:8]]
        if len(clashes) > 8:
            lines.append(f"  +{len(clashes) - 8} more")
        findings.append(
            Diagnostic(
                code="STRUCTURE.NONBONDED_OVERLAP",
                severity="warning",
                title=(
                    f"{len(clashes)} non-bonded "
                    f"{'contact is' if len(clashes) == 1 else 'contacts are'} "
                    f"shorter than {CLASH_RADIUS_ANGSTROM:g} A "
                    f"(shortest {worst:.2f} A)"
                ),
                detail=(
                    "These separations are too short to be coordination. They are "
                    "atoms placed on top of each other, which is normal in a "
                    "freshly built system and is what minimisation resolves:\n\n"
                    + "\n".join(lines) + "\n\n"
                    "It matters here because a positional restraint decides which "
                    "side of the overlap is allowed to move. Holding the selected "
                    "side rigid forces the excluded side to resolve the whole "
                    "clash on its own."
                ),
                source="structure.composition",
                hint=(
                    "Minimise before dynamics. If the overlap survives "
                    "minimisation, the placement is wrong rather than tight."
                ),
            )
        )

    return findings
