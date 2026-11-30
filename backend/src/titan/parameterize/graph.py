"""A molecule as a graph, which is the only thing parameterisation may reason from.

Everything downstream of this module — classification, equivalence, routing,
charge — is a statement about atoms, bonds and elements. Nothing in it may ask
what a residue is *called*.

That rule is not stylistic. `ligands/strategy.py` decided routes from a set of
residue names, so a structure whose depositor wrote `LIG` for a nucleotide got
automatic GAFF2, and one whose depositor wrote `ADP` for something else entirely
got refused. Both answers were about a string in column 18 of a PDB file. A name
is a label a human typed; a graph is what the molecule is.

**Bond orders are never invented from distance.** A distance-derived graph
carries `order=None` on every edge and `BondEvidence.GEOMETRY`, and the router
refuses to send such a component down a route that needs orders. Guessing them
is how a nucleotide acquires sp-carbons and no hydrogens and still produces a
complete-looking parameter set.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from enum import Enum
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field

#: Covalent radii in Angstrom, for the *proposal* of connectivity when nothing
#: better exists. Values are the Cordero et al. (2008) consensus set, which is
#: the one most structural tools use; they are used only to propose, never to
#: conclude, and never to assign an order.
COVALENT_RADII: dict[str, float] = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76,
    "N": 0.71, "O": 0.66, "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41,
    "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39,
    "Mn": 1.50, "Fe": 1.42, "Co": 1.38, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22,
    "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54,
    "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44, "In": 1.42,
    "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40, "Cs": 2.44,
    "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01, "Sm": 1.98,
    "Eu": 1.98, "Gd": 1.96, "Tb": 1.94, "Dy": 1.92, "Ho": 1.92, "Er": 1.89,
    "Tm": 1.90, "Yb": 1.87, "Lu": 1.87, "Hf": 1.75, "Ta": 1.70, "W": 1.62,
    "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Hg": 1.32,
    "Tl": 1.45, "Pb": 1.46, "Bi": 1.48, "Th": 2.06, "U": 1.96, "Pu": 1.87,
}

#: Elements that are metals for the purposes of routing.
#:
#: Derived from the periodic table, not from a list of species anyone has seen.
#: Membership is a property of the element, and the consequence — never sending
#: a metal down an organic force-field route — follows from that property alone.
METALS: frozenset[str] = frozenset({
    "Li", "Be", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe",
    "Co", "Ni", "Cu", "Zn", "Ga", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru",
    "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf",
    "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
    "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am",
})

#: Elements a general organic force field of the GAFF family covers.
#:
#: Read from what GAFF's own parameter files define, not from preference. An
#: element outside this set is not a GAFF ligand no matter how organic the rest
#: of the molecule looks.
ORGANIC_FORCE_FIELD_ELEMENTS: frozenset[str] = frozenset(
    {"H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I"}
)

#: Typical valences, for plausibility only. A violation is reported, never
#: corrected: "this nitrogen has five bonds" is information, and silently
#: deleting one of them would change the molecule.
TYPICAL_VALENCE: dict[str, tuple[int, ...]] = {
    "H": (1,), "C": (4,), "N": (3, 4), "O": (2,), "S": (2, 4, 6),
    "P": (3, 5), "F": (1,), "Cl": (1,), "Br": (1,), "I": (1,), "B": (3,),
}


class BondEvidence(str, Enum):
    """Where a bond came from, in decreasing authority.

    The distinction decides what a route is allowed to do with the graph. A
    `GEOMETRY` bond is a proposal — it says two atoms are close enough to be
    bonded — and carries no order, no aromaticity and no charge implication.
    """

    CHEMISTRY_FILE = "chemistry_file"      # SDF / MOL2 / SMILES: orders included
    COMPONENT_LIBRARY = "component_library"  # a matched library definition
    STRUCTURE_DECLARED = "structure_declared"  # mmCIF chem_comp / PDB CONECT
    TEMPLATE = "template"                  # a force field template for the residue
    GEOMETRY = "geometry"                  # distance only. No order. A proposal.


#: Which evidence carries bond orders at all.
EVIDENCE_WITH_ORDERS: frozenset[BondEvidence] = frozenset(
    {BondEvidence.CHEMISTRY_FILE, BondEvidence.COMPONENT_LIBRARY,
     BondEvidence.STRUCTURE_DECLARED, BondEvidence.TEMPLATE}
)

EVIDENCE_CONFIDENCE: dict[BondEvidence, float] = {
    BondEvidence.CHEMISTRY_FILE: 1.0,
    BondEvidence.COMPONENT_LIBRARY: 0.95,
    BondEvidence.STRUCTURE_DECLARED: 0.85,
    BondEvidence.TEMPLATE: 0.8,
    BondEvidence.GEOMETRY: 0.3,
}


class GraphAtom(BaseModel, frozen=True):
    """One atom, as chemistry rather than as a line in a file."""

    model_config = ConfigDict(extra="forbid")

    index: int
    element: str
    #: The name in the source file. Carried for display and for mapping back to
    #: the structure — never read by any decision in this package.
    name: str = ""
    formal_charge: int = 0
    aromatic: bool = False
    #: Explicit stereo descriptor when a source declared one. `None` means
    #: unspecified, which is a different claim from "not a stereocentre".
    stereo: str | None = None
    isotope: int | None = None
    #: Which structural occurrence this atom belongs to, for lineage.
    residue_uid: str = ""

    @property
    def is_hydrogen(self) -> bool:
        return self.element.upper() in ("H", "D", "T")

    @property
    def is_metal(self) -> bool:
        return self.element.capitalize() in METALS


class GraphBond(BaseModel, frozen=True):
    """One bond. `order` is None when nothing authoritative supplied it."""

    model_config = ConfigDict(extra="forbid")

    a: int
    b: int
    #: 1, 2, 3, or 1.5 for aromatic. `None` means unknown — not single.
    order: float | None = None
    aromatic: bool = False
    evidence: BondEvidence = BondEvidence.GEOMETRY

    @property
    def key(self) -> tuple[int, int]:
        return (self.a, self.b) if self.a <= self.b else (self.b, self.a)


class MoleculeGraph(BaseModel):
    """A connected or disconnected set of atoms and the bonds between them."""

    model_config = ConfigDict(extra="forbid")

    atoms: list[GraphAtom] = Field(default_factory=list)
    bonds: list[GraphBond] = Field(default_factory=list)
    #: The weakest evidence any bond in this graph rests on. A graph is only as
    #: trustworthy as its worst edge.
    evidence: BondEvidence = BondEvidence.GEOMETRY
    source_description: str = ""

    # ------------------------------------------------------------- topology

    def neighbours(self) -> dict[int, list[int]]:
        adjacency: dict[int, list[int]] = defaultdict(list)
        for atom in self.atoms:
            adjacency.setdefault(atom.index, [])
        for bond in self.bonds:
            adjacency[bond.a].append(bond.b)
            adjacency[bond.b].append(bond.a)
        return dict(adjacency)

    def bond_between(self, a: int, b: int) -> GraphBond | None:
        key = (a, b) if a <= b else (b, a)
        return next((bond for bond in self.bonds if bond.key == key), None)

    def degree(self) -> dict[int, int]:
        return {index: len(n) for index, n in self.neighbours().items()}

    def fragments(self) -> list[list[int]]:
        """Connected components, in index order.

        More than one is meaningful and is never silently merged: a salt, a
        co-crystallised solvent and a molecule that lost a bond all look like
        this, and they need different answers.
        """
        adjacency = self.neighbours()
        seen: set[int] = set()
        found: list[list[int]] = []
        for atom in self.atoms:
            if atom.index in seen:
                continue
            stack, component = [atom.index], []
            seen.add(atom.index)
            while stack:
                current = stack.pop()
                component.append(current)
                for other in adjacency.get(current, ()):
                    if other not in seen:
                        seen.add(other)
                        stack.append(other)
            found.append(sorted(component))
        return found

    def subgraph(self, indices: Iterable[int]) -> "MoleculeGraph":
        keep = set(indices)
        return MoleculeGraph(
            atoms=[a for a in self.atoms if a.index in keep],
            bonds=[b for b in self.bonds if b.a in keep and b.b in keep],
            evidence=self.evidence,
            source_description=self.source_description,
        )

    # ------------------------------------------------------------ chemistry

    @property
    def elements(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for atom in self.atoms:
            counts[atom.element] = counts.get(atom.element, 0) + 1
        return counts

    @property
    def formula(self) -> str:
        """Hill notation: C first, H second, then alphabetical."""
        counts = self.elements
        parts: list[str] = []
        for symbol in ("C", "H"):
            if symbol in counts:
                parts.append(symbol + (str(counts[symbol]) if counts[symbol] > 1 else ""))
        for symbol in sorted(k for k in counts if k not in ("C", "H")):
            parts.append(symbol + (str(counts[symbol]) if counts[symbol] > 1 else ""))
        return "".join(parts)

    @property
    def formal_charge(self) -> int:
        return sum(a.formal_charge for a in self.atoms)

    @property
    def hydrogen_count(self) -> int:
        return sum(1 for a in self.atoms if a.is_hydrogen)

    @property
    def heavy_atom_count(self) -> int:
        return sum(1 for a in self.atoms if not a.is_hydrogen)

    @property
    def metals(self) -> list[GraphAtom]:
        return [a for a in self.atoms if a.is_metal]

    @property
    def has_bond_orders(self) -> bool:
        """Whether every bond carries an order from an authoritative source.

        Deliberately all-or-nothing. A graph where nine bonds in ten have an
        order is not "mostly known": the missing one is exactly where the
        molecule differs from what the reader assumed.

        A single atom is `True` — vacuously, and correctly. It has no bonds to
        be uncertain about, and the first version returned False for one, which
        made every monoatomic ion non-reusable and stopped four identical
        potassiums from ever being recognised as one entity.

        A *multi-atom* graph with no bonds is `False`: that is a set of atoms
        nothing has connected, which is a missing graph rather than a
        bondless molecule.
        """
        if len(self.atoms) <= 1:
            return True
        return bool(self.bonds) and all(
            bond.order is not None and bond.evidence in EVIDENCE_WITH_ORDERS
            for bond in self.bonds
        )

    @property
    def unsupported_elements(self) -> set[str]:
        return {
            a.element for a in self.atoms
            if a.element.capitalize() not in ORGANIC_FORCE_FIELD_ELEMENTS
            and a.element not in ORGANIC_FORCE_FIELD_ELEMENTS
        }

    def implausible_valences(self) -> list[tuple[GraphAtom, int]]:
        """Atoms whose degree is not one a neutral species of that element takes.

        Reported, never repaired. A five-bonded carbon means the graph is wrong;
        which bond is spurious is not something this module can know.
        """
        degrees = self.degree()
        found: list[tuple[GraphAtom, int]] = []
        for atom in self.atoms:
            expected = TYPICAL_VALENCE.get(atom.element.capitalize())
            if expected is None:
                continue
            degree = degrees.get(atom.index, 0)
            # A formal charge shifts the expected valence by its own magnitude:
            # ammonium's nitrogen takes four bonds and a carboxylate oxygen one.
            adjusted = {v + atom.formal_charge for v in expected} | set(expected)
            if degree and degree not in adjusted:
                found.append((atom, degree))
        return found


# ------------------------------------------------------- canonical labelling


def canonical_atom_labels(
    graph: MoleculeGraph, *, rounds: int = 4, use_orders: bool = True
) -> dict[int, str]:
    """Refine atom labels until they distinguish everything the graph can.

    `use_orders=False` refines on the skeleton alone — elements, charges and
    connectivity, with every bond treated alike. That is the right question when
    matching a structure that *has* no orders against a chemistry file that does:
    including them would make every label differ and the match would fail for
    the exact reason the file is being consulted. It is the wrong question when
    asking whether two molecules are the same, so the default is to include them.

    Weisfeiler–Lehman refinement: each atom starts labelled by its own
    chemistry, then repeatedly absorbs its neighbours' labels together with the
    order of the bond joining them. After a few rounds two atoms share a label
    only if their surroundings are indistinguishable to that depth.

    **This is an invariant, not a proof of isomorphism.** WL cannot separate
    every pair of non-isomorphic graphs — regular graphs are the classic
    counterexample — so two genuinely different molecules can, in principle,
    collide. What that would cost is stated where the collision would matter,
    in `identity.py`: parameters are only ever shared after the atom-by-atom
    correspondence is also checked, so a collision produces a refused match
    rather than a silently wrong one.
    """
    adjacency = graph.neighbours()
    labels: dict[int, str] = {}
    for atom in graph.atoms:
        labels[atom.index] = (
            f"{atom.element}|"
            + (f"{atom.formal_charge:+d}|" if use_orders else "|")
            + (f"{'ar' if atom.aromatic else ''}|" if use_orders else "|")
            + f"{atom.isotope or ''}|"
            + (f"{atom.stereo or ''}|" if use_orders else "|")
            + f"deg{len(adjacency.get(atom.index, ()))}"
        )

    for _ in range(rounds):
        updated: dict[int, str] = {}
        for atom in graph.atoms:
            surroundings = []
            for other in adjacency.get(atom.index, ()):
                if use_orders:
                    bond = graph.bond_between(atom.index, other)
                    order = (
                        "?" if bond is None or bond.order is None else f"{bond.order:g}"
                    )
                else:
                    order = "-"
                surroundings.append(f"{order}:{labels[other]}")
            surroundings.sort()
            digest = hashlib.sha256(
                (labels[atom.index] + "||" + ";".join(surroundings)).encode()
            ).hexdigest()[:16]
            updated[atom.index] = digest
        labels = updated
    return labels


def graph_hash(graph: MoleculeGraph) -> str:
    """A hash two graphs share only if they look identical to the refinement.

    Includes the bond-order multiset explicitly as well as the refined labels,
    because a graph whose orders are unknown must never hash equal to the same
    skeleton with orders assigned — they are different claims about the same
    atoms.
    """
    labels = canonical_atom_labels(graph)
    atom_part = sorted(labels.values())
    bond_part = sorted(
        f"{'?' if b.order is None else f'{b.order:g}'}"
        f"{'/ar' if b.aromatic else ''}"
        f"|{min(labels[b.a], labels[b.b])}|{max(labels[b.a], labels[b.b])}"
        for b in graph.bonds
        if b.a in labels and b.b in labels
    )
    payload = "\n".join(
        [
            f"formula={graph.formula}",
            f"formal_charge={graph.formal_charge}",
            f"orders_known={graph.has_bond_orders}",
            "atoms=" + ",".join(atom_part),
            "bonds=" + ",".join(bond_part),
        ]
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def atom_correspondence(
    left: MoleculeGraph, right: MoleculeGraph, *, compare_orders: bool = True
) -> dict[int, int] | None:
    """Match every atom of `left` to one of `right`, or refuse.

    `compare_orders=False` matches on the skeleton alone. Two callers ask two
    different questions of this function and they need different answers:

        "are these the same molecule?"        orders must agree
        "which atom is which, so I can
         transfer orders onto this one?"      orders must be ignored

    The second is `apply_chemistry`'s question, and comparing orders there fails
    every time by construction — the whole reason a chemistry file is being
    consulted is that the structure has no orders to compare.

    The check that makes `graph_hash` safe to act on. A hash says "these look
    the same"; this says "here is which atom is which", and without it there is
    no way to transfer a bond order, a charge or an atom type from one
    occurrence to another without risking putting it on the wrong atom.

    **Symmetry is matched, not refused.** The first version required each
    refined label to be unique and therefore could not map water onto water —
    its two hydrogens share a label. They share it because they are chemically
    interchangeable, which is exactly the case where either answer is right.
    Atoms sharing a label are paired in index order and the bond check below
    then confirms the whole assignment; a pairing that is wrong in any way that
    matters fails there.

    Returns None when no consistent assignment exists at all — different sizes,
    labels that do not match up, or bonds that disagree in order under the
    mapping. That is the case that must never be resolved by guessing.
    """
    if len(left.atoms) != len(right.atoms) or len(left.bonds) != len(right.bonds):
        return None

    left_labels = canonical_atom_labels(left, use_orders=compare_orders)
    right_labels = canonical_atom_labels(right, use_orders=compare_orders)

    by_label_right: dict[str, list[int]] = defaultdict(list)
    for index in sorted(right_labels):
        by_label_right[right_labels[index]].append(index)
    by_label_left: dict[str, list[int]] = defaultdict(list)
    for index in sorted(left_labels):
        by_label_left[left_labels[index]].append(index)

    if set(by_label_left) != set(by_label_right):
        return None

    mapping: dict[int, int] = {}
    for label, indices in by_label_left.items():
        partners = by_label_right[label]
        if len(indices) != len(partners):
            return None
        mapping.update(dict(zip(indices, partners)))

    if len(set(mapping.values())) != len(mapping):
        return None

    # And the bonds must agree under the mapping, not just the atoms. This is
    # what catches a symmetry pairing that happened to be inconsistent. When
    # orders are not being compared, the bond must still *exist* — the two
    # graphs have to describe the same connectivity either way.
    for bond in left.bonds:
        if bond.a not in mapping or bond.b not in mapping:
            return None
        partner = right.bond_between(mapping[bond.a], mapping[bond.b])
        if partner is None:
            return None
        if compare_orders and partner.order != bond.order:
            return None

    return mapping


def metal_coordination(
    atoms: list[GraphAtom], coordinates: list[tuple[float, float, float]],
    *, limit: float = 2.8,
) -> dict[int, list[int]]:
    """Which atoms each metal is close enough to be coordinating.

    Not bonds — `propose_bonds_from_geometry` deliberately emits none to a metal
    — but not nothing either. A Mg²⁺ 2.0 Å from four phosphate oxygens is a
    coordinated centre, and the difference between that and a free ion in bulk
    solvent decides whether the organic route is available and whether a bonded
    metal model is needed.

    2.8 Å is a generous first-shell cutoff: measured typical first-shell metal-
    oxygen distances run 1.9–2.4 Å, and the margin catches the longer contacts
    of the larger cations without reaching the second shell.

    Nitrogen, oxygen, sulfur and the halides are counted; carbon is not, because
    a metal-carbon contact at this range is either organometallic — which is
    blocked anyway — or an artefact of a crowded site.
    """
    donors = {"N", "O", "S", "P", "Cl", "Br", "I", "F", "Se"}
    contacts: dict[int, list[int]] = {}
    for i, atom in enumerate(atoms):
        if not atom.is_metal:
            continue
        xi, yi, zi = coordinates[i]
        near: list[int] = []
        for j, other in enumerate(atoms):
            if i == j or other.element.capitalize() not in donors:
                continue
            xj, yj, zj = coordinates[j]
            squared = (xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2
            if squared <= limit * limit:
                near.append(other.index)
        if near:
            contacts[atom.index] = sorted(near)
    return contacts


def propose_bonds_from_geometry(
    atoms: list[GraphAtom], coordinates: list[tuple[float, float, float]],
    *, tolerance: float = 0.45,
) -> list[GraphBond]:
    """Bonds two atoms are close enough to share. A proposal, with no orders.

    Every bond returned carries `order=None` and `BondEvidence.GEOMETRY`, which
    is what stops it being used where orders matter. The tolerance is the usual
    one — the sum of covalent radii plus 0.45 Å — and it is a heuristic that
    over-connects crowded sites and under-connects strained ones. It exists so
    a component with no other source can still be *described*, not so it can be
    parameterised.
    """
    # A uniform grid, not every pair.
    #
    # The first version compared every atom with every other one: 17,392 atoms
    # in a real tetramer is 151,232,136 pairs, and measured at 67 seconds of
    # pure Python. The desktop showed an empty viewport for that entire time
    # with a progress bar that did not move, which is indistinguishable from
    # the application having hung — and is what a user reported it as.
    #
    # Bonding is local, so only atoms within one cutoff can bond. Bucketing
    # into cells of that width and checking the 27 cells around each atom is
    # linear in the number of atoms and finds exactly the same bonds; the
    # equivalence is asserted in the tests against the pairwise version.
    if not atoms:
        return []

    present = {a.element.capitalize() for a in atoms}
    largest = max(
        (COVALENT_RADII[e] for e in present if e in COVALENT_RADII), default=0.0
    )
    if largest <= 0:
        return []
    cell = 2 * largest + tolerance

    buckets: dict[tuple[int, int, int], list[int]] = {}
    for index, (x, y, z) in enumerate(coordinates[: len(atoms)]):
        key = (int(x // cell), int(y // cell), int(z // cell))
        buckets.setdefault(key, []).append(index)

    neighbourhood = [
        (dx, dy, dz)
        for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
    ]

    bonds: list[GraphBond] = []
    for i, atom in enumerate(atoms):
        radius_i = COVALENT_RADII.get(atom.element.capitalize())
        if radius_i is None:
            continue
        # **A metal contact is not a covalent bond.** Measured: a Mg²⁺ sits
        # 1.9–2.1 Å from the phosphate oxygens it coordinates, which is inside
        # the covalent cutoff for Mg–O. Emitting a bond there fuses the metal
        # and the nucleotide into one "component", and the merged thing is then
        # classified as neither. Coordination is real and is modelled elsewhere
        # — as a metal centre, by the router's route E. It is not connectivity.
        if atom.is_metal:
            continue

        xi, yi, zi = coordinates[i]
        base = (int(xi // cell), int(yi // cell), int(zi // cell))
        for dx, dy, dz in neighbourhood:
            for j in buckets.get((base[0] + dx, base[1] + dy, base[2] + dz), ()):
                # `j > i` only, so each pair is considered once — the same rule
                # the pairwise loop used, kept so the output order is stable.
                if j <= i:
                    continue
                other = atoms[j]
                if other.is_metal:
                    continue
                if atom.is_hydrogen and other.is_hydrogen:
                    continue      # H–H is never a bond in a biomolecular file
                radius_j = COVALENT_RADII.get(other.element.capitalize())
                if radius_j is None:
                    continue
                xj, yj, zj = coordinates[j]
                limit = radius_i + radius_j + tolerance
                squared = (xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2
                if squared <= limit * limit:
                    bonds.append(
                        GraphBond(
                            a=atom.index, b=other.index,
                            order=None, evidence=BondEvidence.GEOMETRY,
                        )
                    )

    # The grid visits cells in dictionary order, so the bonds come out grouped
    # by cell rather than by atom. Sorting restores the pairwise version's order,
    # which the graph hash depends on being stable.
    bonds.sort(key=lambda b: (b.a, b.b))
    return bonds
