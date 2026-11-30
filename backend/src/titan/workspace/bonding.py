"""Connectivity from geometry, in linear time.

**The constraint that shapes this file is a measured one.** A previous proposal
bonded atoms by comparing every pair. At 17,000 atoms that is 1.4×10⁸
comparisons, which froze the application; at 275,000 it is 3.8×10¹⁰ and would
never have returned. Bonding here is O(N·k) where k is the mean occupancy of a
grid cell, and k is bounded by physics rather than by system size: atoms cannot
be closer than about 1 Å, so a 2.1 Å cell holds a small constant number of them
whether the system has a thousand atoms or a million.

Nothing about the algorithm may be changed in a way that reintroduces a pairwise
sweep. If a future edit needs "just this one extra check over all pairs", it
needs a second grid instead.

**What is bonded, and what is deliberately not.**

Covalent bonds are inferred from the sum of covalent radii with a tolerance.
That is a general rule keyed on the *element*, which is why it works for a
protein, an oligonucleotide, a lipid tail, a glycan, an unseen cofactor and a
modified residue alike. There is no residue-name table anywhere in this module,
and there must never be one: a bonding rule that recognises names bonds the
structures its author had and silently draws nothing for the next depositor's.

Metals and monatomic ions are **not** bonded. A zinc 2.1 Å from four cysteine
sulfurs is within any distance criterion, but drawing four sticks asserts four
covalent bonds, which is a chemical claim this module has no basis for. Metal
contacts are reported by `analysis.coordination` as coordination — measured,
labelled as coordination, and drawn differently. The blind spot is stated in
`test_workspace_bonding.py` so nobody "fixes" it.

**Bond orders are not invented.** Distance geometry distinguishes a bond from a
non-bond; it does not distinguish a single from a double reliably enough to
draw. Every bond produced here carries `order=0` meaning *unknown*, and
`source="geometry"`. When a component's chemistry is known from a file that
declares orders — SDF, MOL2 with a real bond block — `apply_declared_orders`
overwrites them and changes the source. The 2D depiction refuses to draw
aromaticity from a geometry-sourced bond for exactly this reason.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

from pydantic import BaseModel, Field

#: Covalent radii in ångström, by element symbol, upper case.
#:
#: Cordero et al. (2008) *Dalton Trans.* 2832, the consensus set most structural
#: software uses. This is a physical constant table — a vocabulary of the
#: elements, not a decision about any particular molecule — and it is the reason
#: this module needs no residue names.
COVALENT_RADII: dict[str, float] = {
    "H": 0.31, "D": 0.31, "HE": 0.28,
    "LI": 1.28, "BE": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66,
    "F": 0.57, "NE": 0.58,
    "NA": 1.66, "MG": 1.41, "AL": 1.21, "SI": 1.11, "P": 1.07, "S": 1.05,
    "CL": 1.02, "AR": 1.06,
    "K": 2.03, "CA": 1.76, "SC": 1.70, "TI": 1.60, "V": 1.53, "CR": 1.39,
    "MN": 1.39, "FE": 1.32, "CO": 1.26, "NI": 1.24, "CU": 1.32, "ZN": 1.22,
    "GA": 1.22, "GE": 1.20, "AS": 1.19, "SE": 1.20, "BR": 1.20, "KR": 1.16,
    "RB": 2.20, "SR": 1.95, "Y": 1.90, "ZR": 1.75, "NB": 1.64, "MO": 1.54,
    "TC": 1.47, "RU": 1.46, "RH": 1.42, "PD": 1.39, "AG": 1.45, "CD": 1.44,
    "IN": 1.42, "SN": 1.39, "SB": 1.39, "TE": 1.38, "I": 1.39, "XE": 1.40,
    "CS": 2.44, "BA": 2.15, "LA": 2.07, "CE": 2.04, "PR": 2.03, "ND": 2.01,
    "SM": 1.98, "EU": 1.98, "GD": 1.96, "TB": 1.94, "DY": 1.92, "HO": 1.92,
    "ER": 1.89, "TM": 1.90, "YB": 1.87, "LU": 1.87, "HF": 1.75, "TA": 1.70,
    "W": 1.62, "RE": 1.51, "OS": 1.44, "IR": 1.41, "PT": 1.36, "AU": 1.36,
    "HG": 1.32, "TL": 1.45, "PB": 1.46, "BI": 1.48, "PO": 1.40, "AT": 1.50,
    "RN": 1.50, "FR": 2.60, "RA": 2.21, "AC": 2.15, "TH": 2.06, "PA": 2.00,
    "U": 1.96, "NP": 1.90, "PU": 1.87,
}

#: Elements never bonded by distance: monatomic cations and the noble gases.
#:
#: Keyed on the element, never on a residue name. A magnesium is a magnesium
#: whether the file calls the residue MG, MG2, or something the depositor
#: invented; and the same element inside a porphyrin is still not something to
#: draw four covalent sticks from without chemistry that says so.
#:
#: Halides are absent from this set on purpose: chlorine is a chloride ion in
#: one structure and a covalently bound substituent in the next, and only the
#: distance tells them apart. A lone Cl⁻ has no neighbour within 1.8 Å, so it
#: acquires no bonds anyway — the geometry decides, not a list.
NON_BONDING_ELEMENTS: frozenset[str] = frozenset({
    "LI", "NA", "K", "RB", "CS", "FR",
    "BE", "MG", "CA", "SR", "BA", "RA",
    "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN",
    "Y", "ZR", "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD",
    "LA", "CE", "PR", "ND", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM",
    "YB", "LU", "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG",
    "AL", "GA", "IN", "TL", "SN", "PB", "BI",
    "HE", "NE", "AR", "KR", "XE", "RN",
})

#: Slack added to the sum of covalent radii before a pair counts as bonded.
#:
#: 0.45 Å is the value that survives real crystallographic coordinates: a C–C
#: bond is 1.52 Å against a 1.52 Å radius sum, but strained rings, low-resolution
#: models and hydrogens placed by a builder land further out. Tighter than this
#: and glycosidic and phosphodiester linkages start dropping out; looser and
#: stacked aromatic rings start acquiring bonds between them.
BOND_TOLERANCE = 0.45

#: Below this, two atoms are the same atom recorded twice — an altloc pair
#: written without codes, or a duplicated record. Bonding them draws a
#: zero-length stick and, worse, hides the duplication.
MINIMUM_SEPARATION = 0.4

#: The largest bond this module will consider, and therefore the grid cell size.
#:
#: Two atoms further apart than this cannot bond under any radius pair in the
#: table (the largest realistic organic sum plus tolerance), so a 3.0 Å cell
#: with a 27-cell neighbourhood is guaranteed to see every candidate.
MAX_BOND_LENGTH = 3.0


class Bond(BaseModel, frozen=True):
    """One bond between two atom indices, with where the claim came from."""

    i: int
    j: int
    order: int = Field(
        default=0,
        description="0 = unknown. Geometry cannot tell a single from a double.",
    )
    aromatic: bool = False
    source: str = Field(
        default="geometry",
        description="geometry | declared | template — never guessed silently",
    )

    @property
    def order_known(self) -> bool:
        return self.source != "geometry" and self.order > 0


class BondSet(BaseModel):
    """Every bond found, plus what was refused and why."""

    bonds: list[Bond] = Field(default_factory=list)
    #: Atoms excluded from bonding because their element never bonds by
    #: distance. Counted so the interface can say "4 metal sites, shown as
    #: coordination" instead of silently drawing nothing.
    non_bonding_atoms: list[int] = Field(default_factory=list)
    #: Pairs closer than `MINIMUM_SEPARATION`. Almost always duplicate records.
    coincident_pairs: int = 0
    #: True when every bond in the set came from geometry, so no order is known.
    orders_known: bool = False

    def as_index_pairs(self) -> list[int]:
        """Flat `[i0, j0, i1, j1, ...]`, ready for a Uint32Array."""
        flat: list[int] = []
        for bond in self.bonds:
            flat.append(bond.i)
            flat.append(bond.j)
        return flat


class SpatialGrid:
    """A uniform grid over points, keyed by integer cell.

    Separate from `structure.detectors.SpatialIndex` and deliberately so: that
    one indexes `(Residue, Atom)` object pairs and skips hydrogens, which is
    right for chemical detectors and wrong here. Bonding needs every atom
    including hydrogens, and it needs *indices* rather than objects — building
    275,000 tuples of pydantic models to throw them away is most of the cost of
    the operation.
    """

    __slots__ = ("cell", "_cells", "_xs", "_ys", "_zs")

    def __init__(
        self,
        xs: Sequence[float],
        ys: Sequence[float],
        zs: Sequence[float],
        cell: float = MAX_BOND_LENGTH,
    ) -> None:
        self.cell = cell
        self._xs, self._ys, self._zs = xs, ys, zs
        cells: dict[tuple[int, int, int], list[int]] = {}
        inverse = 1.0 / cell
        for index in range(len(xs)):
            key = (
                math.floor(xs[index] * inverse),
                math.floor(ys[index] * inverse),
                math.floor(zs[index] * inverse),
            )
            bucket = cells.get(key)
            if bucket is None:
                cells[key] = [index]
            else:
                bucket.append(index)
        self._cells = cells

    def cell_of(self, index: int) -> tuple[int, int, int]:
        inverse = 1.0 / self.cell
        return (
            math.floor(self._xs[index] * inverse),
            math.floor(self._ys[index] * inverse),
            math.floor(self._zs[index] * inverse),
        )

    def neighbours(self, index: int) -> Iterable[int]:
        """Every index in the 27 cells around `index`, including itself."""
        cx, cy, cz = self.cell_of(index)
        cells = self._cells
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    bucket = cells.get((cx + dx, cy + dy, cz + dz))
                    if bucket is not None:
                        yield from bucket

    def within(self, x: float, y: float, z: float, radius: float) -> list[int]:
        """Indices within `radius` of a point. Span scales with the radius."""
        inverse = 1.0 / self.cell
        cx, cy, cz = math.floor(x * inverse), math.floor(y * inverse), math.floor(z * inverse)
        span = int(math.ceil(radius / self.cell))
        squared = radius * radius
        xs, ys, zs = self._xs, self._ys, self._zs
        found: list[int] = []
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for dz in range(-span, span + 1):
                    for index in self._cells.get((cx + dx, cy + dy, cz + dz), ()):
                        ex, ey, ez = xs[index] - x, ys[index] - y, zs[index] - z
                        if ex * ex + ey * ey + ez * ez <= squared:
                            found.append(index)
        return found


def covalent_radius(element: str) -> float:
    """Radius for an element symbol, with a neutral default for the unknown.

    An unrecognised symbol gets carbon's radius rather than zero. Zero would
    make every atom of that element bond to nothing, which draws an unfamiliar
    residue as a cloud of disconnected dots and looks exactly like a structure
    with no connectivity — the wrong answer, presented confidently.
    """
    return COVALENT_RADII.get(element.strip().upper(), 0.76)


def infer_bonds(
    xs: Sequence[float],
    ys: Sequence[float],
    zs: Sequence[float],
    elements: Sequence[str],
    *,
    tolerance: float = BOND_TOLERANCE,
    altlocs: Sequence[int] | None = None,
    cancel=None,
) -> BondSet:
    """Bond a coordinate set by covalent radii, on a uniform grid.

    Linear in the number of atoms. See the module docstring for why that is not
    negotiable.

    `altlocs` is one integer per atom, 0 meaning no alternate location. Two
    atoms in *different* named alternate locations are never bonded to each
    other, and the reason is measured: without this rule a residue modelled in
    two conformations bonds each copy of every atom to both copies of its
    neighbours, so its CA came out with six bonds instead of four. That then
    propagated — the valence analysis reported a defect, the clash analysis
    reported overlaps, and every one of those findings was an artefact of the
    bonding rule rather than anything about the structure. An unlabelled atom
    bonds to everything, because that is what a shared backbone is.
    """
    count = len(xs)
    result = BondSet()
    if count == 0:
        return result

    upper = [element.strip().upper() for element in elements]
    radii = [covalent_radius(symbol) for symbol in upper]
    inert = [symbol in NON_BONDING_ELEMENTS for symbol in upper]
    result.non_bonding_atoms = [i for i in range(count) if inert[i]]

    grid = SpatialGrid(xs, ys, zs)
    bonds: list[Bond] = []
    coincident = 0
    minimum_squared = MINIMUM_SEPARATION * MINIMUM_SEPARATION

    for i in range(count):
        if cancel is not None and (i & 0x3FFF) == 0:
            # Every 16,384 atoms. Frequent enough that Cancel is honoured in
            # milliseconds, rare enough that the check is free.
            cancel.raise_if_cancelled()
        if inert[i]:
            continue
        xi, yi, zi, ri = xs[i], ys[i], zs[i], radii[i]
        ai = altlocs[i] if altlocs is not None else 0
        for j in grid.neighbours(i):
            # `j > i` alone deduplicates and halves the work. It also removes
            # the self pair without a comparison.
            if j <= i or inert[j]:
                continue
            if altlocs is not None:
                aj = altlocs[j]
                if ai and aj and ai != aj:
                    continue
            dx, dy, dz = xs[j] - xi, ys[j] - yi, zs[j] - zi
            squared = dx * dx + dy * dy + dz * dz
            if squared < minimum_squared:
                coincident += 1
                continue
            limit = ri + radii[j] + tolerance
            if squared <= limit * limit:
                bonds.append(Bond(i=i, j=j))

    result.bonds = bonds
    result.coincident_pairs = coincident
    result.orders_known = False
    return result


def apply_declared_orders(
    bonds: BondSet,
    declared: dict[tuple[int, int], tuple[int, bool]],
) -> BondSet:
    """Replace geometric orders with ones a chemistry file actually declared.

    `declared` maps an unordered atom-index pair to `(order, aromatic)`. Only
    pairs the geometry also found are updated: a declared bond between atoms
    that are 6 Å apart in this structure means the mapping is wrong, and
    drawing it would hide that.
    """
    index = {(min(i, j), max(i, j)): value for (i, j), value in declared.items()}
    updated: list[Bond] = []
    matched = 0
    for bond in bonds.bonds:
        key = (min(bond.i, bond.j), max(bond.i, bond.j))
        if key in index:
            order, aromatic = index[key]
            updated.append(
                bond.model_copy(
                    update={"order": order, "aromatic": aromatic, "source": "declared"}
                )
            )
            matched += 1
        else:
            updated.append(bond)
    return bonds.model_copy(
        update={
            "bonds": updated,
            # Only true when *every* bond is accounted for. A component with
            # nine declared bonds out of eleven still cannot be drawn with
            # confident double bonds, and the depiction checks this flag.
            "orders_known": matched == len(updated) and matched > 0,
        }
    )
