"""Periodicity: putting atoms in the image a human meant to look at.

A periodic simulation has no single correct position for an atom. Every image
`x + n_a·a + n_b·b + n_c·c` is the same atom, and the file stores whichever one
the integrator happened to produce. Imaging chooses among them. It is a choice
about *presentation*, and it changes distances, so it is recorded rather than
applied invisibly.

Three things were measured here rather than recalled, and two of them
contradicted what this module was first written to do.

**Fractional rounding is not the minimum image.** The obvious implementation —
convert to fractional coordinates, round, convert back — is exact for a
rectangular box and wrong for a truncated octahedron, which is what the PfPK2
system actually uses (a = b = c = 158.23 A, alpha = beta = gamma = 109.47). Over
5,000 random separations in a 40 A octahedral cell, rounding alone disagreed with
a brute-force image search **1,379 times**, overestimating the true distance by
up to **18 A** — nearly half a box length, and a visible teleport. Rounding
followed by a search over the 27 neighbouring images agreed with brute force in
5,000 cases out of 5,000, for both cell types. That is what `minimum_image` does.

**cpptraj's `autoimage` is a change of reference frame, not a repair.** It
centres an anchor molecule and images everything else relative to it, so an atom
that never moved in the file moves on screen. Measured: three K+ ions with
*identical* coordinates in two frames were displaced **17.005 A** by
`autoimage` because the solute had moved between them. Following an ion through
an autoimaged trajectory therefore shows motion the ion does not have.

**cpptraj treats ions as mobile.** Its `fixed` set defaults to non-solvent
non-ion molecules, so ions are imaged freely, one frame at a time, exactly like
water. For four K+ that are the object of study this is the wrong default, and
`NEAREST_IMAGE_TO_ALIGNMENT` exists because of it.

What this module does **not** claim: that `AUTOIMAGE_SOLUTE` reproduces cpptraj
`autoimage` bit for bit. It implements the stated rule — anchor the solute,
minimum-image every other molecule to it — which is autoimage's `mobile`
treatment applied uniformly. cpptraj additionally distinguishes `fixed`
molecules by orientation history under `byvec`, and `moveanchor` changes the
anchor per molecule. Those are not implemented and are not approximated.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic

#: How periodicity is handled before anything else happens.
PeriodicityMode = Literal[
    "none",
    "autoimage_solute",
    "nearest_image_to_alignment",
]

PERIODICITY_MODES: tuple[PeriodicityMode, ...] = (
    "none",
    "autoimage_solute",
    "nearest_image_to_alignment",
)

#: Modes that cannot run without box vectors.
PBC_DEPENDENT: frozenset[str] = frozenset(
    {"autoimage_solute", "nearest_image_to_alignment"}
)

#: Offsets searched after fractional rounding. Measured sufficient: see the
#: module docstring, and `tests/test_imaging.py::test_the_27_neighbour_search_is_exact`.
#:
#: Ordered by correction magnitude with `(0, 0, 0)` first, which is what makes
#: the tie-break deterministic: images that are equidistant keep the earliest
#: entry, so the answer is "the image nearest the one the file already stores".
_NEIGHBOURS = np.array(
    sorted(
        ((i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)),
        key=lambda n: (n[0] ** 2 + n[1] ** 2 + n[2] ** 2, n),
    ),
    dtype="f8",
)

#: Two images count as equidistant below this separation in squared angstrom.
#: A target on the half-box locus has two exact minima, and which one is picked
#: decides where the neighbour is *drawn* — the distance is the same either way.
TIE_TOLERANCE = 1e-9


class UnitCell(BaseModel, frozen=True):
    """A periodic cell, as MD toolkit stores it: three lengths and three angles."""

    lengths: tuple[float, float, float]
    angles: tuple[float, float, float]

    @classmethod
    def from_box(cls, box) -> "UnitCell | None":
        if box is None:
            return None
        values = [float(v) for v in np.asarray(box, dtype="f8").ravel()[:6]]
        if len(values) < 6 or any(v <= 0 for v in values[:3]):
            return None
        return cls(
            lengths=(values[0], values[1], values[2]),
            angles=(values[3], values[4], values[5]),
        )

    @property
    def is_orthorhombic(self) -> bool:
        return all(abs(a - 90.0) < 1e-6 for a in self.angles)

    @property
    def is_truncated_octahedron(self) -> bool:
        """The MD toolkit writes a truncated octahedron as 109.4712206 degrees throughout."""
        return all(abs(a - 109.4712206) < 1e-3 for a in self.angles)

    @property
    def shape_name(self) -> str:
        if self.is_orthorhombic:
            return "rectangular"
        if self.is_truncated_octahedron:
            return "truncated octahedron"
        return "triclinic"

    @property
    def vectors(self) -> np.ndarray:
        """Cell vectors as rows, in the standard lower-triangular setting.

        `a` along x, `b` in the xy plane, `c` completing the cell. This is the
        convention ParmEd and cpptraj both use; the alternative upper-triangular
        setting differs by a global rotation and would silently rotate every
        imaged structure.
        """
        a, b, c = self.lengths
        alpha, beta, gamma = (math.radians(v) for v in self.angles)
        cos_a, cos_b, cos_g = math.cos(alpha), math.cos(beta), math.cos(gamma)
        sin_g = math.sin(gamma)

        va = (a, 0.0, 0.0)
        vb = (b * cos_g, b * sin_g, 0.0)
        cx = c * cos_b
        cy = c * (cos_a - cos_b * cos_g) / sin_g
        cz_squared = c * c - cx * cx - cy * cy
        cz = math.sqrt(max(cz_squared, 0.0))
        return np.array([va, vb, (cx, cy, cz)], dtype="f8")

    @property
    def volume(self) -> float:
        return float(abs(np.linalg.det(self.vectors)))

    def describe(self) -> str:
        a, b, c = self.lengths
        return (
            f"{self.shape_name}, {a:.2f} x {b:.2f} x {c:.2f} A, "
            f"angles {self.angles[0]:.2f}/{self.angles[1]:.2f}/{self.angles[2]:.2f}"
        )

    # ------------------------------------------------------------- imaging

    def minimum_image(self, displacement) -> np.ndarray:
        """The shortest equivalent of one or more displacement vectors."""
        vector, _ = self.minimum_image_with_shift(displacement)
        return vector

    def minimum_image_with_shift(self, displacement):
        """The shortest equivalent vector, and which periodic replica gave it.

        Fractional rounding first, then a search over the 27 neighbouring
        images. The second step is not defensive padding: without it this is
        wrong for 28% of separations in the octahedral cell PfPK2 uses, by up to
        18 A. Cross-checked against cpptraj's own `distance` on both box shapes,
        agreeing to 5e-05 A — the precision of a float32 trajectory.

        The shift matters as much as the vector. A distance alone cannot say
        *where* to draw the neighbour, and drawing it at its stored position
        while reporting the imaged distance puts a label of 3 A on a pair that
        looks 150 A apart.

        Ties are resolved deterministically: `_NEIGHBOURS` is ordered with
        `(0, 0, 0)` first and a strict `<` keeps the earliest, so equidistant
        images resolve to the one nearest what the file stores. This is done in
        one pass per replica rather than one array of 27N vectors, because N is
        the whole topology — 275,126 atoms for PfPK2, where the wide form would
        allocate 178 MB per query.
        """
        vectors = self.vectors
        inverse = np.linalg.inv(vectors)
        d = np.atleast_2d(np.asarray(displacement, dtype="f8"))

        base = np.round(d @ inverse)
        wrapped = d - base @ vectors

        best_vector = wrapped
        best_square = (wrapped * wrapped).sum(axis=1)
        best_offset = np.zeros_like(base)

        if not self.is_orthorhombic:
            for offset in _NEIGHBOURS[1:]:          # (0,0,0) is already the base
                candidate = wrapped - offset @ vectors
                square = (candidate * candidate).sum(axis=1)
                better = square < best_square - TIE_TOLERANCE
                if not better.any():
                    continue
                best_vector = np.where(better[:, None], candidate, best_vector)
                best_square = np.where(better, square, best_square)
                best_offset = np.where(better[:, None], offset, best_offset)

        shift = base + best_offset
        if np.ndim(displacement) > 1:
            return best_vector, shift
        return best_vector[0], shift[0]

    def image_towards(self, points, anchor) -> np.ndarray:
        """Move `points` to whichever image sits closest to `anchor`."""
        origin = np.asarray(anchor, dtype="f8")
        p = np.atleast_2d(np.asarray(points, dtype="f8"))
        result = origin + self.minimum_image(p - origin)
        return result if np.ndim(points) > 1 else result[0]


class ImagingResult(BaseModel):
    """What imaging did, so the picture can be explained."""

    mode: PeriodicityMode = "none"
    applied: bool = False
    cell: UnitCell | None = None
    moved_molecules: int = 0
    moved_atoms: int = 0
    anchor_atom_count: int = 0
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    #: Never serialised; the coordinates are carried as an array.
    coordinates: object = Field(default=None, exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]


def missing_box_diagnostic(mode: PeriodicityMode) -> Diagnostic:
    """A PBC mode asked for on a trajectory that carries no box."""
    return Diagnostic(
        code="TRAJECTORY.NO_BOX_FOR_IMAGING",
        severity="error",
        title=f"'{mode}' needs box vectors and this trajectory has none",
        detail=(
            "Without a unit cell there is no way to tell a real 30 A jump from an "
            "atom leaving one side of the box and entering the other. Guessing a "
            "box from the coordinates would invent a periodicity the simulation "
            "may not have had, and every distance computed afterwards would "
            "inherit it."
        ),
        source="trajectory.imaging",
        hint=(
            "Use periodicity 'none' for a non-periodic trajectory, or supply a "
            "trajectory written with box information (`ntb` > 0)."
        ),
    )


def apply_imaging(
    coordinates,
    *,
    mode: PeriodicityMode,
    cell: UnitCell | None,
    molecules: list[list[int]] | None = None,
    anchor_atoms: list[int] | None = None,
    target_atoms: list[int] | None = None,
) -> ImagingResult:
    """Image one frame according to `mode`.

    `coordinates` is `(N, 3)` in **topology order**; `molecules`, `anchor_atoms`
    and `target_atoms` are topology atom indices, because that is the only
    identifier that means the same thing in every frame.
    """
    points = np.array(coordinates, dtype="f8", copy=True)
    result = ImagingResult(mode=mode, cell=cell, coordinates=points)

    if mode == "none":
        return result

    if cell is None:
        result.diagnostics.append(missing_box_diagnostic(mode))
        return result

    if not anchor_atoms:
        result.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.IMAGING_WITHOUT_ANCHOR",
                severity="error",
                title=f"'{mode}' needs an anchor selection and none was resolved",
                detail=(
                    "Imaging is relative: every mode here answers 'closest to "
                    "what?'. Without an anchor the question has no answer and the "
                    "result would be an arbitrary choice of image per atom."
                ),
                source="trajectory.imaging",
            )
        )
        return result

    anchor = points[np.asarray(anchor_atoms, dtype=np.int64)].mean(axis=0)
    result.anchor_atom_count = len(anchor_atoms)

    if mode == "nearest_image_to_alignment":
        # Only the followed atoms move. Everything else keeps the coordinates the
        # integrator wrote, so the global picture is untouched and only the thing
        # being watched is guaranteed not to be a box away.
        if not target_atoms:
            result.diagnostics.append(
                Diagnostic(
                    code="TRAJECTORY.IMAGING_WITHOUT_TARGET",
                    severity="error",
                    title="'nearest_image_to_alignment' needs a target",
                    detail="This mode reimages the followed atoms and nothing else.",
                    source="trajectory.imaging",
                )
            )
            return result
        indices = np.asarray(sorted(set(target_atoms)), dtype=np.int64)
        before = points[indices].copy()
        points[indices] = cell.image_towards(points[indices], anchor)
        moved = int((np.abs(points[indices] - before) > 1e-6).any(axis=1).sum())
        result.moved_atoms = moved
        result.moved_molecules = 1 if moved else 0
        result.applied = True
        return result

    # autoimage_solute: the anchor stays where the file put it, and every other
    # molecule is moved to its image closest to the anchor. Molecules move
    # whole, never atom by atom — imaging a bond across a boundary is what tears
    # a residue in half on screen.
    if not molecules:
        result.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.IMAGING_WITHOUT_MOLECULES",
                severity="error",
                title="'autoimage_solute' needs the molecule decomposition",
                detail=(
                    "Imaging atom by atom splits any molecule that straddles a "
                    "boundary: half the residue appears on the far side of the box."
                ),
                source="trajectory.imaging",
            )
        )
        return result

    anchor_set = set(anchor_atoms)
    moved_molecules = 0
    moved_atoms = 0
    for atoms in molecules:
        if not atoms or anchor_set.issuperset(atoms):
            continue
        indices = np.asarray(atoms, dtype=np.int64)
        centre = points[indices].mean(axis=0)
        shift = cell.minimum_image(centre - anchor) + anchor - centre
        if np.abs(shift).max() > 1e-6:
            points[indices] += shift
            moved_molecules += 1
            moved_atoms += len(atoms)

    result.moved_molecules = moved_molecules
    result.moved_atoms = moved_atoms
    result.applied = True
    return result


def molecule_partition(topology) -> list[list[int]]:
    """Topology atom indices grouped by connected molecule.

    Read from the bond graph rather than from residue boundaries: a protein is
    one molecule made of hundreds of residues, and imaging it per residue would
    scatter it across the box.
    """
    atom_count = len(topology.atoms)
    parent = list(range(atom_count))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for bond in topology.bonds:
        a, b = find(bond.atom1.idx), find(bond.atom2.idx)
        if a != b:
            parent[b] = a

    groups: dict[int, list[int]] = {}
    for index in range(atom_count):
        groups.setdefault(find(index), []).append(index)
    return list(groups.values())
