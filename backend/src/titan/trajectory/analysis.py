"""Trajectory metrics over frames: RMSD, RMSF, radius of gyration, and distance between two groups.

Like `coordination.py`, this module takes arrays, not files. Reading frames, mapping the user's selection to
topology indices and choosing a stride are the caller's job, which keeps the numerical part testable against
geometry whose answer is known by construction (`tests/test_trajectory_analysis.py`).

Every result carries the **definition it was computed under** and its **limitations**, because "RMSD 2.1 Å" means
nothing until you know which atoms were fitted, which were measured and against which frame.

Definitions
-----------
RMSD     per frame, after a rigid least-squares superposition (Kabsch, `titan.trajectory.superposition`, the
         convention checked against cpptraj) of the *fit* atoms onto the reference; the RMSD is then taken over the
         *measure* atoms with that same transform. The reference is the first sampled frame unless one is given.
         Fit atoms and measure atoms may differ (fit the core, measure a loop), which is why both are explicit.
RMSF     per atom, the root-mean-square deviation from that atom's mean position over the sampled frames, after every
         frame is fitted onto the first sampled frame through the fit atoms.
Rg       sqrt(Σ mᵢ|rᵢ − r_cm|² / Σ mᵢ); with no masses the atoms are weighted equally and the method says so.
Distance between the geometric centres of two atom groups; minimum-image when the frame has a periodic box.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from pydantic import BaseModel, Field

from titan.trajectory.imaging import UnitCell
from titan.trajectory.superposition import superpose

Frame = tuple[int, np.ndarray, "Sequence[float] | None"]


class Series(BaseModel):
    """One value per sampled frame, with the definition and its limits."""

    metric: str
    method: str
    unit: str
    frames: list[int] = Field(description="Source frame index of each sample")
    values: list[float]
    mean: float = 0.0
    std: float = 0.0
    minimum: float = 0.0
    maximum: float = 0.0
    #: Atoms the value is about: measured atoms for RMSD, the group atoms for Rg, both groups for distance.
    atom_count: int = 0
    limitations: list[str] = Field(default_factory=list)

    @property
    def sampled(self) -> int:
        return len(self.values)


class PerAtom(BaseModel):
    """One value per atom (RMSF), with the definition and its limits."""

    metric: str
    method: str
    unit: str
    atoms: list[int] = Field(description="Topology index of each atom, in the order of `values`")
    values: list[float]
    mean: float = 0.0
    maximum: float = 0.0
    frames_used: int = 0
    limitations: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------------- helpers


def _indices(name: str, atoms: Iterable[int]) -> np.ndarray:
    out = np.asarray(sorted(set(int(a) for a in atoms)), dtype=int)
    if out.size == 0:
        raise ValueError(f"{name}: no atoms to work on")
    return out


def _coords(index: int, coordinates, needed: int) -> np.ndarray:
    xyz = np.asarray(coordinates, dtype="f8")
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"frame {index}: coordinates must be N×3, got {xyz.shape}")
    if needed >= len(xyz):
        raise ValueError(
            f"frame {index} has {len(xyz)} atoms but the selection reaches atom {needed}: "
            "topology and trajectory disagree"
        )
    return xyz


def _transform(mobile_fit: np.ndarray, reference_fit: np.ndarray, frame_index: int):
    fit = superpose(mobile_fit, reference_fit)
    if not fit.determined or fit.blocking:
        raise ValueError(
            f"frame {frame_index}: the fitted atoms (n={len(mobile_fit)}) do not determine a rotation — "
            "they are collinear or fewer than three. Choose a fit selection that spans a volume, "
            "for example the protein backbone."
        )
    rotation = np.asarray(fit.rotation, dtype="f8")
    translation = np.asarray(fit.translation, dtype="f8")
    return rotation, translation


def _stats(values: list[float]) -> tuple[float, float, float, float]:
    array = np.asarray(values, dtype="f8")
    return float(array.mean()), float(array.std()), float(array.min()), float(array.max())


# ------------------------------------------------------------------------------------ RMSD


def rmsd_series(
    frames: Iterable[Frame],
    *,
    fit_atoms: Iterable[int],
    measure_atoms: Iterable[int],
    reference: np.ndarray | None = None,
    fit: bool = True,
) -> Series:
    """RMSD of `measure_atoms` per frame against the reference, optionally after fitting `fit_atoms`."""
    measure = _indices("measure selection", measure_atoms)
    fit_set = _indices("fit selection", fit_atoms) if fit else np.asarray([], dtype=int)
    reach = int(max(measure[-1], fit_set[-1] if fit_set.size else 0))

    ref = None if reference is None else np.asarray(reference, dtype="f8")
    indices: list[int] = []
    values: list[float] = []
    for index, coordinates, _box in frames:
        xyz = _coords(index, coordinates, reach)
        if ref is None:
            ref = xyz
        elif reach >= len(ref):
            raise ValueError(f"the reference has {len(ref)} atoms but the selection reaches atom {reach}: "
                             "topology and trajectory disagree")
        moving = xyz[measure]
        if fit:
            rotation, translation = _transform(xyz[fit_set], ref[fit_set], index)
            moving = moving @ rotation.T + translation
        values.append(float(np.sqrt(((moving - ref[measure]) ** 2).sum(axis=1).mean())))
        indices.append(int(index))

    if not values:
        raise ValueError("no frames were sampled")

    mean, std, low, high = _stats(values)
    basis = "the supplied reference" if reference is not None else "the first sampled frame"
    method = (
        f"RMSD of {measure.size} atoms against {basis}, after least-squares superposition (Kabsch, rigid) of "
        f"{fit_set.size} fit atoms" if fit else
        f"RMSD of {measure.size} atoms against {basis}, with no fitting (raw coordinates)"
    )
    return Series(
        metric="rmsd", method=method, unit="Å", frames=indices,
        values=[float(v) for v in values], mean=mean, std=std, minimum=low, maximum=high,
        atom_count=int(measure.size),
        limitations=[
            "RMSD depends on which atoms are fitted and which are measured; state both when quoting it",
            "coordinates are used as stored: a molecule broken across a periodic boundary inflates the value",
            "a rigid fit cannot separate a real conformational change from a flexible region that was fitted",
        ],
    )


# ------------------------------------------------------------------------------------ RMSF


def rmsf(frames: Iterable[Frame], *, atoms: Iterable[int], fit_atoms: Iterable[int]) -> PerAtom:
    """Per-atom fluctuation about the mean position, every frame first fitted onto the first sampled frame."""
    measure = _indices("measure selection", atoms)
    fit_set = _indices("fit selection", fit_atoms)
    reach = int(max(measure[-1], fit_set[-1]))

    reference: np.ndarray | None = None
    count = 0
    mean = np.zeros((measure.size, 3))
    m2 = np.zeros((measure.size, 3))
    for index, coordinates, _box in frames:
        xyz = _coords(index, coordinates, reach)
        if reference is None:
            reference = xyz
        rotation, translation = _transform(xyz[fit_set], reference[fit_set], index)
        placed = xyz[measure] @ rotation.T + translation
        count += 1
        delta = placed - mean                       # Welford: stable for long trajectories
        mean += delta / count
        m2 += delta * (placed - mean)

    if count == 0:
        raise ValueError("no frames were sampled")

    values = np.sqrt(m2.sum(axis=1) / count)
    return PerAtom(
        metric="rmsf",
        method=(f"RMSF of {measure.size} atoms about their mean position over {count} sampled frames, each frame "
                f"first fitted onto the first sampled frame through {fit_set.size} fit atoms (rigid Kabsch)"),
        unit="Å", atoms=[int(a) for a in measure], values=[float(v) for v in values],
        mean=float(values.mean()), maximum=float(values.max()), frames_used=count,
        limitations=[
            "the fit atoms define the frame of reference: flexible fit atoms hide motion in the measured ones",
            "sampling only some frames (stride) understates fast motion",
            "an RMSF from one short run is not a converged ensemble property",
        ],
    )


# --------------------------------------------------------------------- radius of gyration


def radius_of_gyration(
    frames: Iterable[Frame], *, atoms: Iterable[int], masses: Sequence[float] | None = None,
) -> Series:
    """Radius of gyration per frame; mass-weighted when `masses` (one per atom, in sorted atom order) is given."""
    group = _indices("group", atoms)
    weights = None
    if masses is not None:
        weights = np.asarray(masses, dtype="f8")
        if weights.shape != (group.size,):
            raise ValueError(f"{weights.size} masses for {group.size} atoms")
        if weights.sum() <= 0:
            raise ValueError("the masses sum to zero")

    indices: list[int] = []
    values: list[float] = []
    for index, coordinates, _box in frames:
        xyz = _coords(index, coordinates, int(group[-1]))[group]
        w = np.ones(group.size) if weights is None else weights
        centre = (xyz * w[:, None]).sum(axis=0) / w.sum()
        values.append(float(np.sqrt((w * ((xyz - centre) ** 2).sum(axis=1)).sum() / w.sum())))
        indices.append(int(index))

    if not values:
        raise ValueError("no frames were sampled")

    mean, std, low, high = _stats(values)
    return Series(
        metric="rg",
        method=(f"radius of gyration of {group.size} atoms, "
                + ("mass-weighted" if weights is not None else "geometric (equal weights)")),
        unit="Å", frames=indices, values=[float(v) for v in values], mean=mean, std=std,
        minimum=low, maximum=high, atom_count=int(group.size),
        limitations=[
            "coordinates are used as stored: a molecule broken across a periodic boundary inflates the value",
            "equal weights are not the physical Rg; pass masses when the comparison needs it"
            if weights is None else "masses come from the element table, not from the force field",
        ],
    )


# ------------------------------------------------------------------------------ distance


def distance_series(frames: Iterable[Frame], *, group_a: Iterable[int], group_b: Iterable[int]) -> Series:
    """Distance between the geometric centres of two atom groups, per frame."""
    a = _indices("group A", group_a)
    b = _indices("group B", group_b)
    reach = int(max(a[-1], b[-1]))

    indices: list[int] = []
    values: list[float] = []
    periodic = 0
    sampled = 0
    for index, coordinates, box in frames:
        xyz = _coords(index, coordinates, reach)
        delta = (xyz[b].mean(axis=0) - xyz[a].mean(axis=0)).reshape(1, 3)
        cell = UnitCell.from_box(box) if box is not None else None
        if cell is not None:
            delta = np.asarray(cell.minimum_image_with_shift(delta)[0]).reshape(1, 3)
            periodic += 1
        values.append(float(np.sqrt((delta ** 2).sum())))
        indices.append(int(index))
        sampled += 1

    if not values:
        raise ValueError("no frames were sampled")

    mean, std, low, high = _stats(values)
    return Series(
        metric="distance",
        method=(f"distance between the geometric centres of {a.size} and {b.size} atoms"
                + ("; minimum-image convention applied" if periodic else "; no periodic box")),
        unit="Å", frames=indices, values=[float(v) for v in values], mean=mean, std=std,
        minimum=low, maximum=high, atom_count=int(a.size + b.size),
        limitations=[
            "centre-to-centre: two large groups can be in contact while their centres are far apart",
            *(["no periodic box was available, so the raw distance is reported"] if periodic == 0 else []),
        ],
    )


# ------------------------------------------------------------------------------- hydrogen bonds

#: Same criterion as the static analysis (`workspace.analysis.hydrogen_bonds`), so a count over the trajectory and the bonds
#: drawn on one frame agree: heavy-atom donor–acceptor within this distance; with hydrogens, H···A at most 1 Å less and the
#: D–H···A angle at least `HBOND_ANGLE`.
HBOND_DISTANCE = 3.5
HBOND_ANGLE = 120.0
#: Atoms this many bonds apart or fewer are intramolecular geometry, not an interaction (see the static analysis for the case
#: that made this necessary: a residue's own backbone N and O sit 2.8 Å apart).
HBOND_EXCLUDED_PATH = 3
_ROW_CHUNK = 256


def _within_bonds(bonds: Iterable[tuple[int, int]], sources: np.ndarray, depth: int) -> dict[int, set[int]]:
    """For each source atom, every atom at most `depth` bonds away."""
    neighbours: dict[int, set[int]] = {}
    for i, j in bonds:
        neighbours.setdefault(int(i), set()).add(int(j))
        neighbours.setdefault(int(j), set()).add(int(i))
    reached: dict[int, set[int]] = {}
    for source in sources:
        source = int(source)
        seen, front = {source}, {source}
        for _ in range(depth):
            front = {n for atom in front for n in neighbours.get(atom, ())} - seen
            seen |= front
        seen.discard(source)
        reached[source] = seen
    return reached


def hbond_series(
    frames: Iterable[Frame], *, group_a: Iterable[int], group_b: Iterable[int], polar: Iterable[int],
    hydrogens: "dict[int, list[int]] | None" = None, bonds: Iterable[tuple[int, int]] = (),
    distance: float = HBOND_DISTANCE, angle: float = HBOND_ANGLE,
) -> Series:
    """How many hydrogen bonds join two atom groups, per frame.

    `polar` is the set of N, O, S and Se atoms (the only ones that take part). `hydrogens` maps a donor to its hydrogens; when
    it is given the angular criterion is used, otherwise only the heavy-atom distance, and the method says which. `bonds` lets
    the pairs a few bonds apart be left out. A pair is counted once, and either atom of it may be the donor.
    """
    a = _indices("group A", group_a)
    b = _indices("group B", group_b)
    polar_set = {int(p) for p in polar}
    a = np.asarray([i for i in a if int(i) in polar_set], dtype=int)
    b = np.asarray([i for i in b if int(i) in polar_set], dtype=int)
    donors = {int(k): [int(h) for h in v] for k, v in (hydrogens or {}).items() if v}
    use_hydrogens = bool(donors)
    h_limit = distance - 1.0
    excluded = _within_bonds(bonds, np.union1d(a, b), HBOND_EXCLUDED_PATH) if a.size and b.size else {}
    reach = int(max([*a.tolist(), *b.tolist(), *[h for v in donors.values() for h in v], 0]))

    indices: list[int] = []
    values: list[float] = []
    periodic = 0
    for index, coordinates, box in frames:
        xyz = _coords(index, coordinates, reach)
        cell = UnitCell.from_box(box) if box is not None else None
        if cell is not None:
            periodic += 1

        def separation(p: np.ndarray, q: np.ndarray) -> np.ndarray:
            delta = q - p
            if cell is not None:
                shape = delta.shape
                delta = np.asarray(cell.minimum_image_with_shift(delta.reshape(-1, 3))[0]).reshape(shape)
            return delta

        found: set[tuple[int, int]] = set()
        if a.size and b.size:
            for start in range(0, a.size, _ROW_CHUNK):
                rows = a[start:start + _ROW_CHUNK]
                delta = separation(xyz[rows][:, None, :], xyz[b][None, :, :])
                close = (delta * delta).sum(axis=2) <= distance * distance
                for r, c in zip(*np.nonzero(close)):
                    i, j = int(rows[r]), int(b[c])
                    if i == j or j in excluded.get(i, ()):
                        continue
                    key = (min(i, j), max(i, j))
                    if key in found:
                        continue
                    if use_hydrogens and not _donates(xyz, i, j, donors, separation, h_limit, angle) \
                            and not _donates(xyz, j, i, donors, separation, h_limit, angle):
                        continue
                    found.add(key)
        values.append(float(len(found)))
        indices.append(int(index))

    if not values:
        raise ValueError("no frames were sampled")
    mean, std, low, high = _stats(values)
    return Series(
        metric="hbonds",
        method=(
            (f"H···acceptor within {h_limit:g} Å and D–H···A above {angle:g}°" if use_hydrogens else
             f"heavy-atom donor–acceptor pairs of N, O, S or Se within {distance:g} Å; no hydrogens, so the angular "
             "criterion could not be applied")
            + f", between {a.size} and {b.size} polar atoms"
            + ("; minimum-image convention applied" if periodic else "; no periodic box")
        ),
        unit="bonds", frames=indices, values=values, mean=mean, std=std, minimum=low, maximum=high,
        atom_count=int(a.size + b.size),
        limitations=[
            "this is a geometric criterion, not an energetic one",
            *([] if use_hydrogens else ["without hydrogens donor and acceptor cannot be told apart: every polar pair in range counts"]),
            "pairs three bonds apart or fewer are excluded as intramolecular geometry" if bonds else
            "no bond list was given, so pairs a few bonds apart were not excluded",
        ],
    )


def _donates(xyz, donor, acceptor, donors, separation, h_limit, angle) -> bool:
    """Does one of `donor`'s hydrogens point at `acceptor` closely enough, and straight enough?"""
    for hydrogen in donors.get(donor, ()):
        to_acceptor = separation(xyz[hydrogen], xyz[acceptor])
        if float(np.sqrt((to_acceptor ** 2).sum())) > h_limit:
            continue
        to_donor = separation(xyz[hydrogen], xyz[donor])
        cosine = float((to_donor * to_acceptor).sum()
                       / max(np.linalg.norm(to_donor) * np.linalg.norm(to_acceptor), 1e-12))
        if np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))) >= angle:
            return True
    return False
