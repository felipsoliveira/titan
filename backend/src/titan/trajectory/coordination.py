"""Water coordination of a site, frame by frame.

"How many waters coordinate this ion / residue / ligand, and do they stay?" is
the question a person asks when they look at a trajectory, and the answer is a
**time series with a stated definition**, not a number.

The definition, written into every result:

    a water is coordinating in a frame when its oxygen is within `radius` of
    any atom of the site, measured through the minimum-image convention when
    the frame has a periodic box.

`radius` is a parameter, never a default the reader cannot see. 2.4–2.8 Å is a
typical first-shell cutoff for a metal ion and 3.2–3.5 Å for hydrogen-bond-range
polar atoms; they give different numbers for the same trajectory, and both are
right about different questions.

The search is exact and brute force over `waters × site atoms` per frame. Site
atoms are capped so a "site" of a whole chain is refused instead of quietly
costing minutes — a coordination number for 3,000 atoms is not a coordination
number anyone can read.

This module takes arrays, not files. Reading the trajectory, mapping the
user's selection to topology indices and finding the water oxygens are the
caller's job, which keeps the numerical part testable against geometry whose
answer is known by construction.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from pydantic import BaseModel, Field

from titan.trajectory.imaging import UnitCell

MAX_SITE_ATOMS = 64
MAX_RADIUS_ANGSTROM = 8.0


class CoordinationSeries(BaseModel):
    """The result, with the definition it was computed under."""

    method: str
    radius_angstrom: float
    site_atoms: int
    water_oxygens: int
    periodic: bool
    frames: list[int] = Field(description="Source frame index of each sample")
    counts: list[int] = Field(description="Coordinating waters in each sampled frame")

    mean: float = 0.0
    std: float = 0.0
    minimum: int = 0
    maximum: int = 0
    #: How many frames had exactly n waters, keyed by n.
    histogram: dict[int, int] = Field(default_factory=dict)
    #: The waters that spent the longest within the radius, by topology index of
    #: the oxygen: `(topology_index, fraction_of_frames)`.
    most_persistent: list[tuple[int, float]] = Field(default_factory=list)
    #: Distinct waters that were ever coordinating — exchange makes this larger
    #: than the maximum count.
    distinct_waters: int = 0
    limitations: list[str] = Field(default_factory=list)

    @property
    def sampled(self) -> int:
        return len(self.counts)


def water_coordination(
    frames: Iterable[tuple[int, np.ndarray, Sequence[float] | None]],
    *,
    site_atoms: Sequence[int],
    water_oxygens: Sequence[int],
    radius: float,
    top: int = 5,
) -> CoordinationSeries:
    """Coordination of `site_atoms` by `water_oxygens` over `frames`.

    `frames` yields `(source_frame_index, coordinates[N, 3], box6_or_None)` with
    coordinates in topology order. Indices are topology indices.
    """
    site = np.asarray(sorted(set(int(a) for a in site_atoms)), dtype=int)
    oxygens = np.asarray(sorted(set(int(a) for a in water_oxygens)), dtype=int)

    if site.size == 0:
        raise ValueError("the site has no atoms")
    if site.size > MAX_SITE_ATOMS:
        raise ValueError(
            f"the site has {site.size} atoms; coordination is defined for sites of at most "
            f"{MAX_SITE_ATOMS}. Select a residue, an ion or a ligand rather than a chain."
        )
    if oxygens.size == 0:
        raise ValueError("the structure has no water oxygens to count")
    if not 0 < radius <= MAX_RADIUS_ANGSTROM:
        raise ValueError(f"radius must be in (0, {MAX_RADIUS_ANGSTROM}] Å, got {radius}")

    indices: list[int] = []
    counts: list[int] = []
    seen = np.zeros(oxygens.size, dtype=np.int64)
    periodic_frames = 0
    sampled = 0

    for index, coordinates, box in frames:
        xyz = np.asarray(coordinates, dtype="f8")
        if xyz.ndim != 2 or xyz.shape[1] != 3:
            raise ValueError(f"frame {index}: coordinates must be N×3, got {xyz.shape}")
        if oxygens[-1] >= len(xyz) or site[-1] >= len(xyz):
            raise ValueError(
                f"frame {index} has {len(xyz)} atoms but the selection reaches atom "
                f"{max(oxygens[-1], site[-1])}: topology and trajectory disagree"
            )

        delta = xyz[oxygens][:, None, :] - xyz[site][None, :, :]  # (W, S, 3)
        cell = UnitCell.from_box(box) if box is not None else None
        if cell is not None:
            flat = delta.reshape(-1, 3)
            imaged = cell.minimum_image_with_shift(flat)[0]
            delta = np.asarray(imaged).reshape(delta.shape)
            periodic_frames += 1
        nearest = np.sqrt((delta * delta).sum(axis=2)).min(axis=1)  # (W,)
        inside = nearest <= radius

        indices.append(int(index))
        counts.append(int(inside.sum()))
        seen += inside
        sampled += 1

    if sampled == 0:
        raise ValueError("no frames were sampled")

    array = np.asarray(counts)
    histogram: dict[int, int] = {}
    for value in counts:
        histogram[value] = histogram.get(value, 0) + 1

    order = np.argsort(-seen, kind="stable")
    persistent = [
        (int(oxygens[i]), round(float(seen[i]) / sampled, 4))
        for i in order[:top] if seen[i] > 0
    ]

    limitations = [
        "the criterion is distance only; orientation of the water (hydrogen-bond geometry) "
        "is not considered",
        "counts are per sampled frame; a water that leaves and returns is counted in each "
        "frame it is inside, and `distinct_waters` counts how many different waters ever were",
    ]
    if periodic_frames == 0:
        limitations.append(
            "no periodic box was available, so distances are raw — a water on the far side "
            "of the box would be missed"
        )

    return CoordinationSeries(
        method=(
            f"water oxygens within {radius:g} Å of any of {site.size} site atoms"
            + ("; minimum-image convention applied" if periodic_frames else "; no periodic box")
        ),
        radius_angstrom=float(radius), site_atoms=int(site.size),
        water_oxygens=int(oxygens.size), periodic=periodic_frames == sampled,
        frames=indices, counts=counts,
        mean=round(float(array.mean()), 3), std=round(float(array.std()), 3),
        minimum=int(array.min()), maximum=int(array.max()),
        histogram=dict(sorted(histogram.items())),
        most_persistent=persistent,
        distinct_waters=int((seen > 0).sum()),
        limitations=limitations,
    )
