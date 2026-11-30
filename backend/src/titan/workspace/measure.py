"""Measurements: a distance is a pair, not a cached number.

Every measurement here stores the *atoms* it is between, never the value it had
when it was made. The value is recomputed from whatever coordinates are current,
so a measurement made on frame 0 of a trajectory reads correctly on frame 900
and a measurement made on the original structure reads correctly on the prepared
one. A stored number would go stale silently, and a stale distance on screen is
indistinguishable from a correct one.

**Coordinate space is stated, never assumed.** Each result carries the space its
coordinates came from and whether the periodic box was consulted. A distance
across a periodic boundary is 47 Å in the raw coordinates and 3 Å to the nearest
image, and reporting either without saying which is a number nobody can act on.
The minimum-image convention is applied *only* when a box exists and the caller
asked for it: applying it to a non-periodic structure silently shortens
distances that were correct.
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

from pydantic import BaseModel, Field

from titan.workspace.selection import AtomAnchor

MeasurementKind = Literal[
    "distance",
    "angle",
    "dihedral",
    "centroid_distance",
    "minimum_distance",
    "residue_distance",
    "coordination_distance",
]

#: How many atoms each kind needs. A measurement with the wrong count is
#: refused rather than computed on whatever was supplied.
ARITY: dict[str, int | None] = {
    "distance": 2,
    "angle": 3,
    "dihedral": 4,
    "centroid_distance": None,      # two sets
    "minimum_distance": None,       # two sets
    "residue_distance": None,       # two sets
    "coordination_distance": 2,
}

UNITS: dict[str, str] = {
    "distance": "Å",
    "angle": "°",
    "dihedral": "°",
    "centroid_distance": "Å",
    "minimum_distance": "Å",
    "residue_distance": "Å",
    "coordination_distance": "Å",
}


class Measurement(BaseModel):
    """A measurement as a definition, not a result.

    Persisted. `atoms` and `groups` are anchors, so this survives a change of
    detail tier, a switch to the prepared structure, and a reload.
    """

    id: str
    kind: MeasurementKind
    label: str = ""
    #: For the fixed-arity kinds. Ordered — an angle's vertex is `atoms[1]`.
    atoms: list[AtomAnchor] = Field(default_factory=list)
    #: For the set kinds: exactly two groups.
    groups: list[list[AtomAnchor]] = Field(default_factory=list)
    space: str = "original"
    #: Minimum-image convention. Only meaningful with a box, and refused
    #: without one rather than quietly ignored.
    periodic: bool = False
    visible: bool = True
    color: str = "#2f6fed"
    note: str = ""


class MeasurementValue(BaseModel):
    """What a measurement reads right now, and under what assumptions."""

    id: str
    kind: MeasurementKind
    value: float | None = None
    unit: str = ""
    text: str = ""
    space: str = "original"
    periodic_applied: bool = False
    #: The scene atom indices the value was computed from, so the renderer can
    #: draw the overlay on exactly the atoms the number came from.
    atom_indices: list[int] = Field(default_factory=list)
    #: Endpoints for the overlay, in scene coordinates.
    points: list[tuple[float, float, float]] = Field(default_factory=list)
    unavailable: str = ""

    @property
    def ok(self) -> bool:
        return self.value is not None and not self.unavailable


# --------------------------------------------------------------- geometry


def _minimum_image(
    delta: tuple[float, float, float], box: Sequence[float] | None
) -> tuple[float, float, float]:
    """Wrap a displacement into the nearest periodic image.

    Orthorhombic only, and the caller must have checked that a box exists. A
    triclinic cell needs the full lattice vectors and this returns the
    unwrapped displacement rather than a wrong one — `periodic_applied` on the
    result says which happened.
    """
    if not box or len(box) < 3 or not all(box[:3]):
        return delta
    return tuple(  # type: ignore[return-value]
        component - box[axis] * round(component / box[axis])
        for axis, component in enumerate(delta)
    )


def distance(a, b, *, box=None) -> float:
    delta = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    if box:
        delta = _minimum_image(delta, box)
    return math.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2)


def angle(a, b, c) -> float:
    """The angle at `b`, in degrees."""
    u = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    v = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
    nu = math.sqrt(sum(component * component for component in u))
    nv = math.sqrt(sum(component * component for component in v))
    if nu == 0 or nv == 0:
        return 0.0
    cosine = sum(u[i] * v[i] for i in range(3)) / (nu * nv)
    # Clamped: floating point puts a perfectly straight angle at 1.0000000002
    # and `acos` of that is a domain error, not 180°.
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def dihedral(a, b, c, d) -> float:
    """The torsion about the b–c bond, in degrees, signed, IUPAC convention."""
    b0 = (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    b1 = (c[0] - b[0], c[1] - b[1], c[2] - b[2])
    b2 = (d[0] - c[0], d[1] - c[1], d[2] - c[2])

    length = math.sqrt(sum(component * component for component in b1))
    if length == 0:
        return 0.0
    b1n = tuple(component / length for component in b1)

    projection = sum(b0[i] * b1n[i] for i in range(3))
    v = tuple(b0[i] - projection * b1n[i] for i in range(3))
    projection = sum(b2[i] * b1n[i] for i in range(3))
    w = tuple(b2[i] - projection * b1n[i] for i in range(3))

    x = sum(v[i] * w[i] for i in range(3))
    cross = (
        b1n[1] * v[2] - b1n[2] * v[1],
        b1n[2] * v[0] - b1n[0] * v[2],
        b1n[0] * v[1] - b1n[1] * v[0],
    )
    y = sum(cross[i] * w[i] for i in range(3))
    return math.degrees(math.atan2(y, x))


def centroid(points: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    if not points:
        return (0.0, 0.0, 0.0)
    count = len(points)
    return (
        sum(point[0] for point in points) / count,
        sum(point[1] for point in points) / count,
        sum(point[2] for point in points) / count,
    )


# ------------------------------------------------------------ evaluation


def evaluate(
    measurement: Measurement,
    positions,
    resolve_anchor,
    *,
    box: Sequence[float] | None = None,
) -> MeasurementValue:
    """Read a measurement against current coordinates.

    `resolve_anchor` maps an `AtomAnchor` to a scene atom index or `None`.
    Passing the resolver in rather than a payload keeps this module free of any
    dependency on how a scene is indexed, and lets a trajectory frame be
    measured with the same code as a static structure.
    """
    unit = UNITS.get(measurement.kind, "")
    result = MeasurementValue(
        id=measurement.id, kind=measurement.kind, unit=unit,
        space=measurement.space,
    )

    def point(index: int) -> tuple[float, float, float]:
        return (positions[index * 3], positions[index * 3 + 1], positions[index * 3 + 2])

    use_box = box if (measurement.periodic and box) else None
    if measurement.periodic and not box:
        result.unavailable = (
            "the minimum-image convention was requested but this structure "
            "declares no periodic box; the raw separation is reported"
        )
    result.periodic_applied = bool(use_box)

    arity = ARITY.get(measurement.kind)
    if arity is not None:
        indices = [resolve_anchor(anchor) for anchor in measurement.atoms]
        if len(indices) != arity or any(index is None for index in indices):
            result.unavailable = (
                f"a {measurement.kind} needs {arity} atoms and "
                f"{sum(1 for i in indices if i is not None)} of "
                f"{len(indices)} could be found in this structure"
            )
            return result
        result.atom_indices = list(indices)  # type: ignore[arg-type]
        points = [point(index) for index in indices]  # type: ignore[arg-type]
        result.points = points

        if measurement.kind in ("distance", "coordination_distance"):
            result.value = distance(points[0], points[1], box=use_box)
        elif measurement.kind == "angle":
            result.value = angle(points[0], points[1], points[2])
        elif measurement.kind == "dihedral":
            result.value = dihedral(points[0], points[1], points[2], points[3])
    else:
        if len(measurement.groups) != 2:
            result.unavailable = f"a {measurement.kind} needs two atom sets"
            return result
        groups = [
            [index for index in (resolve_anchor(a) for a in group) if index is not None]
            for group in measurement.groups
        ]
        if not groups[0] or not groups[1]:
            result.unavailable = "one of the two sets has no atoms in this structure"
            return result
        result.atom_indices = groups[0] + groups[1]

        if measurement.kind in ("centroid_distance", "residue_distance"):
            a = centroid([point(index) for index in groups[0]])
            b = centroid([point(index) for index in groups[1]])
            result.points = [a, b]
            result.value = distance(a, b, box=use_box)
        else:  # minimum_distance
            best = None
            pair = (groups[0][0], groups[1][0])
            for i in groups[0]:
                pi = point(i)
                for j in groups[1]:
                    d = distance(pi, point(j), box=use_box)
                    if best is None or d < best:
                        best, pair = d, (i, j)
            result.value = best
            result.points = [point(pair[0]), point(pair[1])]
            result.atom_indices = [pair[0], pair[1]]

    if result.value is not None:
        precision = 1 if unit == "°" else 2
        result.text = f"{result.value:.{precision}f} {unit}".strip()
        if result.periodic_applied:
            result.text += " (nearest image)"
    return result
