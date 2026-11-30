"""Distances between two atoms, in a periodic box.

The question "how far apart are these two atoms?" has a wrong answer that is
easy to compute and looks reasonable: subtract the stored coordinates. In a
periodic simulation the stored coordinates of a contacting pair can be 150 A
apart, because one of them was written on the far side of the box.

The order that gets it right is fixed:

    raw coordinates
      -> minimum image chosen in the *periodic* space
      -> minimum displacement vector
      -> optional rotation into the aligned space
      -> distance

**A rigid transform does not change a distance.** Alignment is a rotation and a
translation, and both preserve the norm of a difference vector: the translation
cancels in `B - A`, and a rotation is orthogonal. So

    ||d_imaged|| == ||R @ d_imaged||

exactly, and measuring after alignment is not a scientific error. What *is* an
error is choosing the periodic image after alignment: the box belongs to the
frame it was written in, and the aligned space is a rotated copy of it. Applying
`minimum_image` to aligned coordinates with the original cell asks the wrong
lattice. If a box were ever needed in the aligned space its vectors would have
to be rotated too — which is why this module images first and rotates second,
and never the reverse.

Quantities that *are* representation-dependent — absolute position, displacement
from the origin, orientation against the laboratory axes, accumulated path —
are deliberately not here. They are not invariant under the alignment, and
reporting them beside an invariant distance would suggest they were.

Cross-checked against cpptraj's own `distance`, which images by default
(`noimage` is the opt-out). Agreement is 4.8e-05 A on a truncated octahedron and
4.6e-05 A on a rectangular box — the precision of a float32 trajectory.
"""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.trajectory.imaging import UnitCell
from titan.trajectory.spaces import CoordinateSpace

#: Angstrom per unit. Lengths are floats — unlike time, no exactness argument
#: applies to a coordinate read from a float32 trajectory — but the unit is
#: still mandatory, because "6" could be angstrom or nanometre and the two
#: differ by a factor of ten in a number the user will act on.
LENGTH_UNITS: dict[str, float] = {
    "a": 1.0, "å": 1.0, "ang": 1.0, "angstrom": 1.0, "angstroms": 1.0,
    "nm": 10.0, "nanometre": 10.0, "nanometer": 10.0,
    "pm": 0.01, "picometre": 0.01, "picometer": 0.01,
}

_LENGTH = re.compile(r"^\s*(?P<value>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(?P<unit>[^\s\d]+)\s*$")


class LengthParseError(ValueError):
    pass


def parse_length(text: "str | float | int") -> float:
    """Parse `"6 Å"`, `"0.6 nm"`, `"6angstrom"` into angstrom.

    A bare number is refused, for the same reason `Time.parse` refuses one: the
    unit is the part that carries the meaning, and a silently assumed one is a
    radius ten times too large with no symptom other than more neighbours.
    """
    if isinstance(text, (int, float)):
        raise LengthParseError(
            f"{text!r} has no unit. Write it as a string with a unit, "
            'for example "6 Å" or "0.6 nm".'
        )
    match = _LENGTH.match(str(text))
    if match is None:
        raise LengthParseError(
            f"cannot read {text!r} as a length. Expected a number and a unit, "
            'for example "6 Å".'
        )
    unit = match.group("unit").lower()
    if unit not in LENGTH_UNITS:
        raise LengthParseError(
            f"unknown length unit {match.group('unit')!r}. "
            "Known: " + ", ".join(sorted({"Å", "nm", "pm"})) + "."
        )
    return float(match.group("value")) * LENGTH_UNITS[unit]


def format_length(angstrom: float) -> str:
    return f"{angstrom:.3f} Å"


class PeriodicDisplacement(BaseModel):
    """A separation vector, with the replica it was measured to."""

    vector: list[float]
    lattice_shift: list[int] = Field(
        description="Which periodic replica of the second atom was chosen"
    )
    distance: float
    imaged: bool = Field(
        default=False, description="False when there was no box to image against"
    )
    tied: bool = Field(
        default=False,
        description="Another replica is equidistant; which one is drawn is a "
                    "deterministic choice, not a physical fact",
    )

    @property
    def wrapped(self) -> bool:
        return any(self.lattice_shift)


def periodic_displacement(
    origin, target, cell: UnitCell | None
) -> PeriodicDisplacement:
    """`target - origin`, taken to the nearest periodic image of `target`.

    Without a cell this is a plain difference, reported as un-imaged rather than
    silently presented as a periodic result.
    """
    a = np.asarray(origin, dtype="f8")
    b = np.asarray(target, dtype="f8")
    raw = b - a

    if cell is None:
        return PeriodicDisplacement(
            vector=[float(v) for v in raw],
            lattice_shift=[0, 0, 0],
            distance=float(np.linalg.norm(raw)),
            imaged=False,
        )

    vector, shift = cell.minimum_image_with_shift(raw)
    distance = float(np.linalg.norm(vector))
    return PeriodicDisplacement(
        vector=[float(v) for v in vector],
        # The shift maps the stored position to the drawn one, so it is negated
        # relative to the wrap that was applied to the displacement.
        lattice_shift=[int(round(-v)) for v in np.atleast_1d(shift)],
        distance=distance,
        imaged=True,
        tied=_has_equidistant_replica(cell, vector, distance),
    )


def _has_equidistant_replica(cell: UnitCell, vector, distance: float) -> bool:
    """Whether some other replica is the same distance away.

    True on the half-box locus. It changes nothing about the distance and
    everything about *where the neighbour is drawn*, so it is reported rather
    than resolved silently.
    """
    if distance <= 0:
        return False
    vectors = cell.vectors
    v = np.asarray(vector, dtype="f8")
    for offset in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
        other = v - np.asarray(offset, dtype="f8") @ vectors
        if abs(float(np.linalg.norm(other)) - distance) < 1e-6:
            return True
    return False


class MeasurementProvenance(BaseModel):
    """How a number on screen was produced."""

    method: str = "minimum-image displacement"
    order: list[str] = Field(
        default_factory=lambda: [
            "raw coordinates",
            "minimum image in the periodic space",
            "minimum displacement vector",
            "optional rotation into the aligned space",
            "distance",
        ]
    )
    invariance: str = (
        "A rigid transform preserves distances: the alignment translation "
        "cancels in B - A and the rotation is orthogonal."
    )
    tie_break: str = (
        "Equidistant replicas resolve to the one nearest the image stored in "
        "the file; the correction offsets are searched with (0,0,0) first."
    )
    periodicity: str = "none"
    box: tuple[float, float, float, float, float, float] | None = None
    cell_shape: str | None = None
    reference_frame: int | None = None


class DistanceMeasurement(BaseModel):
    """One atom-to-atom distance, with everything needed to defend it."""

    frame_index: int
    source_frame_index: int
    time: str | None = None

    first_topology_atom_index: int
    second_topology_atom_index: int
    first_label: str = ""
    second_label: str = ""

    distance_angstrom: float = 0.0
    displacement_imaged: list[float] = Field(default_factory=list)
    displacement_aligned: list[float] | None = None
    lattice_shift: list[int] = Field(default_factory=lambda: [0, 0, 0])

    displayed_space: CoordinateSpace = "raw"
    periodicity: str = "none"
    imaged: bool = False
    tied: bool = False
    aligned_applied: bool = False

    granularity: Literal["atom"] = "atom"
    provenance: MeasurementProvenance = Field(default_factory=MeasurementProvenance)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    def describe(self) -> str:
        parts = [format_length(self.distance_angstrom)]
        if self.wrapped:
            parts.append(f"across the boundary {self.lattice_shift}")
        parts.append(self.displayed_space)
        return " · ".join(parts)

    @property
    def wrapped(self) -> bool:
        return any(self.lattice_shift)


def measure_distance(
    coordinates,
    first_topology_atom_index: int,
    second_topology_atom_index: int,
    *,
    cell: UnitCell | None,
    frame_index: int = 0,
    source_frame_index: int = 0,
    time: str | None = None,
    rotation=None,
    displayed_space: CoordinateSpace = "raw",
    periodicity: str = "none",
    lineage=None,
) -> DistanceMeasurement:
    """Distance between two atoms, imaged first and rotated second.

    `coordinates` is the frame in **topology order**; the two atoms are given by
    topology index, which is the only identifier that means the same thing in
    every frame and at every level of detail.

    `rotation` is the alignment matrix when the view is aligned. It is applied
    to the displacement for display only — the distance is already final before
    it is used, because a rotation cannot change a norm.
    """
    points = np.asarray(coordinates, dtype="f8")
    result = DistanceMeasurement(
        frame_index=frame_index,
        source_frame_index=source_frame_index,
        time=time,
        first_topology_atom_index=first_topology_atom_index,
        second_topology_atom_index=second_topology_atom_index,
        displayed_space=displayed_space,
        periodicity=periodicity,
    )

    count = points.shape[0]
    for index in (first_topology_atom_index, second_topology_atom_index):
        if not 0 <= index < count:
            result.diagnostics.append(
                Diagnostic(
                    code="MEASUREMENT.ATOM_OUT_OF_RANGE",
                    severity="critical",
                    title=f"Atom {index} is not in this frame",
                    detail=f"The frame carries {count:,} atoms.",
                    source="trajectory.measurement",
                )
            )
            return result

    if first_topology_atom_index == second_topology_atom_index:
        result.diagnostics.append(
            Diagnostic(
                code="MEASUREMENT.SAME_ATOM",
                severity="error",
                title="Both ends of the measurement are the same atom",
                detail="The distance would be zero by construction.",
                source="trajectory.measurement",
            )
        )
        return result

    if lineage is not None:
        first = lineage.atom_by_topology_index(first_topology_atom_index)
        second = lineage.atom_by_topology_index(second_topology_atom_index)
        result.first_label = first.label if first else ""
        result.second_label = second.label if second else ""

    displacement = periodic_displacement(
        points[first_topology_atom_index], points[second_topology_atom_index], cell
    )
    result.distance_angstrom = displacement.distance
    result.displacement_imaged = displacement.vector
    result.lattice_shift = displacement.lattice_shift
    result.imaged = displacement.imaged
    result.tied = displacement.tied

    if rotation is not None:
        matrix = np.asarray(rotation, dtype="f8")
        rotated = matrix @ np.asarray(displacement.vector, dtype="f8")
        result.displacement_aligned = [float(v) for v in rotated]
        result.aligned_applied = True

    result.provenance = MeasurementProvenance(
        periodicity=periodicity,
        box=None if cell is None else (*cell.lengths, *cell.angles),
        cell_shape=None if cell is None else cell.shape_name,
    )

    if cell is None:
        result.diagnostics.append(
            Diagnostic(
                code="MEASUREMENT.NO_PERIODIC_CORRECTION",
                severity="info",
                title="No box, so no periodic correction was applied",
                detail=(
                    "The distance is the plain Cartesian separation. For a "
                    "non-periodic simulation that is the whole answer; for a "
                    "periodic one written without box information it may be a "
                    "whole box too large, and nothing in the file can say which."
                ),
                source="trajectory.measurement",
            )
        )
    elif displacement.tied:
        result.diagnostics.append(
            Diagnostic(
                code="MEASUREMENT.EQUIDISTANT_REPLICA",
                severity="info",
                title="Two periodic images are the same distance away",
                detail=(
                    "The pair sits on the half-box locus. The distance is "
                    "unambiguous; which replica is *drawn* is a deterministic "
                    "choice — the image nearest the one stored in the file — and "
                    "it can differ between neighbouring frames, because each "
                    "frame is imaged on its own."
                ),
                source="trajectory.measurement",
            )
        )

    return result
