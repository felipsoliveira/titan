"""Reading trajectories, one frame at a time.

Two constraints shape this module.

**Frames are never all loaded.** A 50 ns production of this tetramer is 3.3 GB;
`parmed.load_file` on it would read every frame into memory before the first one
could be drawn. Access is by index, and the file stays open.

**A frame is coordinates, nothing else.** The topology, the identities, the
element colours and the bonds are established once. What changes between frames
is an array of `N × 3` floats in topology order, and `topology_atom_index` is
the position in it. Names and residue numbers never enter the animation path —
they belong in the Inspector, where a human reads them.

Compatibility is checked before anything is displayed. A trajectory whose atom
count does not match the topology is not "mostly right": every coordinate after
the first mismatch belongs to a different atom, and the picture would be
confidently wrong in a way no error message ever announces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Literal

import numpy as np
from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.protocol.units import Time

TrajectoryFormat = Literal["netcdf", "mdcrd", "dcd", "restart", "unknown"]

_SUFFIXES: dict[str, TrajectoryFormat] = {
    ".nc": "netcdf",
    ".netcdf": "netcdf",
    ".ncdf": "netcdf",
    ".mdcrd": "mdcrd",
    ".crd": "mdcrd",
    ".trj": "mdcrd",
    ".dcd": "dcd",
    ".rst7": "restart",
    ".ncrst": "restart",
}


class TrajectoryMetadata(BaseModel):
    """What a trajectory is, before any frame is read."""

    path: Path
    format: TrajectoryFormat = "unknown"
    frame_count: int = 0
    atom_count: int = 0
    has_box: bool = False
    has_velocities: bool = False

    #: Physical time. Not stored in most trajectory files — it comes from the
    #: protocol that produced them, so it is supplied rather than guessed.
    frame_interval: Time | None = None
    start_time: Time | None = None

    @property
    def total_time(self) -> Time | None:
        if self.frame_interval is None or self.frame_count == 0:
            return None
        return self.frame_interval * (self.frame_count - 1)

    def time_of(self, frame: int) -> Time | None:
        """Physical time of a frame, when the interval is known."""
        if self.frame_interval is None:
            return None
        start = self.start_time or Time(0)
        return start + self.frame_interval * frame

    def describe(self) -> str:
        parts = [f"{self.frame_count:,} frames", f"{self.atom_count:,} atoms"]
        total = self.total_time
        if total is not None:
            parts.append(f"{total.format()}")
            parts.append(f"every {self.frame_interval.format()}")
        return " · ".join(parts)


class Frame(BaseModel):
    """One frame: coordinates in topology order, and nothing else."""

    index: int
    time: Time | None = None
    box: tuple[float, float, float, float, float, float] | None = None

    #: Excluded from serialisation on purpose — a frame reaches the interface as
    #: a binary buffer, never as JSON numbers.
    coordinates: object = Field(default=None, exclude=True)

    model_config = {"arbitrary_types_allowed": True}

    @property
    def atom_count(self) -> int:
        return 0 if self.coordinates is None else len(self.coordinates)

    def to_float32(self) -> bytes:
        """The wire form: little-endian float32, x/y/z interleaved."""
        array = np.ascontiguousarray(self.coordinates, dtype="<f4")
        return array.tobytes()

    def position(self, topology_atom_index: int) -> tuple[float, float, float]:
        row = self.coordinates[topology_atom_index]
        return (float(row[0]), float(row[1]), float(row[2]))


class TrajectoryReader:
    """Lazy, index-addressed access to a trajectory."""

    def __init__(
        self,
        path: Path | str,
        *,
        frame_interval: Time | None = None,
        start_time: Time | None = None,
    ) -> None:
        self.path = Path(path)
        self._handle = None
        self._coordinates = None
        self._box = None
        self.metadata = TrajectoryMetadata(
            path=self.path,
            format=_SUFFIXES.get(self.path.suffix.lower(), "unknown"),
            frame_interval=frame_interval,
            start_time=start_time,
        )
        self._open()

    # ------------------------------------------------------------- opening

    def _open(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(self.path)

        if self.metadata.format == "netcdf":
            self._open_netcdf()
        else:
            self._open_generic()

    def _open_netcdf(self) -> None:
        """MD toolkit NetCDF, read through ParmEd's own reader.

        The variable is a memory-mapped array: `coordinates[i]` reads one
        frame's worth of the file, not the whole trajectory.
        """
        from parmed.amber import NetCDFTraj

        handle = NetCDFTraj.open_old(str(self.path))
        self._handle = handle
        self._coordinates = handle.coordinates
        self.metadata.frame_count = int(handle.frame)
        self.metadata.atom_count = int(handle.atom)
        self.metadata.has_box = getattr(handle, "hasbox", False)
        self.metadata.has_velocities = getattr(handle, "hasvels", False)
        if self.metadata.has_box:
            self._box = handle.box

    def _open_generic(self) -> None:
        """Everything else, via ParmEd's format detection.

        These formats are read whole; ASCII `mdcrd` in particular has no index,
        so a frame cannot be reached without parsing the ones before it.
        """
        import parmed

        structure = parmed.load_file(str(self.path))
        coordinates = np.asarray(structure.coordinates)
        if coordinates.ndim == 2:
            coordinates = coordinates[np.newaxis, ...]
        self._coordinates = coordinates
        self.metadata.frame_count = int(coordinates.shape[0])
        self.metadata.atom_count = int(coordinates.shape[1])
        self.metadata.has_box = getattr(structure, "box", None) is not None

    def close(self) -> None:
        if self._handle is not None and hasattr(self._handle, "close"):
            self._handle.close()
        self._handle = None

    def __enter__(self) -> "TrajectoryReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -------------------------------------------------------------- frames

    def frame(self, index: int) -> Frame:
        if not 0 <= index < self.metadata.frame_count:
            raise IndexError(
                f"frame {index} is outside 0..{self.metadata.frame_count - 1}"
            )
        coordinates = np.asarray(self._coordinates[index], dtype="f4")
        box = None
        if self._box is not None:
            try:
                box = tuple(float(v) for v in np.asarray(self._box[index]).ravel()[:6])
            except (IndexError, TypeError, ValueError):
                box = None
        return Frame(
            index=index,
            time=self.metadata.time_of(index),
            box=box,  # type: ignore[arg-type]
            coordinates=coordinates,
        )

    def frames(self, *, start: int = 0, stop: int | None = None, stride: int = 1):
        stop = self.metadata.frame_count if stop is None else stop
        for index in range(start, min(stop, self.metadata.frame_count), stride):
            yield self.frame(index)

    def track(self, topology_atom_index: int, *, stride: int = 1) -> np.ndarray:
        """The path of one atom through the trajectory.

        The atom is addressed by its topology index — the only identifier that
        means the same thing in every frame.
        """
        if not 0 <= topology_atom_index < self.metadata.atom_count:
            raise IndexError(
                f"atom {topology_atom_index} is outside "
                f"0..{self.metadata.atom_count - 1}"
            )
        positions = [
            frame.position(topology_atom_index)
            for frame in self.frames(stride=stride)
        ]
        return np.asarray(positions, dtype="f4")

    def __len__(self) -> int:
        return self.metadata.frame_count

    def __iter__(self) -> Iterator[Frame]:
        return self.frames()


# ----------------------------------------------------------- compatibility


class CompatibilityReport(BaseModel):
    """Whether a trajectory belongs to a topology."""

    topology: Path
    trajectory: Path
    topology_atom_count: int = 0
    trajectory_atom_count: int = 0
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def compatible(self) -> bool:
        return not any(d.blocking for d in self.diagnostics)


def check_compatibility(
    topology: Path, metadata: TrajectoryMetadata, *, expect_box: bool | None = None
) -> CompatibilityReport:
    """Refuse a trajectory that does not belong to this topology.

    An atom-count mismatch is not a degraded view — after the first differing
    atom every coordinate is attributed to the wrong element, in the wrong
    residue. Nothing downstream announces it: the structure simply looks wrong
    in a way that is easy to mistake for a bad simulation.
    """
    report = CompatibilityReport(
        topology=Path(topology),
        trajectory=metadata.path,
        trajectory_atom_count=metadata.atom_count,
    )

    try:
        import parmed
    except ImportError:
        report.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.UNVERIFIED",
                severity="warning",
                title="Cannot verify the trajectory against the topology",
                detail="ParmEd is not available to read the topology.",
                source="trajectory.reader",
            )
        )
        return report

    try:
        structure = parmed.load_file(str(topology))
    except Exception as exc:
        report.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.TOPOLOGY_UNREADABLE",
                severity="critical",
                title="The topology could not be read",
                detail=f"{type(exc).__name__}: {exc}",
                source="trajectory.reader",
                location=str(topology),
            )
        )
        return report

    report.topology_atom_count = len(structure.atoms)

    if report.topology_atom_count != metadata.atom_count:
        report.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.ATOM_COUNT_MISMATCH",
                severity="critical",
                title=(
                    f"The trajectory has {metadata.atom_count:,} atoms and the "
                    f"topology has {report.topology_atom_count:,}"
                ),
                detail=(
                    "They describe different systems. Coordinates are matched to atoms "
                    "by position, so every atom after the first difference would be "
                    "drawn as the wrong element in the wrong residue — and nothing "
                    "would report it.\n\n"
                    "A stripped trajectory needs the matching stripped topology."
                ),
                source="trajectory.reader",
                location=str(metadata.path),
                hint=(
                    "Use the topology this trajectory was written from, or strip the "
                    "topology the same way (cpptraj `strip` then `parmwrite`)."
                ),
            )
        )
        return report

    if metadata.frame_count == 0:
        report.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.EMPTY",
                severity="error",
                title="The trajectory contains no frames",
                detail="",
                source="trajectory.reader",
                location=str(metadata.path),
            )
        )

    if expect_box is not None and expect_box and not metadata.has_box:
        report.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.NO_BOX",
                severity="warning",
                title="The trajectory carries no box information",
                detail=(
                    "The topology is periodic. Without box vectors per frame the "
                    "structure cannot be wrapped or imaged correctly."
                ),
                source="trajectory.reader",
            )
        )

    if report.compatible:
        report.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.COMPATIBLE",
                severity="info",
                title=(
                    f"{metadata.frame_count:,} frames of {metadata.atom_count:,} atoms, "
                    "matching the topology"
                ),
                detail=metadata.describe(),
                source="trajectory.reader",
                location=str(metadata.path),
            )
        )

    return report
