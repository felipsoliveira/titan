"""What a trajectory file will and will not let the interface do.

A slider implies random access. Not every trajectory format can provide it, and
the difference is not a performance detail — it decides whether the interface
should offer a slider at all.

the MD toolkit's ASCII `mdcrd` is the case that matters here. It is a stream of
fixed-width numbers with no header, no index and no record boundary: frame *n*
begins wherever frame *n-1* happened to end, so reaching frame 500 means parsing
the 499 before it. There is no seek to add. The files in the project this was
built for are **3.3 GB each** — `prod10ns.mdcrd` through `prod50ns.mdcrd` — and
each would have to be read from the beginning, into memory, before the first
frame could be drawn.

NetCDF has the index. `coordinates[i]` is an offset computation.

This module reports that, with the numbers, and stops. It does **not** convert.
Conversion writes a new multi-gigabyte file and takes minutes; starting one
because a user opened a file would be a surprising and expensive side effect of
a read-only action. The recommendation names the command; the decision stays
with the user.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.trajectory.reader import _SUFFIXES, TrajectoryFormat

#: Above this, sequential parsing stops being a pause and becomes a wait.
LARGE_FILE_BYTES = 256 * 1024 * 1024

#: Formats whose frames can be addressed by index without reading the ones before.
SEEKABLE_FORMATS: frozenset[str] = frozenset({"netcdf", "restart"})


class TrajectoryPreflight(BaseModel):
    """The answer to 'can this file drive an interactive slider?'"""

    path: Path
    format: TrajectoryFormat = "unknown"
    size_bytes: int = 0
    seekable: bool = False
    interactive: bool = Field(
        default=False, description="Suitable for scrubbing, not merely readable"
    )
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def size_mb(self) -> float:
        return self.size_bytes / 1e6

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    def describe(self) -> str:
        parts = [self.format, f"{self.size_mb:,.1f} MB"]
        parts.append("seekable" if self.seekable else "sequential")
        return " · ".join(parts)


def preflight(path: Path | str) -> TrajectoryPreflight:
    """Inspect a trajectory file before opening it for playback."""
    path = Path(path)
    report = TrajectoryPreflight(path=path)

    if not path.is_file():
        report.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.FILE_MISSING",
                severity="critical",
                title="The trajectory file does not exist",
                detail=str(path),
                source="trajectory.preflight",
            )
        )
        return report

    report.size_bytes = path.stat().st_size
    report.format = _SUFFIXES.get(path.suffix.lower(), "unknown")
    report.seekable = report.format in SEEKABLE_FORMATS
    report.interactive = report.seekable or report.size_bytes < LARGE_FILE_BYTES

    if report.size_bytes == 0:
        report.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.FILE_EMPTY",
                severity="critical",
                title="The trajectory file is empty",
                detail=str(path),
                source="trajectory.preflight",
            )
        )
        return report

    if report.format == "unknown":
        report.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.FORMAT_UNKNOWN",
                severity="warning",
                title=f"Unrecognised trajectory extension '{path.suffix}'",
                detail=(
                    "The format is guessed from the extension. Known: "
                    + ", ".join(sorted(set(_SUFFIXES))) + "."
                ),
                source="trajectory.preflight",
                location=str(path),
            )
        )
        return report

    if report.seekable:
        report.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.SEEKABLE",
                severity="info",
                title=f"{report.format} · {report.size_mb:,.1f} MB · frames addressable by index",
                detail=(
                    "Frames are read on demand, so scrubbing the slider costs one "
                    "frame regardless of where in the file it lands."
                ),
                source="trajectory.preflight",
                location=str(path),
            )
        )
        return report

    # Sequential formats. The mdcrd case is stated in full because it is the one
    # a user will hit with a production run and be surprised by.
    severity = "warning" if report.size_bytes >= LARGE_FILE_BYTES else "info"
    report.diagnostics.append(
        Diagnostic(
            code="TRAJECTORY.SEQUENTIAL_ACCESS_ONLY",
            severity=severity,  # type: ignore[arg-type]
            title=(
                f"{path.name} is ASCII {report.format} — {report.size_mb:,.1f} MB, "
                "read sequentially"
            ),
            detail=(
                f"Detected format: {report.format} (ASCII).\n"
                f"File size: {report.size_mb:,.1f} MB.\n\n"
                "Limitation: the format carries no index and no frame boundary "
                "marker, so frame N can only be reached by parsing the N-1 frames "
                "before it. There is no seek to implement — the information a seek "
                "would need is not in the file.\n\n"
                + (
                    "At this size the whole file is read into memory before the "
                    "first frame can be drawn, and the slider will not scrub.\n\n"
                    if report.size_bytes >= LARGE_FILE_BYTES
                    else "At this size it is read whole, which is tolerable.\n\n"
                )
                + "Recommended for interactive use: NetCDF, where a frame is an "
                "offset computation.\n\n"
                "Conversion is possible with cpptraj and is not performed here: it "
                "writes another file of comparable size and takes minutes, which is "
                "not a reasonable side effect of opening a trajectory."
            ),
            source="trajectory.preflight",
            location=str(path),
            hint=(
                f"cpptraj -p system.parm7 -y {path.name} -x "
                f"{path.with_suffix('.nc').name}"
            ),
        )
    )
    return report
