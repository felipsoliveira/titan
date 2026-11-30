"""Two independent axes: where the camera looks, and which coordinates it sees.

These were one enumeration — `highlight`, `follow_imaged`, `follow_aligned` —
and combining them produced a label that was simply false. The panel read

    Raw coordinates
    imaged -> imaged

because `highlight` had been given the name of a coordinate space while the
coordinates on screen were imaged. A user reading that is being told the picture
is unprocessed when it is not.

They are separate questions:

    camera_mode                  where the viewpoint is
      highlight                  mark the target, do not move
      follow_target              keep the target framed

    coordinate_representation    what the coordinates mean
      raw                        as the integrator wrote them
      nearest_image_to_alignment periodicity resolved against the fit selection
      aligned_internal_motion    superposed on a reference; global motion gone

Every combination of the two is legal, and neither changes the other. Switching
the camera cannot change the space, the target or the frame; switching the
representation cannot change the target or restart playback.

`resolve_representation` is the only place a representation becomes a
periodicity plus an alignment decision plus a pair of spaces. The viewer's
`effectiveSpaces` mirrors it, and `tests/test_representation.py` asserts the two
agree — a second definition drifting from this one is how the false label
appeared in the first place.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.trajectory.imaging import PeriodicityMode
from titan.trajectory.spaces import CoordinateSpace

CameraMode = Literal["highlight", "follow_target"]

CoordinateRepresentation = Literal[
    "raw",
    "nearest_image_to_alignment",
    "aligned_internal_motion",
]

CAMERA_MODES: tuple[CameraMode, ...] = ("highlight", "follow_target")

REPRESENTATIONS: tuple[CoordinateRepresentation, ...] = (
    "raw",
    "nearest_image_to_alignment",
    "aligned_internal_motion",
)

#: What the interface shows. The label names the representation, never a repair:
#: there is no "Fix PBC", because imaging does not fix anything — it chooses
#: which periodic image to display, and that choice changes distances.
REPRESENTATION_LABELS: dict[str, str] = {
    "raw": "Raw coordinates",
    "nearest_image_to_alignment": "Nearest image to alignment",
    "aligned_internal_motion": "Aligned internal motion",
}

CAMERA_LABELS: dict[str, str] = {
    "highlight": "Highlight only",
    "follow_target": "Follow target",
}

#: The pre-split enumeration. Old links carry these; they are migrated
#: explicitly and reported, never reinterpreted in silence.
_LEGACY_MODES: dict[str, tuple[CameraMode, CoordinateRepresentation]] = {
    "highlight": ("highlight", "raw"),
    "follow_imaged": ("follow_target", "nearest_image_to_alignment"),
    "follow_aligned": ("follow_target", "aligned_internal_motion"),
}


class ResolvedRepresentation(BaseModel):
    """What a representation means in terms the pipeline can execute."""

    representation: CoordinateRepresentation
    camera: CameraMode
    periodicity: PeriodicityMode
    aligns: bool
    input_space: CoordinateSpace
    output_space: CoordinateSpace
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def valid(self) -> bool:
        return not self.blocking

    def describe(self) -> str:
        return (
            f"{REPRESENTATION_LABELS[self.representation]} "
            f"({self.input_space} → {self.output_space}) · "
            f"{CAMERA_LABELS[self.camera]}"
        )


def resolve_representation(
    representation: CoordinateRepresentation,
    *,
    camera: CameraMode = "highlight",
    periodicity: PeriodicityMode | None = None,
) -> ResolvedRepresentation:
    """Turn a representation into a periodicity, an alignment decision and spaces.

    `periodicity` is only free for `aligned_internal_motion`, where imaging and
    alignment are separable choices. For the other two the representation *is*
    the periodicity, and accepting a contradicting value would recreate the
    original defect: a picture labelled `raw` whose coordinates were imaged.
    """
    if representation not in REPRESENTATIONS:
        return _refused(
            representation,
            camera,
            f"Unknown coordinate representation '{representation}'",
            "Known representations: " + ", ".join(REPRESENTATIONS) + ".",
        )
    if camera not in CAMERA_MODES:
        return _refused(
            representation,
            "highlight",
            f"Unknown camera mode '{camera}'",
            "Known camera modes: " + ", ".join(CAMERA_MODES) + ".",
        )

    if representation == "raw":
        if periodicity not in (None, "none"):
            return _refused(
                representation,
                camera,
                f"'raw' cannot be combined with periodicity '{periodicity}'",
                "Raw coordinates are the ones the integrator wrote. Applying a "
                "periodicity mode and still calling the result raw is the label "
                "this split exists to remove: the panel read 'Raw coordinates' "
                "over coordinates that were imaged.",
                hint="Use 'nearest_image_to_alignment' to see imaged coordinates.",
            )
        return ResolvedRepresentation(
            representation=representation, camera=camera, periodicity="none",
            aligns=False, input_space="raw", output_space="raw",
        )

    if representation == "nearest_image_to_alignment":
        if periodicity not in (None, "nearest_image_to_alignment"):
            return _refused(
                representation,
                camera,
                f"'nearest_image_to_alignment' cannot use periodicity '{periodicity}'",
                "The representation names its own periodicity.",
            )
        return ResolvedRepresentation(
            representation=representation, camera=camera,
            periodicity="nearest_image_to_alignment", aligns=False,
            input_space="imaged", output_space="imaged",
        )

    # aligned_internal_motion: imaging is a separate, real choice here.
    chosen: PeriodicityMode = periodicity or "nearest_image_to_alignment"
    imaged = chosen != "none"
    return ResolvedRepresentation(
        representation=representation, camera=camera, periodicity=chosen,
        aligns=True,
        input_space="imaged" if imaged else "raw",
        output_space="aligned",
    )


def migrate_legacy_mode(mode: str) -> tuple[ResolvedRepresentation | None, Diagnostic]:
    """Translate a pre-split `follow_*` mode, saying so out loud.

    Old deep links exist and should keep working, but a silent reinterpretation
    would hide exactly the conflation this module removed — someone would open a
    `follow_imaged` link, get a picture, and never learn which axis they were
    actually setting.
    """
    if mode not in _LEGACY_MODES:
        return None, Diagnostic(
            code="REPRESENTATION.UNKNOWN_LEGACY_MODE",
            severity="error",
            title=f"'{mode}' is not a camera mode or a coordinate representation",
            detail=(
                "Camera and coordinates are separate settings. Known cameras: "
                + ", ".join(CAMERA_MODES)
                + ". Known representations: "
                + ", ".join(REPRESENTATIONS)
                + "."
            ),
            source="trajectory.representation",
            hint="Use camera=<mode>&representation=<name>.",
        )

    camera, representation = _LEGACY_MODES[mode]
    resolved = resolve_representation(representation, camera=camera)
    return resolved, Diagnostic(
        code="REPRESENTATION.LEGACY_MODE_MIGRATED",
        severity="info",
        title=f"'{mode}' now means camera={camera}, representation={representation}",
        detail=(
            "`highlight`, `follow_imaged` and `follow_aligned` combined two "
            "independent settings into one name, which produced labels that were "
            "wrong — 'Raw coordinates' shown over imaged coordinates. The link "
            "has been translated; the two settings are now separate."
        ),
        source="trajectory.representation",
        hint=f"camera={camera}&representation={representation}",
    )


def _refused(
    representation: str,
    camera: str,
    title: str,
    detail: str,
    *,
    hint: str | None = None,
) -> ResolvedRepresentation:
    safe: CoordinateRepresentation = (
        representation if representation in REPRESENTATIONS else "raw"  # type: ignore[assignment]
    )
    return ResolvedRepresentation(
        representation=safe,
        camera=camera if camera in CAMERA_MODES else "highlight",  # type: ignore[arg-type]
        periodicity="none",
        aligns=False,
        input_space="raw",
        output_space="raw",
        diagnostics=[
            Diagnostic(
                code="REPRESENTATION.INVALID_COMBINATION",
                severity="error",
                title=title,
                detail=detail,
                source="trajectory.representation",
                hint=hint,
            )
        ],
    )
