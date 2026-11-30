"""Camera and coordinates are two axes, not one enumeration.

The defect this module removed produced a panel reading

    Raw coordinates
    imaged -> imaged

because `highlight` — a camera mode — had been given the name of a coordinate
space. These tests exist so no combination can produce a label that describes
something other than what is on screen.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from titan.trajectory.representation import (
    CAMERA_MODES,
    REPRESENTATION_LABELS,
    REPRESENTATIONS,
    migrate_legacy_mode,
    resolve_representation,
)

VIEWER = Path(__file__).resolve().parent.parent / "viewer" / "index.html"


# ------------------------------------------------------- criterion 1


def test_raw_always_means_raw_in_and_raw_out():
    """The label and the spaces can never disagree."""
    for camera in CAMERA_MODES:
        resolved = resolve_representation("raw", camera=camera)
        assert resolved.valid
        assert resolved.input_space == "raw"
        assert resolved.output_space == "raw"
        assert resolved.periodicity == "none"
        assert not resolved.aligns
        assert "Raw coordinates" in resolved.describe()
        assert "imaged" not in resolved.describe()


def test_raw_combined_with_a_periodicity_is_refused():
    resolved = resolve_representation(
        "raw", camera="follow_target", periodicity="nearest_image_to_alignment"
    )
    assert not resolved.valid
    finding = resolved.blocking[0]
    assert finding.code == "REPRESENTATION.INVALID_COMBINATION"
    assert finding.hint


def test_every_representation_reports_spaces_matching_its_name():
    expected = {
        "raw": ("raw", "raw"),
        "nearest_image_to_alignment": ("imaged", "imaged"),
        "aligned_internal_motion": ("imaged", "aligned"),
    }
    for representation, spaces in expected.items():
        resolved = resolve_representation(representation)  # type: ignore[arg-type]
        assert (resolved.input_space, resolved.output_space) == spaces


# ------------------------------------------------- criteria 2, 3, 4


def test_the_camera_never_changes_the_coordinates():
    for representation in REPRESENTATIONS:
        by_camera = {
            camera: resolve_representation(representation, camera=camera)  # type: ignore[arg-type]
            for camera in CAMERA_MODES
        }
        spaces = {
            (r.input_space, r.output_space, r.periodicity, r.aligns)
            for r in by_camera.values()
        }
        assert len(spaces) == 1, f"{representation} changed with the camera: {spaces}"


def test_the_representation_never_changes_the_camera():
    for camera in CAMERA_MODES:
        for representation in REPRESENTATIONS:
            resolved = resolve_representation(representation, camera=camera)  # type: ignore[arg-type]
            assert resolved.camera == camera


def test_only_the_aligned_representation_aligns():
    for representation in REPRESENTATIONS:
        resolved = resolve_representation(representation)  # type: ignore[arg-type]
        assert resolved.aligns == (representation == "aligned_internal_motion")


def test_the_aligned_representation_may_choose_its_periodicity():
    """Imaging and alignment really are separable there, and only there."""
    imaged = resolve_representation("aligned_internal_motion")
    unimaged = resolve_representation("aligned_internal_motion", periodicity="none")

    assert imaged.input_space == "imaged" and imaged.output_space == "aligned"
    assert unimaged.input_space == "raw" and unimaged.output_space == "aligned"
    assert imaged.valid and unimaged.valid


def test_unknown_values_are_refused_rather_than_defaulted():
    assert not resolve_representation("imaged").valid  # type: ignore[arg-type]
    assert not resolve_representation("raw", camera="orbit").valid  # type: ignore[arg-type]


# ----------------------------------------------------- legacy deep links


@pytest.mark.parametrize(
    "mode,camera,representation",
    [
        ("highlight", "highlight", "raw"),
        ("follow_imaged", "follow_target", "nearest_image_to_alignment"),
        ("follow_aligned", "follow_target", "aligned_internal_motion"),
    ],
)
def test_a_legacy_mode_is_migrated_explicitly(mode, camera, representation):
    """Old links keep working, and say what they were translated into.

    A silent reinterpretation would hide the very conflation the split removed:
    the user would get a picture and never learn which axis they had set.
    """
    resolved, diagnostic = migrate_legacy_mode(mode)

    assert resolved is not None and resolved.valid
    assert resolved.camera == camera
    assert resolved.representation == representation
    assert diagnostic.code == "REPRESENTATION.LEGACY_MODE_MIGRATED"
    assert diagnostic.severity == "info"
    assert camera in diagnostic.hint and representation in diagnostic.hint


def test_an_unknown_legacy_mode_is_rejected_with_a_diagnostic():
    resolved, diagnostic = migrate_legacy_mode("follow_everything")

    assert resolved is None
    assert diagnostic.code == "REPRESENTATION.UNKNOWN_LEGACY_MODE"
    assert diagnostic.blocking


# ------------------------------------------- one definition, two sides


def test_the_viewer_mirrors_the_backend_space_table():
    """`effectiveSpaces` is the viewer's copy of this table.

    Two definitions drifting apart is how the false label appeared. The viewer
    cannot import Python, so the agreement is asserted here instead: every
    representation and both spaces must appear in its source.
    """
    source = VIEWER.read_text()

    for representation in REPRESENTATIONS:
        assert representation in source, f"the viewer does not know {representation}"
    for label in REPRESENTATION_LABELS.values():
        assert label in source, f"the viewer does not show the label {label!r}"
    for camera in CAMERA_MODES:
        assert camera in source, f"the viewer does not know camera {camera}"

    assert "function effectiveSpaces" in source
    # And it must be the only place the viewer decides the space.
    assert len(re.findall(r"function effectiveSpaces", source)) == 1
