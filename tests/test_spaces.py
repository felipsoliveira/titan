"""The coordinate spaces and the order the pipeline runs in.

The order is the point. Imaging after alignment fits a rotation to coordinates
in which some molecules are a box length from where they belong, and the result
is an "aligned" structure that wobbles. These tests assert the order as data, so
a reordering fails here rather than in someone's figure.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.trajectory.spaces import (
    COORDINATE_SPACES,
    PIPELINE,
    STAGE_ORDER,
    PipelineOrderError,
    output_space,
    run_pipeline,
)


def test_the_pipeline_order_is_image_then_centre_then_align():
    assert STAGE_ORDER == ("image", "centre", "align")


def test_alignment_never_accepts_already_aligned_coordinates():
    """Aligning twice would compose two fits and mean nothing."""
    align = next(stage for stage in PIPELINE if stage.name == "align")
    assert "aligned" not in align.accepts
    assert align.produces == "aligned"


def test_imaging_only_accepts_raw_coordinates():
    image = next(stage for stage in PIPELINE if stage.name == "image")
    assert image.accepts == ("raw",)


def test_every_stage_produces_a_declared_space():
    for stage in PIPELINE:
        assert stage.produces in COORDINATE_SPACES
        assert all(space in COORDINATE_SPACES for space in stage.accepts)


def test_stages_run_in_pipeline_order_regardless_of_dict_order():
    """A caller listing them backwards still gets them applied forwards."""
    log: list[str] = []

    def record(name):
        def action(coordinates):
            log.append(name)
            return coordinates
        return action

    _, trace = run_pipeline(
        np.zeros((2, 3)),
        {"align": record("align"), "centre": record("centre"), "image": record("image")},
    )

    assert log == ["image", "centre", "align"]
    assert trace.stages_run == ["image", "centre", "align"]
    assert trace.space == "aligned"


def test_skipping_imaging_leaves_the_coordinates_raw_then_aligned():
    _, trace = run_pipeline(np.zeros((2, 3)), {"align": lambda c: c})

    assert trace.stages_run == ["align"]
    assert "image" in trace.stages_skipped
    assert trace.space == "aligned"


def test_running_no_stages_leaves_the_coordinates_raw():
    coordinates = np.ones((2, 3))
    result, trace = run_pipeline(coordinates, {})

    assert trace.space == "raw"
    assert trace.stages_run == []
    assert np.allclose(np.asarray(result), coordinates)


def test_an_unknown_stage_is_refused_rather_than_ignored():
    """A silently ignored stage is an alignment that never happened."""
    with pytest.raises(PipelineOrderError, match="unknown pipeline stage"):
        run_pipeline(np.zeros((2, 3)), {"autoimage": lambda c: c})


def test_imaging_after_alignment_is_refused():
    """The reordering this module exists to prevent."""
    align = next(stage for stage in PIPELINE if stage.name == "align")
    image = next(stage for stage in PIPELINE if stage.name == "image")
    assert align.produces not in image.accepts


def test_the_output_space_follows_the_stages_that_actually_ran():
    assert output_space(imaged=False, aligned=False) == "raw"
    assert output_space(imaged=True, aligned=False) == "imaged"
    assert output_space(imaged=False, aligned=True) == "aligned"
    assert output_space(imaged=True, aligned=True) == "aligned"


def test_the_trace_reads_as_a_sentence():
    _, trace = run_pipeline(np.zeros((2, 3)), {"image": lambda c: c})
    assert trace.describe() == "imaged (image)"
