"""Exact time: the core the rest of the Protocol Builder rests on."""

from __future__ import annotations

from decimal import Decimal

import pytest

from titan.protocol.units import (
    Time,
    TimeParseError,
    tool_dt,
    divide,
    greatest_common_step,
    suggest_timesteps,
)


# --------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    "text,attoseconds",
    [
        ("1 as", 1),
        ("1 fs", 1_000),
        ("2 fs", 2_000),
        ("0.5 fs", 500),
        ("1.5 fs", 1_500),
        ("1 ps", 1_000_000),
        ("200 ps", 200_000_000),
        ("1 ns", 1_000_000_000),
        ("100 ns", 100_000_000_000),
        ("1 us", 1_000_000_000_000),
        ("2fs", 2_000),
    ],
)
def test_parsing_is_exact(text, attoseconds):
    assert Time.parse(text).attoseconds == attoseconds


def test_fractional_femtosecond_timesteps_are_exact():
    """The reason the base unit is the attosecond and not the femtosecond."""
    assert Time.parse("0.5 fs").attoseconds == 500
    assert Time.parse("1.5 fs").attoseconds == 1500
    # And they still divide cleanly into real durations.
    assert divide(Time.parse("1 ps"), Time.parse("0.5 fs")).exact


def test_a_bare_number_is_rejected():
    """500 could be steps, picoseconds or nanoseconds. Guessing is the bug."""
    for value in (500, 500.0):
        with pytest.raises(TimeParseError, match="no unit"):
            Time.parse(value)


def test_nonsense_is_rejected():
    for text in ("200 parsecs", "ps", "", "2 fs 3"):
        with pytest.raises(TimeParseError):
            Time.parse(text)


def test_sub_attosecond_is_rejected():
    with pytest.raises(TimeParseError, match="attosecond"):
        Time.parse("0.0001 fs")


def test_formatting_picks_a_natural_unit():
    assert Time.parse("200 ps").format() == "200 ps"
    assert Time.parse("2000 ps").format() == "2 ns"
    assert Time.parse("2 fs").format() == "2 fs"
    assert Time.parse("0.5 fs").format() == "500 as"


# -------------------------------------------------------------- division


def test_criterion_1_same_duration_different_timestep_different_steps():
    duration = Time.parse("200 ps")
    steps = {
        step: divide(duration, Time.parse(step)).steps
        for step in ("1 fs", "2 fs", "4 fs")
    }
    assert steps == {"1 fs": 200_000, "2 fs": 100_000, "4 fs": 50_000}


def test_criterion_2_effective_duration_is_unchanged_when_exact():
    duration = Time.parse("200 ps")
    for step in ("0.5 fs", "1 fs", "2 fs", "4 fs"):
        result = divide(duration, Time.parse(step))
        assert result.exact
        assert result.actual == duration, step
        assert result.step * result.steps == duration


def test_criterion_3_an_inexact_division_is_never_rounded():
    result = divide(Time.parse("1 ps"), Time.parse("3 fs"))

    assert not result.exact
    assert result.actual != result.requested
    assert [(s, d.format("fs")) for s, d in result.alternatives] == [
        (333, "999 fs"),
        (334, "1002 fs"),
    ]

    text = result.describe()
    assert "Cannot represent the requested duration exactly" in text
    assert "333" in text and "334" in text


def test_division_by_zero_is_refused():
    with pytest.raises(TimeParseError):
        divide(Time.parse("1 ps"), Time(0))


def test_steps_in_refuses_an_inexact_division():
    with pytest.raises(TimeParseError):
        Time.parse("3 fs").steps_in(Time.parse("1 ps"))


# ------------------------------------------------------------- arithmetic


def test_arithmetic_stays_exact():
    assert Time.parse("1 ps") + Time.parse("1 ps") == Time.parse("2 ps")
    assert Time.parse("2 fs") * 500_000 == Time.parse("1 ns")
    assert Time.parse("1 ns") - Time.parse("1 ps") == Time.parse("999 ps")


def test_comparisons():
    assert Time.parse("1 fs") < Time.parse("1 ps") < Time.parse("1 ns")
    assert Time.parse("1000 fs") == Time.parse("1 ps")


def test_greatest_common_step():
    common = greatest_common_step(
        Time.parse("200 ps"), Time.parse("500 ps"), Time.parse("10 ps")
    )
    assert common == Time.parse("10 ps")


def test_suggested_timesteps_all_divide_exactly():
    duration = Time.parse("1 ps")
    for step in suggest_timesteps(duration):
        assert divide(duration, step).exact


# -------------------------------------------------------- toolkit rendering


@pytest.mark.parametrize(
    "step,expected",
    [("1 fs", "0.001"), ("2 fs", "0.002"), ("4 fs", "0.004"), ("0.5 fs", "0.0005")],
)
def test_tool_dt_is_exact_picoseconds(step, expected):
    assert tool_dt(Time.parse(step)) == expected


def test_tool_dt_has_no_floating_point_residue():
    """0.1 + 0.2 problems have no place in a step count."""
    for step in ("0.5 fs", "1.5 fs", "2.5 fs"):
        rendered = tool_dt(Time.parse(step))
        assert Decimal(rendered) == Time.parse(step).picoseconds


# ------------------------------------------------------------- pydantic


def test_time_round_trips_through_a_model():
    from pydantic import BaseModel

    class Holder(BaseModel):
        duration: Time

    original = Holder(duration=Time.parse("200 ps"))
    reloaded = Holder.model_validate_json(original.model_dump_json())
    assert reloaded.duration == original.duration
    assert reloaded.duration.attoseconds == 200_000_000


def test_a_model_accepts_a_string():
    from pydantic import BaseModel

    class Holder(BaseModel):
        duration: Time

    assert Holder(duration="1.5 ns").duration.attoseconds == 1_500_000_000
