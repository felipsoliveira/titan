"""Exact physical time.

The user thinks in nanoseconds. The MD toolkit wants a step count. The conversion between
them is where simulations quietly become something other than what was asked
for: change `dt` from 2 fs to 4 fs without touching `nstlim` and the run is half
as long; set `ntwx` in steps and every output interval silently doubles.

So time is never stored as a float, and never converted implicitly.

**Base unit: the attosecond, as an integer.** Integer femtoseconds would have
been simpler, but 0.5 fs and 1.5 fs are real timesteps — hydrogen-mass
repartitioning and unconstrained-bond runs use them — and neither is a whole
number of femtoseconds. At 10^-18 s every timestep in use is exact, divisibility
is plain integer arithmetic, and there is no floating-point residue to round.

The invariant this module exists to enforce:

    duration = timestep x steps

exactly, or not at all. A duration that does not divide is reported with the
nearest representable alternatives, never silently rounded.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, Field, GetCoreSchemaHandler
from pydantic_core import core_schema

TimeUnit = Literal["as", "fs", "ps", "ns", "us", "ms"]

#: Attoseconds per unit. Integers throughout: no factor is fractional.
UNIT_FACTORS: dict[str, int] = {
    "as": 1,
    "fs": 1_000,
    "ps": 1_000_000,
    "ns": 1_000_000_000,
    "us": 1_000_000_000_000,
    "µs": 1_000_000_000_000,
    "ms": 1_000_000_000_000_000,
}

#: Preferred display order, largest first.
_DISPLAY_UNITS: tuple[tuple[str, int], ...] = (
    ("ms", UNIT_FACTORS["ms"]),
    ("us", UNIT_FACTORS["us"]),
    ("ns", UNIT_FACTORS["ns"]),
    ("ps", UNIT_FACTORS["ps"]),
    ("fs", UNIT_FACTORS["fs"]),
    ("as", 1),
)

_PATTERN = re.compile(
    r"^\s*(?P<value>[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*(?P<unit>as|fs|ps|ns|us|µs|ms)\s*$"
)


class TimeParseError(ValueError):
    pass


class Time:
    """An exact duration, held as whole attoseconds.

    Comparable, addable and divisible, with no floating point anywhere in the
    arithmetic. Construct from a string (`"200 ps"`), from a unit pair, or from
    attoseconds directly.
    """

    __slots__ = ("attoseconds",)

    def __init__(self, attoseconds: int) -> None:
        if not isinstance(attoseconds, int):
            raise TimeParseError(
                f"time must be a whole number of attoseconds, got {attoseconds!r}"
            )
        self.attoseconds = attoseconds

    # ------------------------------------------------------------ building

    @classmethod
    def parse(cls, text: "str | Time | int | float") -> "Time":
        """Parse `"200 ps"`, `"2fs"`, `"1.5 ns"`.

        A bare number is rejected. "500" is ambiguous in a domain where the same
        figure could mean steps, picoseconds or nanoseconds, and guessing is how
        a protocol ends up a thousand times shorter than intended.
        """
        if isinstance(text, Time):
            return text
        if isinstance(text, (int, float)):
            raise TimeParseError(
                f"{text!r} has no unit. Write it as a string with a unit, "
                'for example "200 ps".'
            )

        match = _PATTERN.match(str(text))
        if match is None:
            raise TimeParseError(
                f"cannot read {text!r} as a time. Expected a number and a unit, "
                'for example "200 ps" or "2 fs".'
            )

        try:
            value = Decimal(match.group("value"))
        except InvalidOperation as exc:  # pragma: no cover - regex guards this
            raise TimeParseError(f"cannot read {text!r} as a number") from exc

        factor = UNIT_FACTORS[match.group("unit")]
        exact = value * factor
        if exact != exact.to_integral_value():
            raise TimeParseError(
                f"{text!r} is finer than one attosecond and cannot be represented "
                "exactly."
            )
        return cls(int(exact))

    @classmethod
    def of(cls, value: Decimal | int | str, unit: TimeUnit) -> "Time":
        return cls.parse(f"{value} {unit}")

    # ----------------------------------------------------------- accessors

    def to(self, unit: TimeUnit) -> Decimal:
        """Exact value in `unit`, as a Decimal."""
        return Decimal(self.attoseconds) / Decimal(UNIT_FACTORS[unit])

    @property
    def femtoseconds(self) -> Decimal:
        return self.to("fs")

    @property
    def picoseconds(self) -> Decimal:
        return self.to("ps")

    @property
    def nanoseconds(self) -> Decimal:
        return self.to("ns")

    def natural_unit(self) -> TimeUnit:
        """The largest unit in which this time is at least 1."""
        for unit, factor in _DISPLAY_UNITS:
            if self.attoseconds and abs(self.attoseconds) >= factor:
                return unit  # type: ignore[return-value]
        # Zero has no natural scale. Femtoseconds is the conventional base in
        # MD, and "0 fs" reads as a time where "0 as" reads as a typo.
        return "fs" if self.attoseconds == 0 else "as"

    def format(self, unit: TimeUnit | None = None) -> str:
        unit = unit or self.natural_unit()
        value = self.to(unit).normalize()
        # Decimal.normalize turns 200 into 2E+2; undo that for readability.
        text = format(value, "f") if value == value.to_integral_value() else str(value)
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return f"{text} {unit}"

    # ---------------------------------------------------------- arithmetic

    def divides_into(self, total: "Time") -> bool:
        return self.attoseconds != 0 and total.attoseconds % self.attoseconds == 0

    def steps_in(self, total: "Time") -> int:
        if not self.divides_into(total):
            raise TimeParseError(
                f"{total.format()} is not a whole number of {self.format()} steps"
            )
        return total.attoseconds // self.attoseconds

    def __mul__(self, count: int) -> "Time":
        return Time(self.attoseconds * count)

    __rmul__ = __mul__

    def __add__(self, other: "Time") -> "Time":
        return Time(self.attoseconds + other.attoseconds)

    def __sub__(self, other: "Time") -> "Time":
        return Time(self.attoseconds - other.attoseconds)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Time) and other.attoseconds == self.attoseconds

    def __lt__(self, other: "Time") -> bool:
        return self.attoseconds < other.attoseconds

    def __le__(self, other: "Time") -> bool:
        return self.attoseconds <= other.attoseconds

    def __gt__(self, other: "Time") -> bool:
        return self.attoseconds > other.attoseconds

    def __ge__(self, other: "Time") -> bool:
        return self.attoseconds >= other.attoseconds

    def __hash__(self) -> int:
        return hash(self.attoseconds)

    def __bool__(self) -> bool:
        return self.attoseconds != 0

    def __repr__(self) -> str:
        return f"Time('{self.format()}')"

    def __str__(self) -> str:
        return self.format()

    # ------------------------------------------------------------ pydantic

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        def validate(value: Any) -> "Time":
            if isinstance(value, Time):
                return value
            if isinstance(value, dict) and "attoseconds" in value:
                return Time(int(value["attoseconds"]))
            return cls.parse(value)

        return core_schema.no_info_plain_validator_function(
            validate,
            serialization=core_schema.plain_serializer_function_ser_schema(
                lambda t: t.format(), return_schema=core_schema.str_schema()
            ),
        )


class DivisionResult(BaseModel):
    """The outcome of dividing a duration by a step, exactness stated."""

    requested: Time
    step: Time
    steps: int
    actual: Time
    exact: bool
    alternatives: list[tuple[int, Time]] = Field(
        default_factory=list,
        description="Nearest representable (steps, duration) pairs when inexact",
    )

    @property
    def error(self) -> Time:
        return Time(self.actual.attoseconds - self.requested.attoseconds)

    def describe(self) -> str:
        if self.exact:
            return (
                f"{self.requested.format()} at {self.step.format()} "
                f"= {self.steps:,} steps"
            )
        lines = [
            f"Requested duration: {self.requested.format('fs')}",
            f"Step: {self.step.format('fs')}",
            f"Exact steps: {self.requested.attoseconds / self.step.attoseconds:.6f}...",
            "",
            "Cannot represent the requested duration exactly.",
            "",
            "Nearest valid alternatives:",
        ]
        for steps, duration in self.alternatives:
            lines.append(f"  {duration.format('fs'):>14}  ->  {steps:,} steps")
        return "\n".join(lines)


def divide(total: Time, step: Time) -> DivisionResult:
    """Divide `total` by `step`, reporting exactness rather than rounding.

    When the division is inexact the two neighbouring step counts are returned
    with the durations they actually produce, so the caller — ultimately the
    user — chooses. Nothing here picks one.
    """
    if step.attoseconds <= 0:
        raise TimeParseError("the step must be positive")

    quotient, remainder = divmod(total.attoseconds, step.attoseconds)
    if remainder == 0:
        return DivisionResult(
            requested=total, step=step, steps=quotient, actual=total, exact=True
        )

    lower = max(quotient, 0)
    upper = quotient + 1
    alternatives = [
        (count, Time(count * step.attoseconds))
        for count in (lower, upper)
        if count > 0
    ]
    return DivisionResult(
        requested=total,
        step=step,
        steps=quotient,
        actual=Time(quotient * step.attoseconds),
        exact=False,
        alternatives=alternatives,
    )


def tool_dt(timestep: Time) -> str:
    """Render a timestep as the MD toolkit's `dt`, in picoseconds.

    MD toolkit reads `dt` in picoseconds. The conversion lives here and nowhere else,
    so there is exactly one place where a physical time becomes an MD toolkit number.
    """
    value = timestep.picoseconds
    text = format(value.normalize(), "f")
    return text if "." in text else f"{text}.0"


def suggest_timesteps(total: Time, candidates: list[Time] | None = None) -> list[Time]:
    """Timesteps that divide `total` exactly, from the usual choices."""
    options = candidates or [
        Time.parse("0.5 fs"),
        Time.parse("1 fs"),
        Time.parse("1.5 fs"),
        Time.parse("2 fs"),
        Time.parse("2.5 fs"),
        Time.parse("4 fs"),
    ]
    return [step for step in options if step.divides_into(total)]


def greatest_common_step(*times: Time) -> Time:
    """The largest step that divides every given time exactly."""
    values = [t.attoseconds for t in times if t.attoseconds]
    if not values:
        return Time(0)
    return Time(math.gcd(*values))
