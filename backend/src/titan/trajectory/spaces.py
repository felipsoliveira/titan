"""Three coordinate spaces, and the one order they may be produced in.

A coordinate in a trajectory viewer is never just a number. The same atom has a
different position depending on how much has already been done to it, and the
three states are not interchangeable:

    raw       exactly what the integrator wrote. Periodic images are wherever
              the simulation left them; the structure may straddle a boundary.
    imaged    periodicity resolved against a stated anchor. Distances are now
              minimum-image distances, which is usually what a human means and
              is *not* what the file says.
    aligned   superposed on a reference frame. Global translation and rotation
              are gone, so what remains is internal motion — and absolute
              positions no longer mean anything.

**The order is fixed and is not a matter of taste.** Imaging must precede
alignment: alignment computes a centroid and a covariance, and an atom sitting
in the wrong periodic image contributes a displacement of most of a box length
to both. On the PfPK2 cell that is a 158 A error in a fit whose signal is
angstroms. Reversed, the rotation is dominated by whichever molecules happened
to wrap that frame, and the "aligned" structure wobbles frame to frame.

Centring sits between them because superposition is defined on centred sets: the
rotation is fitted about the centroid of the alignment selection, and the
translation is what puts that centroid back on the reference's.

So:

    raw --[image]--> imaged --[centre]--> imaged --[align]--> aligned

`run_pipeline` is the only thing that executes those stages, and it executes
them in that sequence. `PIPELINE` is data, so a test can assert the order rather
than trusting a comment — and if a later change reorders them, the assertion is
what fails, not a user's alignment.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

CoordinateSpace = Literal["raw", "imaged", "aligned"]

COORDINATE_SPACES: tuple[CoordinateSpace, ...] = ("raw", "imaged", "aligned")

#: Human-readable, for the interface and for diagnostics.
SPACE_DESCRIPTIONS: dict[str, str] = {
    "raw": "as written by the integrator, periodic images untouched",
    "imaged": "periodicity resolved against the stated anchor",
    "aligned": "superposed on the reference frame; global motion removed",
}


class PipelineStage(BaseModel, frozen=True):
    """One step, with the spaces it consumes and produces."""

    name: str
    accepts: tuple[CoordinateSpace, ...]
    produces: CoordinateSpace
    purpose: str


#: The order. Asserted in `tests/test_spaces.py`, not merely documented.
PIPELINE: tuple[PipelineStage, ...] = (
    PipelineStage(
        name="image",
        accepts=("raw",),
        produces="imaged",
        purpose="resolve periodic images against an anchor",
    ),
    PipelineStage(
        name="centre",
        accepts=("raw", "imaged"),
        produces="imaged",
        purpose="move the alignment selection's centroid to the origin",
    ),
    PipelineStage(
        name="align",
        accepts=("raw", "imaged"),
        produces="aligned",
        purpose="superpose on the reference frame",
    ),
)

STAGE_ORDER: tuple[str, ...] = tuple(stage.name for stage in PIPELINE)


class PipelineOrderError(RuntimeError):
    """A stage was run out of order, or on a space it does not accept.

    This is a programming error rather than a scientific one, so it raises. A
    diagnostic would be returned to a user who cannot act on it, and the result
    would still be wrong.
    """


class SpaceTrace(BaseModel):
    """Which stages ran, and what space the coordinates ended in."""

    space: CoordinateSpace = "raw"
    stages_run: list[str] = Field(default_factory=list)
    stages_skipped: list[str] = Field(default_factory=list)

    def describe(self) -> str:
        applied = " -> ".join(self.stages_run) if self.stages_run else "nothing applied"
        return f"{self.space} ({applied})"


def run_pipeline(coordinates, stages: dict[str, object]) -> tuple[object, SpaceTrace]:
    """Run the requested stages in `PIPELINE` order.

    `stages` maps a stage name to a callable taking and returning coordinates,
    or to `None` to skip it. A name that is not a pipeline stage is refused
    rather than ignored, because a silently ignored stage is an alignment that
    never happened.
    """
    unknown = set(stages) - set(STAGE_ORDER)
    if unknown:
        raise PipelineOrderError(
            f"unknown pipeline stage(s): {', '.join(sorted(unknown))}. "
            f"The pipeline is {' -> '.join(STAGE_ORDER)}."
        )

    trace = SpaceTrace(space="raw")
    current = coordinates

    for stage in PIPELINE:
        action = stages.get(stage.name)
        if action is None:
            trace.stages_skipped.append(stage.name)
            continue
        if trace.space not in stage.accepts:
            raise PipelineOrderError(
                f"stage '{stage.name}' accepts {stage.accepts} but the coordinates "
                f"are in '{trace.space}'. Running it here would "
                f"{'fit a rotation to wrapped coordinates' if stage.name == 'align' else 'undo an earlier stage'}."
            )
        current = action(current)  # type: ignore[operator]
        trace.space = stage.produces
        trace.stages_run.append(stage.name)

    return current, trace


def output_space(*, imaged: bool, aligned: bool) -> CoordinateSpace:
    """The space coordinates end in, given which stages actually ran."""
    if aligned:
        return "aligned"
    if imaged:
        return "imaged"
    return "raw"
