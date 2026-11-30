"""Seeking inside a history-dependent representation.

A continuous representation is sequential by construction: frame *n* is placed
relative to frame *n−1*. Taken literally, opening frame 950 means replaying 950
frames, and a slider becomes unusable.

A checkpoint is the state at a frame, written down. Opening frame 950 loads the
checkpoint at 900 and replays fifty frames. The result must be **identical** to
replaying from zero — that is the whole contract, and it is what
`tests/test_continuity.py` asserts rather than assumes.

**A checkpoint is refused, never partially reused.** It records the topology,
the trajectory, the entity partition, the anchor configuration, the periodicity
policy and the algorithm version. Any of those differing means the shifts it
holds were computed for a different arrangement of atoms — replaying them would
move the wrong molecules, and the result would look like a plausible trajectory.
There is no half-valid checkpoint.

The state it carries is a **position per entity**, not an integer shift. Under
NPT the cell changes between frames, so `(1, 0, 0)` is a different displacement
in every frame; a position stays a position.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.trajectory.continuity import AmbiguityPolicy, ContinuousEntityState

#: Bumped whenever the reconstruction changes in a way that alters results. An
#: old checkpoint then stops validating instead of silently producing the old
#: answer inside the new algorithm.
ALGORITHM_VERSION = 1

#: How often a checkpoint is written, in frames. Cheap enough at this size:
#: the state is a handful of floats per entity, not a copy of the frame.
DEFAULT_CADENCE = 100


def hash_file(path: Path | str, *, limit: int = 1 << 22) -> str:
    """Identify a file by its first bytes — enough for a 3 GB trajectory."""
    path = Path(path)
    digest = hashlib.sha256()
    digest.update(str(path.stat().st_size).encode())
    with open(path, "rb") as handle:
        digest.update(handle.read(limit))
    return digest.hexdigest()


class ContinuousCheckpoint(BaseModel):
    """The reconstruction state at one frame, with everything needed to trust it."""

    frame_index: int
    algorithm_version: int = ALGORITHM_VERSION

    trajectory_identity: str = Field(description="The trajectory's path or stable name")
    trajectory_hash: str = ""
    topology_hash: str = ""
    entity_partition_hash: str = ""

    periodicity_policy: str = "continuous"
    ambiguity_policy: AmbiguityPolicy = "block"
    anchor_configuration: dict[str, str] = Field(default_factory=dict)
    cadence: int = DEFAULT_CADENCE

    entity_states: list[ContinuousEntityState] = Field(default_factory=list)

    def matches(self, other: "ContinuousCheckpoint") -> list[str]:
        """Every field that disagrees. Empty means the checkpoint is usable."""
        mismatches: list[str] = []
        for field in (
            "algorithm_version",
            "trajectory_identity",
            "trajectory_hash",
            "topology_hash",
            "entity_partition_hash",
            "periodicity_policy",
            "ambiguity_policy",
        ):
            if getattr(self, field) != getattr(other, field):
                mismatches.append(field)
        if self.anchor_configuration != other.anchor_configuration:
            mismatches.append("anchor_configuration")
        return mismatches

    def describe(self) -> str:
        return (
            f"frame {self.frame_index} · {len(self.entity_states):,} entities · "
            f"algorithm v{self.algorithm_version}"
        )


class CheckpointStore(BaseModel):
    """The checkpoints for one trajectory, and the rules for using them."""

    cadence: int = DEFAULT_CADENCE
    checkpoints: list[ContinuousCheckpoint] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def frames(self) -> list[int]:
        return sorted(c.frame_index for c in self.checkpoints)

    def add(self, checkpoint: ContinuousCheckpoint) -> None:
        self.checkpoints = [
            c for c in self.checkpoints if c.frame_index != checkpoint.frame_index
        ]
        self.checkpoints.append(checkpoint)
        self.checkpoints.sort(key=lambda c: c.frame_index)

    def nearest_before(self, frame_index: int) -> ContinuousCheckpoint | None:
        """The latest checkpoint at or before `frame_index`."""
        usable = [c for c in self.checkpoints if c.frame_index <= frame_index]
        return usable[-1] if usable else None

    def validate_against(
        self, expected: ContinuousCheckpoint, frame_index: int
    ) -> tuple[ContinuousCheckpoint | None, list[Diagnostic]]:
        """Pick a checkpoint for `frame_index`, or explain why none is usable."""
        candidate = self.nearest_before(frame_index)
        if candidate is None:
            return None, [
                Diagnostic(
                    code="CHECKPOINT.NONE_AVAILABLE",
                    severity="info",
                    title=f"No checkpoint at or before frame {frame_index}",
                    detail="The reconstruction starts from the first frame.",
                    source="trajectory.checkpoints",
                )
            ]

        mismatches = candidate.matches(expected)
        if mismatches:
            return None, [
                Diagnostic(
                    code="CHECKPOINT.INCOMPATIBLE",
                    severity="error",
                    title=(
                        f"The checkpoint at frame {candidate.frame_index} does not "
                        "belong to this reconstruction"
                    ),
                    detail=(
                        "It disagrees on: " + ", ".join(mismatches) + ".\n\n"
                        "The shifts it holds were computed for a different "
                        "arrangement of atoms, a different trajectory or a "
                        "different algorithm. Replaying them would move the wrong "
                        "molecules and produce a trajectory that looks plausible "
                        "and is not this one. A checkpoint is used whole or not at "
                        "all."
                    ),
                    source="trajectory.checkpoints",
                    hint="Rebuild the checkpoints for the current system.",
                )
            ]

        return candidate, [
            Diagnostic(
                code="CHECKPOINT.REUSED",
                severity="info",
                title=(
                    f"Reconstructed from checkpoint {candidate.frame_index}, "
                    f"replaying {frame_index - candidate.frame_index} frames"
                ),
                detail=candidate.describe(),
                source="trajectory.checkpoints",
            )
        ]


def checkpoint_identity(
    *,
    trajectory: Path | str,
    topology: Path | str | None,
    partition_hash: str,
    anchor_configuration: dict[str, str],
    ambiguity_policy: AmbiguityPolicy = "block",
    cadence: int = DEFAULT_CADENCE,
) -> ContinuousCheckpoint:
    """The identity a checkpoint must match, with no entity states yet.

    Built once per reconstruction and compared against every stored checkpoint,
    so the validation is one definition rather than a list of ad-hoc `if`s at
    each call site.
    """
    trajectory = Path(trajectory)
    return ContinuousCheckpoint(
        frame_index=-1,
        trajectory_identity=trajectory.name,
        trajectory_hash=hash_file(trajectory) if trajectory.is_file() else "",
        topology_hash=(
            hash_file(topology) if topology and Path(topology).is_file() else ""
        ),
        entity_partition_hash=partition_hash,
        anchor_configuration=dict(anchor_configuration),
        ambiguity_policy=ambiguity_policy,
        cadence=cadence,
    )
