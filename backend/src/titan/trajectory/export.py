"""Preparing a trajectory for playback in the viewer.

The scene is sent once: topology, identities, elements, bonds, representations.
Frames carry coordinates and nothing else — a flat `Float32Array` the renderer
can drop straight into its buffer.

Two decisions keep it small and keep it correct.

**Coordinates are written in scene order, not topology order.** The scene may
hold 2,852 of 44,052 atoms at trace detail; sending all of them would be sixteen
times the data for the same picture, and would force the viewer to reindex on
every frame. The permutation `scene index -> topology index` is computed once,
from the lineage, and applied during export.

**No identifier is repeated per frame.** `topology_atom_index` is the anchor for
anything the user is tracking, and it is resolved once through the lineage. The
animation path carries numbers, not names.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.protocol.units import Time
from titan.structure.lineage import LineageIndex
from titan.trajectory.imaging import (
    PBC_DEPENDENT,
    PeriodicityMode,
    UnitCell,
    apply_imaging,
    missing_box_diagnostic,
    molecule_partition,
)
from titan.trajectory.reader import TrajectoryReader

#: Bytes per coordinate triple: 3 x float32.
STRIDE_BYTES = 12


class TrajectoryManifest(BaseModel):
    """What the viewer needs to interpret the coordinate buffer."""

    schema_version: int = 1
    source: Path
    topology: Path | None = None
    binary: str = Field(default="frames.bin", description="Filename beside the manifest")

    frame_count: int = 0
    atom_count: int = Field(default=0, description="Atoms per frame, in scene order")
    bytes_per_frame: int = 0
    dtype: str = "float32"
    byte_order: str = "little"

    #: Physical time of each frame, as text. Cheap at these counts, and it is
    #: what the interface displays; the slider itself works on indices.
    times: list[str] = Field(default_factory=list)
    frame_interval: str | None = None
    total_time: str | None = None

    #: Frames taken from the source, so a clip can be traced back to the science.
    source_frame_indices: list[int] = Field(default_factory=list)
    stride: int = 1

    #: Which space the coordinates in the binary are in. The follow transform
    #: declares the space it consumes, and the two disagreeing means the
    #: frontend would rotate coordinates that were never imaged — so this is
    #: stated rather than assumed.
    coordinate_space: str = "raw"
    periodicity: str = "none"

    boxes: list[tuple[float, float, float, float, float, float]] = Field(
        default_factory=list
    )
    scene_to_topology: list[int] = Field(
        default_factory=list,
        description="For every scene atom, the topology index its coordinates come from",
    )
    sha256: str = ""
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=None))
        return path

    def describe(self) -> str:
        parts = [f"{self.frame_count:,} frames", f"{self.atom_count:,} atoms/frame"]
        if self.total_time:
            parts.append(self.total_time)
        parts.append(f"{self.frame_count * self.bytes_per_frame / 1e6:.1f} MB")
        return " · ".join(parts)


def build_permutation(lineage: LineageIndex, scene_atom_count: int) -> tuple[list[int], list[int]]:
    """`scene index -> topology index`, plus the scene atoms with no source.

    A scene atom with no topology counterpart cannot be animated. That is not a
    rounding error: it would keep its static position while everything around it
    moved, which reads as a rendering glitch rather than as missing data.
    """
    permutation = [-1] * scene_atom_count
    for atom in lineage.atoms:
        if atom.scene_atom_index is not None and 0 <= atom.scene_atom_index < scene_atom_count:
            permutation[atom.scene_atom_index] = atom.topology_atom_index
    unmapped = [index for index, source in enumerate(permutation) if source < 0]
    return permutation, unmapped


def export_trajectory(
    reader: TrajectoryReader,
    lineage: LineageIndex,
    scene_atom_count: int,
    output_dir: Path,
    *,
    start: int = 0,
    stop: int | None = None,
    stride: int = 1,
    max_frames: int | None = None,
    basename: str = "frames",
    periodicity: PeriodicityMode = "none",
    imaging_anchor: list[int] | None = None,
    imaging_target: list[int] | None = None,
    topology_structure=None,
) -> TrajectoryManifest:
    """Write the coordinate buffer and its manifest.

    Imaging happens here, not in the frontend. A periodic image is a per-atom
    choice and cannot be expressed as one matrix, so it has to be baked into the
    coordinates; alignment is affine and travels as nine numbers. The manifest
    records which space the result is in so the two never get confused.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = TrajectoryManifest(
        source=reader.path,
        binary=f"{basename}.bin",
        atom_count=scene_atom_count,
        bytes_per_frame=scene_atom_count * STRIDE_BYTES,
        stride=stride,
        periodicity=periodicity,
    )

    if periodicity in PBC_DEPENDENT and not reader.metadata.has_box:
        manifest.diagnostics.append(missing_box_diagnostic(periodicity))
        return manifest

    molecules = (
        molecule_partition(topology_structure)
        if periodicity == "autoimage_solute" and topology_structure is not None
        else None
    )

    permutation, unmapped = build_permutation(lineage, scene_atom_count)
    manifest.scene_to_topology = permutation

    if unmapped:
        manifest.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.UNMAPPED_SCENE_ATOMS",
                severity="critical",
                title=(
                    f"{len(unmapped):,} atoms in the scene have no coordinates in the "
                    "trajectory"
                ),
                detail=(
                    "They would stay frozen while the rest of the structure moved. The "
                    "scene and the topology describe different systems."
                ),
                source="trajectory.export",
                hint="Export the scene from the structure this topology was built from.",
            )
        )
        return manifest

    indices = list(
        range(start, min(stop or reader.metadata.frame_count, reader.metadata.frame_count), stride)
    )
    if max_frames is not None:
        indices = indices[:max_frames]

    if not indices:
        manifest.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.NO_FRAMES_SELECTED",
                severity="error",
                title="The selected range contains no frames",
                detail=f"start={start} stop={stop} stride={stride}",
                source="trajectory.export",
            )
        )
        return manifest

    order = np.asarray(permutation, dtype=np.int64)
    digest = hashlib.sha256()
    binary_path = output_dir / manifest.binary

    imaged_any = False
    with open(binary_path, "wb") as handle:
        for frame_index in indices:
            frame = reader.frame(frame_index)

            coordinates = frame.coordinates
            if periodicity != "none":
                imaged = apply_imaging(
                    coordinates,
                    mode=periodicity,
                    cell=UnitCell.from_box(frame.box),
                    molecules=molecules,
                    anchor_atoms=imaging_anchor,
                    target_atoms=imaging_target,
                )
                if imaged.blocking:
                    manifest.diagnostics.extend(imaged.blocking)
                    return manifest
                coordinates = imaged.coordinates
                imaged_any = imaged_any or imaged.applied

            # One gather per frame: scene order out of topology order.
            selected = np.asarray(coordinates, dtype="<f4")[order]
            payload = np.ascontiguousarray(selected, dtype="<f4").tobytes()
            handle.write(payload)
            digest.update(payload)

            manifest.source_frame_indices.append(frame_index)
            manifest.times.append(frame.time.format() if frame.time is not None else "")
            if frame.box is not None:
                manifest.boxes.append(frame.box)

    manifest.frame_count = len(indices)
    manifest.sha256 = digest.hexdigest()
    manifest.coordinate_space = "imaged" if imaged_any else "raw"

    interval = reader.metadata.frame_interval
    if interval is not None:
        effective = interval * stride
        manifest.frame_interval = effective.format()
        if manifest.frame_count > 1:
            manifest.total_time = (effective * (manifest.frame_count - 1)).format()

    manifest.diagnostics.append(
        Diagnostic(
            code="TRAJECTORY.EXPORTED",
            severity="info",
            title=manifest.describe(),
            detail=(
                f"Frames {indices[0]}-{indices[-1]} of the source, stride {stride}. "
                "Coordinates are in scene order; the manifest carries the permutation "
                "back to topology indices."
            ),
            source="trajectory.export",
            location=str(binary_path),
        )
    )
    return manifest


def read_frame_from_buffer(
    buffer: bytes, frame: int, atom_count: int
) -> np.ndarray:
    """Read one frame back out — used by the tests to verify the wire format."""
    offset = frame * atom_count * STRIDE_BYTES
    chunk = buffer[offset : offset + atom_count * STRIDE_BYTES]
    return np.frombuffer(chunk, dtype="<f4").reshape(atom_count, 3)


def export_continuous(
    reader: TrajectoryReader,
    lineage: LineageIndex,
    scene_atom_count: int,
    output_dir: Path,
    *,
    partition,
    bonds,
    topology: Path | None = None,
    topology_structure=None,
    semantic_atoms: set[int] | None = None,
    ambiguity_policy: str = "block",
    cadence: int = 100,
    start: int = 0,
    stop: int | None = None,
    basename: str = "continuous",
    on_progress=None,
    should_cancel=None,
) -> tuple[TrajectoryManifest, dict]:
    """Write the continuous representation in **one sequential pass**.

    Checkpoints are emitted as the pass reaches them, not rebuilt afterwards.
    The earlier version recomputed from frame 0 for every cadence point, which
    is the `n^2 / 2c` cost this docstring used to claim was inherent. It is not:
    the state at frame 100 is already in hand when frame 100 is processed, and
    serialising it is a copy of a few floats per entity.

    Replay from a checkpoint remains sequential — that is the cost of *seeking*,
    not of *building*, and the two are different operations.

    Frames are streamed: each is transformed, written and released. Holding
    5,000 frames of 275,126 atoms would be 16 GB.
    """
    from titan.trajectory.checkpoints import (
        ALGORITHM_VERSION,
        CheckpointStore,
        checkpoint_identity,
    )
    from titan.trajectory.compiled import reconstruct_compiled
    from titan.trajectory.continuity import ContinuousEntityState

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = TrajectoryManifest(
        source=reader.path,
        binary=f"{basename}.bin",
        atom_count=scene_atom_count,
        bytes_per_frame=scene_atom_count * STRIDE_BYTES,
        coordinate_space="continuous",
        periodicity="continuous",
    )

    permutation, unmapped = build_permutation(lineage, scene_atom_count)
    manifest.scene_to_topology = permutation
    if unmapped:
        manifest.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.UNMAPPED_SCENE_ATOMS",
                severity="critical",
                title=f"{len(unmapped):,} scene atoms have no coordinates",
                detail="They would stay frozen while the rest of the structure moved.",
                source="trajectory.export",
            )
        )
        return manifest, {}

    last = (stop if stop is not None else reader.metadata.frame_count) - 1
    total = last - start + 1

    identity = checkpoint_identity(
        trajectory=reader.path,
        topology=topology,
        partition_hash=partition.fingerprint(),
        anchor_configuration=partition.anchor_configuration,
        ambiguity_policy=ambiguity_policy,
        cadence=cadence,
    )
    store = CheckpointStore(cadence=cadence)

    order = np.asarray(permutation, dtype=np.int64)
    digest = hashlib.sha256()
    binary_path = output_dir / manifest.binary
    handle = open(binary_path, "wb")
    frame_records: list[dict] = []
    cancelled = {"value": False}
    checkpoint_seconds = {"value": 0.0}

    def emit(frame_index, points, record):
        """Write one frame, and a checkpoint if this is a cadence point."""
        import time as _time

        if should_cancel is not None and should_cancel():
            cancelled["value"] = True
            raise _Cancelled()

        selected = np.asarray(points, dtype="<f4")[order]
        payload = np.ascontiguousarray(selected, dtype="<f4").tobytes()
        handle.write(payload)
        digest.update(payload)

        frame = reader.frame(record.source_frame_index)
        manifest.source_frame_indices.append(record.source_frame_index)
        manifest.times.append(frame.time.format() if frame.time is not None else "")
        if frame.box is not None:
            manifest.boxes.append(frame.box)

        if (frame_index - start) % cadence == 0:
            began = _time.perf_counter()
            anchors = record.__dict__.get("_anchors")
            if anchors is not None:
                store.add(
                    identity.model_copy(
                        update={
                            "frame_index": frame_index,
                            "entity_states": [
                                ContinuousEntityState(
                                    entity_id=i,
                                    previous_unwrapped_anchor=(
                                        float(a[0]), float(a[1]), float(a[2])
                                    ),
                                    last_frame=frame_index,
                                )
                                for i, a in enumerate(anchors)
                            ],
                        }
                    )
                )
            checkpoint_seconds["value"] += _time.perf_counter() - began

        frame_records.append(
            {
                "frame_index": record.frame_index,
                "source_frame_index": record.source_frame_index,
                "entities_placed": record.entities_placed,
                "entities_shifted": record.entities_shifted,
                "atoms_rejoined": record.atoms_rejoined,
                "ambiguous_entities": len(record.ambiguities),
            }
        )
        if on_progress is not None:
            on_progress(frame_index - start + 1, total, record)

    try:
        result = reconstruct_compiled(
            reader, partition, bonds,
            start_frame=start, end_frame=last,
            semantic_atoms=semantic_atoms,
            ambiguity_policy=ambiguity_policy,
            topology=topology_structure,
            on_frame=emit,
        )
    except _Cancelled:
        handle.close()
        manifest.diagnostics.append(
            Diagnostic(
                code="TRAJECTORY.EXPORT_CANCELLED",
                severity="warning",
                title="The continuous export was cancelled",
                detail=(
                    f"{len(frame_records)} of {total} frames were written before "
                    "the cancellation. The cache is marked incomplete and will not "
                    "open as a valid artifact."
                ),
                source="trajectory.export",
            )
        )
        return manifest, {"complete": False, "frames": frame_records}
    finally:
        if not handle.closed:
            handle.close()

    manifest.diagnostics.extend(result.diagnostics)
    if not result.ok:
        return manifest, {"complete": False, "frames": frame_records}

    manifest.frame_count = len(frame_records)
    manifest.sha256 = digest.hexdigest()
    interval = reader.metadata.frame_interval
    if interval is not None:
        manifest.frame_interval = interval.format()
        if manifest.frame_count > 1:
            manifest.total_time = (interval * (manifest.frame_count - 1)).format()

    checkpoints = store.frames
    for record in frame_records:
        nearest = max((f for f in checkpoints if f <= record["frame_index"]), default=start)
        record["checkpoint"] = nearest
        record["frames_replayed"] = record["frame_index"] - nearest

    payload = {
        "schema_version": 1,
        "complete": True,
        "regime": "continuous",
        "algorithm_version": ALGORITHM_VERSION,
        "cadence": cadence,
        "ambiguity_policy": ambiguity_policy,
        "entity_count": result.entity_count,
        "entity_partition_hash": partition.fingerprint(),
        "entity_counts": partition.counts(),
        "anchor_configuration": partition.anchor_configuration,
        "checkpoint_frames": checkpoints,
        "checkpoint_seconds": round(checkpoint_seconds["value"], 4),
        "frames": frame_records,
    }
    return manifest, payload


class _Cancelled(Exception):
    """Raised inside the streaming callback to unwind the export."""
