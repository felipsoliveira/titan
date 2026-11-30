"""How much does the continuous representation cost at production scale?

Measured before anything is optimised, on the system this project was built for:
275,126 atoms, 80,030 residues, a truncated octahedron.

Two cases, because they answer different questions:

* **synthetic motion, real scale.** The real 275k trajectories are 3.3 GB ASCII
  `mdcrd`, which has no index — benchmarking against one would mostly measure a
  sequential text parse. Frames are generated from the real topology, the real
  cell and the real restart coordinates, with small displacements. The cost of
  the export depends on atom count, entity count and frame count, not on whether
  the motion is physical, so this measures the pipeline honestly. It is labelled
  synthetic because it is.

* **real motion, smaller scale.** `protein_only.nc`, 1000 frames of 43,752
  atoms, straight from the production run.

Nothing here is tuned. The point is to have numbers first.
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend" / "src"))

from titan.presentation import build_structure_view  # noqa: E402
from titan.structure import build_lineage, identity_mapping, read_snapshot  # noqa: E402
from titan.trajectory import (  # noqa: E402
    TrajectoryReader,
    UnitCell,
    bond_map,
    build_entity_partition,
    export_continuous,
    export_trajectory,
    unambiguous_radius,
)

_PF = Path("/home/girias/Documents/Pfpk2")
PFPK2 = next(iter(sorted(_PF.glob("*tetra"))), _PF / "not-here")    # the tetramer project, found by its suffix
REAL = Path("/home/girias/Documents/Pfpk2/verachem/reference_holo_results/rep1")


def peak_memory_mb() -> float:
    """Peak resident set size of this process, in megabytes."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Stopwatch:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start


def synthesise(topology: Path, restart: Path, output: Path, frames: int) -> Path:
    """Real topology, real cell, real coordinates; small synthetic displacements."""
    import parmed
    from parmed.amber import NetCDFTraj

    if output.is_file():
        return output

    structure = parmed.load_file(str(topology), xyz=str(restart))
    coordinates = np.asarray(structure.coordinates, dtype="f8")
    rng = np.random.default_rng(11)

    handle = NetCDFTraj.open_new(str(output), len(coordinates), True, title="bench")
    current = coordinates
    for _ in range(frames):
        current = current + rng.normal(scale=0.25, size=current.shape)
        handle.add_coordinates(current)
        handle.add_box(list(structure.box))
    handle.close()
    return output


def run_case(
    name: str,
    topology: Path,
    structure_pdb: Path | None,
    trajectory: Path,
    workdir: Path,
    *,
    frames: int,
    cadence: int,
) -> dict:
    import parmed

    result: dict = {"case": name, "trajectory": trajectory.name}
    workdir.mkdir(parents=True, exist_ok=True)

    with Stopwatch() as watch:
        structure = parmed.load_file(str(topology))
    result["load_topology_s"] = round(watch.seconds, 2)
    result["atoms"] = len(structure.atoms)
    result["residues"] = len(structure.residues)
    result["bonds"] = len(structure.bonds)

    cell = UnitCell(
        lengths=tuple(float(v) for v in structure.box[:3]),
        angles=tuple(float(v) for v in structure.box[3:]),
    )
    result["cell"] = cell.describe()
    result["unambiguous_radius_A"] = round(unambiguous_radius(cell), 2)

    # The lineage needs a structure file; without one, fall back to a topology
    # identity so the benchmark still measures the export rather than skipping.
    if structure_pdb is not None and structure_pdb.is_file():
        snapshot = read_snapshot(structure_pdb)
        mapping = identity_mapping(snapshot)
        view = build_structure_view(snapshot, detail="full")
        lineage = build_lineage(mapping, topology=topology, scene=view)
        scene_atoms = len(view.atoms)
    else:
        from titan.structure.plan import PreparationMapping, ResidueMappingEntry

        mapping = PreparationMapping(source=topology)
        for index, residue in enumerate(structure.residues, start=1):
            mapping.entries.append(
                ResidueMappingEntry(
                    original_chain="", original_resseq=residue.number or index,
                    original_resname=residue.name, prepared_chain="",
                    prepared_resseq=residue.number or index,
                    prepared_resname=residue.name, tleap_index=index,
                )
            )
        lineage = build_lineage(mapping, topology=topology)
        # Draw every atom: the export cost scales with what is written.
        for position, atom in enumerate(lineage.atoms):
            object.__setattr__(atom, "scene_atom_index", position)
        scene_atoms = len(lineage.atoms)
    result["scene_atoms"] = scene_atoms

    with Stopwatch() as watch:
        partition = build_entity_partition(structure, lineage)
    result["partition_s"] = round(watch.seconds, 2)
    result["entities"] = len(partition.entities)
    result["entity_counts"] = partition.counts()

    with Stopwatch() as watch:
        bonds = bond_map(structure)
    result["bond_map_s"] = round(watch.seconds, 2)

    reader = TrajectoryReader(trajectory)
    total = min(frames, reader.metadata.frame_count)
    result["frames"] = total

    baseline = peak_memory_mb()

    with Stopwatch() as watch:
        seekable = export_trajectory(
            reader, lineage, scene_atoms, workdir / "seek",
            stop=total, periodicity="none",
        )
    result["seekable_s"] = round(watch.seconds, 2)
    result["seekable_fps"] = round(total / watch.seconds, 1) if watch.seconds else None
    result["seekable_MB"] = round(
        seekable.frame_count * seekable.bytes_per_frame / 1e6, 1
    )
    result["memory_after_seekable_MB"] = round(peak_memory_mb(), 1)

    with Stopwatch() as watch:
        continuous, payload = export_continuous(
            reader, lineage, scene_atoms, workdir / "cont",
            partition=partition, bonds=bonds, topology=topology,
            stop=total, cadence=cadence,
            ambiguity_policy="warn_and_choose_deterministically",
        )
    result["continuous_s"] = round(watch.seconds, 2)
    result["continuous_fps"] = round(total / watch.seconds, 1) if watch.seconds else None
    result["continuous_MB"] = round(
        continuous.frame_count * continuous.bytes_per_frame / 1e6, 1
    )
    result["checkpoints"] = payload.get("checkpoint_frames", [])
    result["ambiguous_total"] = sum(
        f["ambiguous_entities"] for f in payload.get("frames", [])
    )
    result["atoms_rejoined_total"] = sum(
        f["atoms_rejoined"] for f in payload.get("frames", [])
    )
    result["peak_memory_MB"] = round(peak_memory_mb(), 1)
    result["memory_over_baseline_MB"] = round(peak_memory_mb() - baseline, 1)

    if result["seekable_s"] and result["continuous_s"]:
        result["continuous_vs_seekable"] = round(
            result["continuous_s"] / result["seekable_s"], 1
        )

    # The checkpoint cost is the replay: each one re-runs from the start.
    if result["checkpoints"]:
        result["checkpoint_count"] = len(result["checkpoints"])
        result["checkpoint_replay_frames"] = sum(result["checkpoints"])

    reader.close()
    shutil.rmtree(workdir, ignore_errors=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=25)
    parser.add_argument("--cadence", type=int, default=10)
    parser.add_argument("--output", default="benchmark_continuous.json")
    parser.add_argument("--workdir", default="/tmp/titan_bench")
    parser.add_argument("--skip-large", action="store_true")
    args = parser.parse_args()

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    results = []

    if not args.skip_large and (PFPK2 / "system.parm7").is_file():
        print("synthesising a 275k-atom trajectory (real topology, real cell) ...",
              flush=True)
        synthetic = synthesise(
            PFPK2 / "system.parm7", PFPK2 / "system.rst7",
            workdir / "bench275k.nc", args.frames,
        )
        print("  running the 275k case ...", flush=True)
        results.append(
            run_case(
                "275k atoms · synthetic motion · real topology and cell",
                PFPK2 / "system.parm7", None, synthetic, workdir / "big",
                frames=args.frames, cadence=args.cadence,
            )
        )
        print(json.dumps(results[-1], indent=2), flush=True)

    real = REAL / "protein_only.nc"
    if real.is_file():
        print("  running the real-motion case ...", flush=True)
        # protein_only.nc has no matching topology on disk; use the solvated one
        # only if the atom counts agree, otherwise skip rather than mislead.
        from parmed.amber import NetCDFTraj

        handle = NetCDFTraj.open_old(str(real))
        import parmed

        candidate = parmed.load_file(str(PFPK2 / "system.parm7"))
        if len(candidate.atoms) != handle.atom:
            print(
                f"  skipped: {real.name} has {handle.atom:,} atoms and the only "
                f"topology on disk has {len(candidate.atoms):,}. A benchmark "
                "against a mismatched topology would measure nothing.",
                flush=True,
            )
        else:
            results.append(
                run_case(
                    "real motion", PFPK2 / "system.parm7", None, real,
                    workdir / "real", frames=args.frames, cadence=args.cadence,
                )
            )
            print(json.dumps(results[-1], indent=2), flush=True)

    Path(args.output).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
