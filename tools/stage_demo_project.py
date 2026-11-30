"""Stage a demo project: a real protocol and a real trajectory, on disk.

The desktop discovers protocols and trajectories by walking the project for
their manifests. It cannot compile either one in this build, so a demonstration
of the viewers needs both to exist first — produced by the same code paths the
CLI uses, against real topology and real coordinates.

No fixtures are invented here. The protocol is compiled and its masks resolved
against the prmtop; the trajectory is read from a `.mdcrd` and exported through
`export_trajectory`, which is what the viewer will read back.

Usage:
    stage_demo_project.py PROJECT_ROOT [--system DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from titan.presentation import build_structure_view
from titan.presentation.protocol_view import build_protocol_view
from titan.protocol import (
    MinimizationSpec,
    ProtocolSpec,
    RestraintSpec,
    SelectionResolver,
    SelectionSpec,
    StageSpec,
    validate_protocol,
)
from titan.structure import build_lineage, identity_mapping, read_snapshot
from titan.trajectory.imaging import UnitCell
from titan.trajectory import (
    TrajectoryReader,
    build_follow_plan,
    environment_payload,
    export_trajectory,
    find_local_environment,
    resolve_target_atom,
    transform_payload,
)


def stage_protocol(root: Path, system: Path) -> dict:
    """Compile a restrained minimisation and write its view.

    The restraint is `solute_heavy_atoms`, which is the interesting case: the
    count has to come from an ToolMask evaluated against the topology, and the
    number of atoms *drawn* is smaller because the scene is at backbone detail.
    Conflating those two is how an interface tells a user that a restraint holds
    fewer atoms than it holds.
    """
    snapshot = read_snapshot(system / "system_solvated.pdb")
    mapping = identity_mapping(snapshot)
    view = build_structure_view(snapshot, detail="backbone")
    resolver = SelectionResolver(
        mapping,
        topology=system / "system.parm7",
        # Without these the composition still reports what the selection holds
        # and omits, and cannot report what the omissions touch — that is a
        # distance, and distances need positions.
        coordinates=system / "system.rst7",
    )

    protocol = validate_protocol(
        ProtocolSpec(
            name="Restrained minimisation",
            stages=[
                StageSpec(
                    id="min-solute",
                    type="minimization",
                    continues_previous=False,
                    minimization=MinimizationSpec(
                        max_cycles=5000,
                        steepest_descent_cycles=2500,
                        energy_interval_cycles=500,
                    ),
                    restraints=RestraintSpec(
                        selection=SelectionSpec(semantic="solute_heavy_atoms"),
                        force_constant=10.0,
                    ),
                ),
            ],
        ),
        resolver=resolver,
    )
    if not protocol.ok:
        raise SystemExit(
            "the protocol did not compile: "
            + "; ".join(d.title for d in protocol.blocking)
        )

    out = root / "protocols" / "restrained-minimisation"
    out.mkdir(parents=True, exist_ok=True)
    rendered = build_protocol_view(
        protocol, view, mapping, topology=system / "system.parm7"
    )
    (out / "protocol.json").write_text(rendered.model_dump_json(indent=2))

    projection = rendered.stages[0].restraint.projection
    return {
        "mask": projection.tool_mask,
        "topology_atoms": projection.topology_atom_count,
        "drawn": projection.scene_atom_count,
        "omitted": projection.omitted_by_detail,
    }


def stage_trajectory(root: Path, system: Path, frames: int, centre: int) -> dict:
    """Export a coordinate buffer the viewer can stream, and its two plans."""
    snapshot = read_snapshot(system / "system_solvated.pdb")
    mapping = identity_mapping(snapshot)
    view = build_structure_view(snapshot, detail="backbone")
    # The lineage is what ties a scene atom to its row in the coordinate file.
    # Without it the export would have to assume the two orders agree, which is
    # exactly the assumption that puts a carbon's coordinates on a nitrogen.
    lineage = build_lineage(mapping, topology=system / "system.parm7", scene=view)

    # The coordinates live beside the run that produced them, not at the top of
    # the system directory, so this walks.
    source = next(iter(sorted(system.rglob("*.mdcrd"))), None) or next(
        iter(sorted(system.rglob("*.nc"))), None
    )
    if source is None:
        raise SystemExit(f"no trajectory in {system}")

    out = root / "trajectories" / source.stem
    out.mkdir(parents=True, exist_ok=True)
    # The reader reads the atom count out of the file itself.
    reader = TrajectoryReader(source)
    manifest = export_trajectory(
        reader,
        lineage,
        scene_atom_count=len(view.atoms),
        output_dir=out,
        max_frames=frames,
    )
    # `export_trajectory` writes the buffer and returns the manifest; writing
    # the manifest is the caller's, because the name is how the project finds it.
    manifest.write(out / "trajectory.json")

    # A follow plan and a local environment, beside the coordinates.
    #
    # Both are precomputed per frame and self-contained. The slider seeks, and
    # frame 900 must not depend on having drawn 899 — a viewer that accumulated
    # state would show a different molecule depending on how you arrived at the
    # frame.
    target = resolve_target_atom(lineage, centre)
    if target is None:
        raise SystemExit(f"topology atom {centre} is not in this lineage")
    plan = build_follow_plan(
        reader, lineage, target,
        camera="follow", representation="raw",
        frame_indices=list(range(manifest.frame_count)),
    )
    (out / "follow.json").write_text(json.dumps(transform_payload(plan), indent=None))

    shells = []
    for index in range(manifest.frame_count):
        frame = reader.frame(index)
        # The cell comes from the frame's own box, not from the topology: a
        # constant-pressure run changes it every frame, and using a fixed one
        # would pick the wrong periodic image as the box drifts.
        shells.append(
            find_local_environment(
                frame.coordinates,
                centre,
                radius="6 Å",
                cell=UnitCell.from_box(frame.box),
                lineage=lineage,
                frame_index=index,
                source_frame_index=index,
            )
        )
    (out / "environment.json").write_text(
        json.dumps(environment_payload(shells), indent=None)
    )

    return {
        "frames": manifest.frame_count,
        "atoms": manifest.atom_count,
        "follow_target": target.label,
        "neighbours_frame_0": len(shells[0].hits),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--system", type=Path, default=next(iter(sorted(Path("/home/girias/Documents/Pfpk2").glob("*tetra"))), Path("/not-here")) / "tetralocal"
    )
    # Twelve frames of this system is ~35 MB of buffer. The inline transport
    # refuses above 64 MiB, and 25 frames of a 242,835-atom scene is 72 MB —
    # which is a real limit worth having, not a number to raise for a demo.
    parser.add_argument("--frames", type=int, default=12)
    # The ligand-bearing build has a restart and no trajectory. Staging is asked
    # for what exists rather than guessing and half-failing.
    parser.add_argument("--no-trajectory", action="store_true")
    # A protein atom rather than a water, so the shell around it is worth
    # looking at. Topology index 10 is in the first residue of chain A.
    parser.add_argument("--centre", type=int, default=10)
    args = parser.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    result = {"protocol": stage_protocol(args.root, args.system)}
    if not args.no_trajectory:
        result["trajectory"] = stage_trajectory(
            args.root, args.system, args.frames, args.centre
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
