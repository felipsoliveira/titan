"""Describing a protocol in the terms it will actually run in.

`describe()` reads the same derived values the compiler writes. It reports the
duration that will be simulated, not the one that was typed; the mask that was
compiled, not the selection that was asked for; the number of frames that will
exist, not an estimate. Where they differ from the request, it says so.
"""

from __future__ import annotations

from titan.protocol.validated import ValidatedProtocol, ValidatedStage

_SEVERITY_MARK = {"info": "·", "warning": "!", "error": "✗", "critical": "✗"}


def describe_stage(stage: ValidatedStage, *, index: int | None = None) -> str:
    spec = stage.spec
    heading = f"Stage {index} — {spec.name}" if index is not None else spec.name
    lines = [heading, "=" * len(heading), ""]

    if not spec.enabled:
        lines.append("Disabled; it will not be generated.")
        return "\n".join(lines)

    if spec.type == "minimization":
        minim = spec.minimization
        assert minim is not None
        lines.append(f"Cycles: {minim.max_cycles:,}")
        lines.append(
            f"  steepest descent for the first {minim.steepest_descent_cycles:,}, "
            "conjugate gradient thereafter"
        )
        lines.append(f"Energy report every {minim.energy_interval_cycles:,} cycles")
    else:
        timing = stage.timing
        assert timing is not None
        lines.append(f"Duration requested: {timing.duration_requested.format()}")
        lines.append(f"Timestep: {timing.timestep.format()}")
        lines.append(f"Calculated steps: {timing.nstlim:,}")
        if not timing.exact:
            lines.append(
                f"  ! would actually run {timing.duration_actual.format()} — "
                "this protocol will not compile"
            )
        lines.append(f"Ensemble: {spec.ensemble}")

        temperature = spec.temperature
        if temperature.is_ramp:
            lines.append(
                f"Temperature: {temperature.start_kelvin:g} K -> "
                f"{temperature.end_kelvin:g} K over the whole stage"
            )
        else:
            lines.append(f"Target temperature: {temperature.end_kelvin:g} K")
        lines.append(f"  thermostat: {temperature.thermostat}")

        if spec.pressure.enabled:
            lines.append(f"Target pressure: {spec.pressure.target_bar:g} bar")
            lines.append(f"  barostat: {spec.pressure.barostat}")

        lines.append(f"Bond constraints: {spec.bond_constraints}")

    if spec.restraints is not None and stage.restraint is not None:
        lines.append("")
        lines.append("Restraint:")
        lines.append(f"  Selection: {stage.restraint.label}")
        lines.append(f"  Resolved topology mask: {stage.restraint.tool_mask or '(empty)'}")
        if stage.restraint.topology_atom_count is not None:
            lines.append(f"  Atoms held: {stage.restraint.topology_atom_count:,}")
        if stage.restraint.tleap_indices:
            lines.append(f"  Residues: {len(stage.restraint.tleap_indices):,}")
        lines.append(
            f"  Force constant: {spec.restraints.force_constant:g} kcal mol^-1 A^-2"
        )

    outputs = [
        ("Coordinates", stage.trajectory),
        ("Energies", stage.energy),
        ("Restarts", stage.restart),
    ]
    written = [(name, derived) for name, derived in outputs if derived is not None]
    if written:
        lines.append("")
        lines.append("Output:")
        for name, derived in written:
            lines.append(f"  {name} {derived.describe()}")
        if stage.trajectory:
            lines.append(f"  {stage.trajectory.occurrences:,} trajectory frames")

    if spec.replicas > 1:
        lines.append("")
        lines.append(f"Replicas: {spec.replicas}")
        lines.append(
            "  seeds: " + ", ".join(str(seed) for seed in stage.replica_seeds)
        )

    if stage.reads_restart_from:
        lines.append("")
        lines.append(f"Continues from: {stage.reads_restart_from}")

    if stage.diagnostics:
        lines.append("")
        lines.append("Findings:")
        for diagnostic in stage.diagnostics:
            lines.append(
                f"  {_SEVERITY_MARK[diagnostic.severity]} {diagnostic.title}"
            )

    return "\n".join(lines)


def describe(protocol: ValidatedProtocol) -> str:
    """The whole protocol, in effective values."""
    lines = [
        protocol.name,
        "#" * len(protocol.name),
        "",
        f"Stages: {len(protocol.stages)}",
        f"Total simulated time: {protocol.total_duration.format()}",
        f"Total trajectory frames: {protocol.total_frames:,}",
        f"Protocol digest: {protocol.digest()[:16]}",
        "",
    ]

    for index, stage in enumerate(protocol.stages, start=1):
        lines.append(describe_stage(stage, index=index))
        lines.append("")

    if protocol.diagnostics:
        lines.append("Protocol-level findings")
        lines.append("-----------------------")
        for diagnostic in protocol.diagnostics:
            lines.append(f"  {_SEVERITY_MARK[diagnostic.severity]} {diagnostic.title}")
        lines.append("")

    blocking = protocol.blocking
    lines.append(
        f"Verdict: {'READY' if not blocking else f'BLOCKED ({len(blocking)} findings)'}"
    )
    return "\n".join(lines)


def summary_line(protocol: ValidatedProtocol) -> str:
    """One line, for a status bar."""
    return (
        f"{len(protocol.stages)} stages · {protocol.total_duration.format()} · "
        f"{protocol.total_frames:,} frames · "
        f"{'ready' if protocol.ok else f'{len(protocol.blocking)} blocking'}"
    )
