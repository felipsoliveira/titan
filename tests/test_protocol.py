"""Protocol derivation, validation and compilation.

The acceptance criteria for this module, in order: a physical duration survives
a change of timestep; an inexact division is never rounded; masks come from the
real topology; and `describe()` and the generated files never disagree.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from titan.protocol import (
    MinimizationSpec,
    OutputSpec,
    PressureSpec,
    ProtocolCompiler,
    ProtocolSpec,
    RestraintSpec,
    SelectionResolver,
    SelectionSpec,
    StageSpec,
    TemperatureSpec,
    Time,
    compile_stage,
    describe,
    standard_protocol,
    validate_protocol,
)
from titan.protocol.selection import compress_ranges
from titan.structure.plan import PreparationMapping, ResidueMappingEntry


# ------------------------------------------------------------------ helpers


def mapping_for(names: list[str]) -> PreparationMapping:
    """A mapping with one residue per name, numbered in order."""
    mapping = PreparationMapping(source=Path("test.pdb"))
    for index, name in enumerate(names, start=1):
        mapping.entries.append(
            ResidueMappingEntry(
                original_chain="A",
                original_resseq=700 + index,
                original_resname=name,
                prepared_chain="A",
                prepared_resseq=index,
                prepared_resname=name,
                tleap_index=index,
            )
        )
    return mapping


@pytest.fixture
def resolver() -> SelectionResolver:
    # Ten alanines, two ligands, four potassiums, three waters.
    return SelectionResolver(
        mapping_for(["ALA"] * 10 + ["ADP", "PEP"] + ["K"] * 4 + ["WAT"] * 3)
    )


def dynamics_stage(**overrides) -> StageSpec:
    base = dict(
        id="stage-test",
        type="production",
        duration=Time.parse("200 ps"),
        timestep=Time.parse("2 fs"),
        ensemble="NVT",
        continues_previous=False,
    )
    base.update(overrides)
    return StageSpec(**base)


def one_stage(stage: StageSpec, resolver=None):
    return validate_protocol(
        ProtocolSpec(name="t", stages=[stage]), resolver=resolver
    )


def codes(protocol) -> set[str]:
    return {d.code for d in protocol.all_diagnostics}


# ------------------------------------------------ criteria 1, 2, 3: timing


def test_criterion_1_changing_the_timestep_changes_the_step_count():
    counts = {}
    for step in ("1 fs", "2 fs", "4 fs"):
        protocol = one_stage(dynamics_stage(timestep=Time.parse(step)))
        counts[step] = protocol.stages[0].timing.nstlim
    assert counts == {"1 fs": 200_000, "2 fs": 100_000, "4 fs": 50_000}


def test_criterion_2_the_physical_duration_is_preserved():
    for step in ("1 fs", "2 fs", "4 fs"):
        protocol = one_stage(dynamics_stage(timestep=Time.parse(step)))
        timing = protocol.stages[0].timing
        assert timing.exact
        assert timing.duration_actual == Time.parse("200 ps")
        assert timing.timestep * timing.nstlim == Time.parse("200 ps")


def test_criterion_3_an_inexact_duration_blocks_rather_than_rounds():
    protocol = one_stage(
        dynamics_stage(duration=Time.parse("1 ps"), timestep=Time.parse("3 fs"))
    )
    assert not protocol.ok
    assert "PROTOCOL.DURATION_NOT_DIVISIBLE" in codes(protocol)

    finding = next(
        d for d in protocol.all_diagnostics
        if d.code == "PROTOCOL.DURATION_NOT_DIVISIBLE"
    )
    assert "999 fs" in finding.detail and "1002 fs" in finding.detail


def test_a_blocked_protocol_refuses_to_compile(tmp_path):
    protocol = one_stage(
        dynamics_stage(duration=Time.parse("1 ps"), timestep=Time.parse("3 fs"))
    )
    with pytest.raises(ValueError, match="blocking"):
        ProtocolCompiler(protocol).compile(tmp_path)


# ------------------------------------------- criterion 4: output intervals


def test_criterion_4_output_intervals_keep_their_physical_meaning():
    """Changing dt must not change how often anything is written."""
    for step, expected in (("1 fs", 10_000), ("2 fs", 5_000), ("4 fs", 2_500)):
        protocol = one_stage(
            dynamics_stage(
                timestep=Time.parse(step),
                output=OutputSpec(trajectory_interval=Time.parse("10 ps")),
            )
        )
        trajectory = protocol.stages[0].trajectory
        assert trajectory.steps == expected, step
        assert trajectory.actual == Time.parse("10 ps")
        assert trajectory.occurrences == 20


def test_an_indivisible_interval_blocks():
    protocol = one_stage(
        dynamics_stage(output=OutputSpec(trajectory_interval=Time.parse("3 fs")))
    )
    assert "PROTOCOL.INTERVAL_NOT_DIVISIBLE" in codes(protocol)


def test_an_interval_longer_than_the_stage_blocks():
    protocol = one_stage(
        dynamics_stage(
            duration=Time.parse("100 ps"),
            output=OutputSpec(trajectory_interval=Time.parse("200 ps")),
        )
    )
    assert "PROTOCOL.INTERVAL_EXCEEDS_DURATION" in codes(protocol)


# ---------------------------------------- criteria 5, 6: masks and the ions


def test_criterion_5_masks_come_from_the_mapping(resolver):
    resolved = resolver.resolve(SelectionSpec(semantic="protein_heavy_atoms"))
    assert resolved.tool_mask == ":1-10&!@H="
    assert resolved.tleap_indices == list(range(1, 11))


def test_ligands_ions_and_water_are_separated(resolver):
    assert resolver.resolve(SelectionSpec(semantic="ligands")).tool_mask == ":11-12"
    assert resolver.resolve(SelectionSpec(semantic="ions")).tool_mask == ":13-16"
    assert resolver.resolve(SelectionSpec(semantic="water")).tool_mask == ":17-19"


def test_criterion_6_the_four_potassiums_select_independently(resolver):
    """Each ion is addressable on its own, by its original identity."""
    masks = {}
    for index in range(4):
        uid = f"1/A/{713 + index}#1"
        resolved = resolver.resolve(
            SelectionSpec(semantic="selected_residues", residue_uids=[uid])
        )
        masks[uid] = resolved.tool_mask
        assert len(resolved.tleap_indices) == 1

    assert len(set(masks.values())) == 4, masks
    assert sorted(masks.values()) == [":13", ":14", ":15", ":16"]


def test_selecting_all_four_gives_one_compressed_range(resolver):
    resolved = resolver.resolve(
        SelectionSpec(
            semantic="selected_residues",
            residue_uids=[f"1/A/{713 + i}#1" for i in range(4)],
        )
    )
    assert resolved.tool_mask == ":13-16"
    assert resolved.tleap_indices == [13, 14, 15, 16]


def test_a_residue_from_another_structure_is_rejected(resolver):
    resolved = resolver.resolve(
        SelectionSpec(semantic="selected_residues", residue_uids=["1/Z/999#1"])
    )
    assert any(d.code == "SELECTION.UNKNOWN_RESIDUE" for d in resolved.diagnostics)


def test_an_empty_selection_is_an_error():
    """A restraint on nothing is indistinguishable from no restraint."""
    resolver = SelectionResolver(mapping_for(["WAT", "WAT"]))
    resolved = resolver.resolve(SelectionSpec(semantic="ligands"))
    assert any(d.code == "SELECTION.EMPTY" and d.blocking for d in resolved.diagnostics)


def test_a_raw_mask_is_allowed_but_flagged(resolver):
    resolved = resolver.resolve(
        SelectionSpec(semantic="custom_mask", raw_mask=":1-5@CA")
    )
    assert resolved.tool_mask == ":1-5@CA"
    assert any(d.code == "SELECTION.RAW_MASK" for d in resolved.diagnostics)


def test_restraints_without_a_topology_block():
    protocol = one_stage(
        dynamics_stage(restraints=RestraintSpec(force_constant=5.0)), resolver=None
    )
    assert "PROTOCOL.NO_TOPOLOGY" in codes(protocol)


@pytest.mark.parametrize(
    "numbers,expected",
    [
        ([1, 2, 3], "1-3"),
        ([1, 3, 5], "1,3,5"),
        ([1, 2, 3, 7, 9, 10], "1-3,7,9-10"),
        ([5], "5"),
        ([], ""),
    ],
)
def test_range_compression(numbers, expected):
    assert compress_ranges(numbers) == expected


# -------------------------------------------------------------- validation


def test_npt_without_a_barostat_blocks():
    protocol = one_stage(dynamics_stage(ensemble="NPT"))
    assert "PROTOCOL.NPT_WITHOUT_BAROSTAT" in codes(protocol)


def test_pressure_in_nvt_blocks():
    protocol = one_stage(
        dynamics_stage(ensemble="NVT", pressure=PressureSpec(enabled=True))
    )
    assert "PROTOCOL.PRESSURE_IN_FIXED_VOLUME" in codes(protocol)


def test_heating_without_a_ramp_blocks():
    protocol = one_stage(
        dynamics_stage(
            type="heating",
            temperature=TemperatureSpec(start_kelvin=300, end_kelvin=300),
        )
    )
    assert "PROTOCOL.HEATING_WITHOUT_RAMP" in codes(protocol)


def test_a_long_timestep_without_constraints_blocks():
    protocol = one_stage(
        dynamics_stage(timestep=Time.parse("2 fs"), bond_constraints="none")
    )
    assert "PROTOCOL.TIMESTEP_TOO_LONG" in codes(protocol)


def test_four_femtoseconds_warns_about_mass_repartitioning():
    protocol = one_stage(dynamics_stage(timestep=Time.parse("4 fs")))
    assert "PROTOCOL.TIMESTEP_NEEDS_HMR" in codes(protocol)


def test_continuing_from_nothing_blocks():
    protocol = one_stage(dynamics_stage(continues_previous=True))
    assert "PROTOCOL.NO_PREVIOUS_STAGE" in codes(protocol)


def test_two_stages_sharing_an_id_block():
    """Seeds are derived from the id: sharing one makes replicas identical."""
    stage = dynamics_stage(id="stage-same")
    second = stage.model_copy(update={"continues_previous": True})
    protocol = validate_protocol(ProtocolSpec(name="t", stages=[stage, second]))

    assert "PROTOCOL.DUPLICATE_STAGE_ID" in codes(protocol)
    assert not protocol.ok
    # The generated filenames themselves cannot collide: they carry their order.
    assert protocol.stages[0].output_basename != protocol.stages[1].output_basename


def test_a_restrained_production_warns(resolver):
    protocol = one_stage(
        dynamics_stage(
            type="production",
            restraints=RestraintSpec(
                selection=SelectionSpec(semantic="protein_heavy_atoms"),
                force_constant=10.0,
            ),
        ),
        resolver=resolver,
    )
    assert "PROTOCOL.RESTRAINED_PRODUCTION" in codes(protocol)


def test_an_empty_protocol_blocks():
    protocol = validate_protocol(ProtocolSpec(name="t", stages=[]))
    assert "PROTOCOL.EMPTY" in codes(protocol)


def test_disabled_stages_are_skipped():
    stage = dynamics_stage(enabled=False)
    other = dynamics_stage(id="stage-other")
    protocol = validate_protocol(ProtocolSpec(name="t", stages=[stage, other]))
    assert len(protocol.stages) == 1
    assert protocol.stages[0].spec.id == "stage-other"


# ---------------------------------------- criterion 10: replicas and seeds


def test_criterion_10_replicas_get_distinct_seeds():
    protocol = one_stage(dynamics_stage(replicas=5, seed=1234))
    seeds = protocol.stages[0].replica_seeds
    assert len(seeds) == 5
    assert len(set(seeds)) == 5
    assert seeds[0] == 1234


def test_seeds_are_reproducible_without_being_specified():
    first = one_stage(dynamics_stage(replicas=3)).stages[0].replica_seeds
    second = one_stage(dynamics_stage(replicas=3)).stages[0].replica_seeds
    assert first == second
    assert len(set(first)) == 3


def test_different_stages_get_different_seeds():
    a = one_stage(dynamics_stage(id="stage-a")).stages[0].replica_seeds
    b = one_stage(dynamics_stage(id="stage-b")).stages[0].replica_seeds
    assert a != b


# ---------------------------------- criteria 7, 8, 9: describe, io, digest


def test_criterion_7_describe_and_the_files_agree(tmp_path, resolver):
    protocol = validate_protocol(
        standard_protocol(production_length="10 ns"), resolver=resolver
    )
    assert protocol.ok, [d.title for d in protocol.blocking]

    text = describe(protocol)
    ProtocolCompiler(protocol).compile(tmp_path)

    for stage in protocol.stages:
        if stage.timing is None:
            continue
        mdin = (tmp_path / f"{stage.output_basename}.in").read_text()

        assert f"nstlim={stage.timing.nstlim}," in mdin
        assert f"{stage.timing.nstlim:,}" in text, "describe must show the same steps"

        if stage.trajectory:
            assert f"ntwx={stage.trajectory.steps}," in mdin
            assert f"{stage.trajectory.steps:,} steps" in text
        if stage.energy:
            assert f"ntpr={stage.energy.steps}," in mdin


def test_criterion_8_serialising_changes_no_value(resolver):
    protocol = validate_protocol(standard_protocol(), resolver=resolver)
    payload = protocol.model_dump_json()
    from titan.protocol.validated import ValidatedProtocol

    reloaded = ValidatedProtocol.model_validate_json(payload)

    assert reloaded.digest() == protocol.digest()
    for before, after in zip(protocol.stages, reloaded.stages):
        assert before.timing == after.timing
        assert before.replica_seeds == after.replica_seeds
        assert before.output_basename == after.output_basename


def test_the_spec_survives_a_round_trip():
    spec = standard_protocol(production_length="250 ns", timestep="4 fs")
    reloaded = ProtocolSpec.model_validate_json(spec.model_dump_json())
    assert reloaded.total_duration == spec.total_duration
    assert reloaded.stages[-1].duration == Time.parse("250 ns")
    assert reloaded.stages[-1].timestep == Time.parse("4 fs")


def test_criterion_9_generation_is_deterministic(tmp_path, resolver):
    protocol = validate_protocol(standard_protocol(), resolver=resolver)

    first = tmp_path / "a"
    second = tmp_path / "b"
    manifest_a = ProtocolCompiler(protocol).compile(first)
    manifest_b = ProtocolCompiler(protocol).compile(second)

    assert manifest_a.protocol_digest == manifest_b.protocol_digest
    for file_a, file_b in zip(manifest_a.files, manifest_b.files):
        assert file_a.sha256 == file_b.sha256
        assert (first / file_a.path).read_text() == (second / file_b.path).read_text()


def test_the_digest_changes_when_anything_changes(resolver):
    base = validate_protocol(standard_protocol(), resolver=resolver)
    longer = validate_protocol(
        standard_protocol(production_length="200 ns"), resolver=resolver
    )
    assert base.digest() != longer.digest()


def test_the_manifest_records_the_run_order(tmp_path, resolver):
    spec = standard_protocol(production_length="10 ns")
    spec.stages[-1].replicas = 3
    protocol = validate_protocol(spec, resolver=resolver)

    manifest = ProtocolCompiler(protocol).compile(tmp_path)
    assert len(manifest.steps) == 6  # 3 stages + 3 production replicas

    production = [s for s in manifest.steps if s["stage_id"] == "stage-production"]
    assert len(production) == 3
    assert len({s["seed"] for s in production}) == 3
    assert len({s["mdin"] for s in production}) == 3

    reloaded = json.loads((tmp_path / "run_manifest.json").read_text())
    assert reloaded["protocol_digest"] == manifest.protocol_digest
    assert reloaded["total_frames"] == protocol.total_frames


# ------------------------------------------------------------- generation


def test_dt_is_written_as_a_bare_number(resolver):
    """`dt='0.002'` is a string; MD toolkit rejects it."""
    protocol = validate_protocol(standard_protocol(), resolver=resolver)
    mdin = compile_stage(protocol.stage("stage-heat")).render()
    assert "dt=0.002," in mdin
    assert "dt='0.002'" not in mdin


def test_a_mask_is_written_quoted(resolver):
    protocol = validate_protocol(standard_protocol(), resolver=resolver)
    mdin = compile_stage(protocol.stage("stage-heat")).render()
    assert "restraintmask=':" in mdin


def test_a_temperature_ramp_emits_a_weight_block(resolver):
    protocol = validate_protocol(standard_protocol(), resolver=resolver)
    mdin = compile_stage(protocol.stage("stage-heat")).render()
    assert "&wt type='TEMP0'" in mdin
    assert "istep2=100000" in mdin
    assert "&wt type='END' /" in mdin


def test_heating_starts_fresh_even_when_it_continues(resolver):
    """It follows a minimisation, which has no velocities to restart from."""
    protocol = validate_protocol(standard_protocol(), resolver=resolver)
    mdin = compile_stage(protocol.stage("stage-heat")).render()
    assert "irest=0," in mdin
    assert "ntx=1," in mdin


def test_equilibration_continues_with_velocities(resolver):
    protocol = validate_protocol(standard_protocol(), resolver=resolver)
    mdin = compile_stage(protocol.stage("stage-equil-density")).render()
    assert "irest=1," in mdin
    assert "ntx=5," in mdin


def test_every_variable_carries_its_reason(resolver):
    protocol = validate_protocol(standard_protocol(), resolver=resolver)
    program = compile_stage(protocol.stage("stage-equil-density"))
    unexplained = [e.key for e in program.cntrl if not e.origin]
    assert not unexplained, f"variables with no stated reason: {unexplained}"


def test_minimisation_has_no_timestep(resolver):
    protocol = validate_protocol(standard_protocol(), resolver=resolver)
    mdin = compile_stage(protocol.stage("stage-min-restrained")).render()
    assert "imin=1," in mdin
    assert "dt=" not in mdin
    assert "nstlim=" not in mdin


def test_a_minimisation_stage_needs_no_duration():
    stage = StageSpec(id="stage-min", type="minimization", continues_previous=False)
    assert stage.minimization is not None
    assert stage.ensemble == "minimization"


def test_a_dynamics_stage_without_a_duration_is_refused():
    with pytest.raises(ValueError, match="needs a duration"):
        StageSpec(id="stage-x", type="production", timestep=Time.parse("2 fs"))


def test_minimisation_cycle_order_is_checked():
    with pytest.raises(ValueError, match="cannot exceed"):
        MinimizationSpec(max_cycles=100, steepest_descent_cycles=500)
