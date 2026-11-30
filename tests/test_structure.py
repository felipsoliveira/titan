"""Snapshot, identity and detectors — no MD toolkit required."""

from __future__ import annotations

import pytest

from titan.structure import (
    PreparationPlan,
    ResidueUID,
    apply_plan,
    detect_altlocs,
    detect_disulfides,
    detect_identity_hazards,
    detect_termini,
    read_snapshot,
    write_pdb,
)
from titan.structure.detectors import detect_incomplete_residues
from titan.structure.operations import RenumberResidue


@pytest.fixture
def inspector_fixtures(fixtures):
    return fixtures / "inspector"


def codes(diagnostics) -> set[str]:
    return {d.code for d in diagnostics}


# -------------------------------------------------------------------- identity


def test_uid_distinguishes_residues_the_pdb_cannot():
    first = ResidueUID(chain="A", resseq=704, hetero=True, occurrence=1)
    second = ResidueUID(chain="B", resseq=704, hetero=True, occurrence=1)

    assert first != second
    assert first.pdb_key != second.pdb_key  # chain differs
    # But tleap ignores the chain, and this is what it sees:
    assert first.chainless_key == second.chainless_key


def test_uid_is_hashable_and_renumbers_without_losing_occurrence():
    uid = ResidueUID(chain="A", resseq=704, occurrence=2)
    assert {uid: "value"}[uid] == "value"

    moved = uid.renumbered(1371)
    assert moved.resseq == 1371
    assert moved.occurrence == 2
    assert moved.chain == "A"


def test_uid_string_shows_disambiguation():
    assert str(ResidueUID(chain="A", resseq=704)) == "A/704"
    assert str(ResidueUID(chain="A", resseq=704, occurrence=3)) == "A/704#3"
    assert str(ResidueUID(chain="B", resseq=52, icode="A")) == "B/52A"


# -------------------------------------------------------------------- snapshot


def test_snapshot_reads_a_real_tetramer(fixtures):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    assert snapshot.composition() == {"ADP": 1, "PEP": 1, "MG": 2, "K": 4}
    assert snapshot.atom_count == 43


def test_snapshot_is_not_modified_by_detection(inspector_fixtures):
    snapshot = read_snapshot(inspector_fixtures / "small_protein.pdb")
    before = snapshot.model_dump_json()
    detect_identity_hazards(snapshot)
    detect_termini(snapshot)
    assert snapshot.model_dump_json() == before


def test_polymer_and_non_polymer_are_separated(inspector_fixtures):
    snapshot = read_snapshot(inspector_fixtures / "small_protein.pdb")
    assert snapshot.polymer_residues
    assert not snapshot.non_polymer_residues
    assert snapshot.composition() == {}


# ------------------------------------------------------------ identity hazards


def test_consecutive_duplicate_numbering_is_an_error(fixtures):
    """The real failure: four K+ as `K 704` on consecutive lines."""
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    result = detect_identity_hazards(snapshot)

    merge = [d for d in result.diagnostics if d.code == "INSPECT.RESIDUES_WILL_MERGE"]
    assert len(merge) == 1
    assert merge[0].severity == "error"
    assert "4 consecutive K" in merge[0].title


def test_polymer_residues_repeated_across_chains_are_not_reported(fixtures):
    """A homotetramer has ALA 140 in four chains by design.

    Reporting each one would produce hundreds of warnings and bury the finding
    that matters.
    """
    snapshot = read_snapshot(
        fixtures.parent.parent
        / "tests"
        / "fixtures"
        / "duplicate_ion_numbering.pdb"
    )
    result = detect_identity_hazards(snapshot)
    ambiguous = [
        d for d in result.diagnostics if d.code == "INSPECT.AMBIGUOUS_RESIDUE_IDENTITY"
    ]
    assert all("ALA" not in d.title for d in ambiguous)


def test_renumbering_gives_every_non_polymer_residue_a_unique_number(fixtures):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    result = detect_identity_hazards(snapshot)

    renumbers = [op for op in result.operations if isinstance(op, RenumberResidue)]
    assert renumbers
    assert len({op.to_resseq for op in renumbers}) == len(renumbers)


def test_applying_renumbering_removes_the_hazard(fixtures):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    result = detect_identity_hazards(snapshot)

    plan = PreparationPlan(source=snapshot.path, operations=result.operations)
    plan.accept(lambda op: isinstance(op, RenumberResidue))
    prepared = apply_plan(snapshot, plan)

    assert "PREPARE.MERGE_HAZARD_REMAINS" not in codes(prepared.diagnostics)
    assert not detect_identity_hazards(prepared.snapshot).blocking
    assert prepared.snapshot.composition()["K"] == 4


def test_preparation_preserves_every_residue(fixtures):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    result = detect_identity_hazards(snapshot)
    plan = PreparationPlan(source=snapshot.path, operations=result.operations)
    plan.accept_all()
    prepared = apply_plan(snapshot, plan)

    assert len(prepared.snapshot.residues) == len(snapshot.residues)
    assert prepared.snapshot.atom_count == snapshot.atom_count


# --------------------------------------------------------------------- altloc


def test_alternate_conformations_are_proposed_by_occupancy(inspector_fixtures):
    snapshot = read_snapshot(inspector_fixtures / "altloc.pdb")
    result = detect_altlocs(snapshot)

    chosen = {str(op.target): op.keep for op in result.operations}
    assert chosen.get("A/5") == "A"  # 0.70 against 0.30


def test_tied_occupancy_blocks_rather_than_guesses(inspector_fixtures):
    snapshot = read_snapshot(inspector_fixtures / "altloc.pdb")
    result = detect_altlocs(snapshot)

    ties = [d for d in result.diagnostics if d.code == "INSPECT.ALTLOC_TIE"]
    assert len(ties) == 1
    assert ties[0].severity == "error"
    assert "A/12" in ties[0].title
    assert not [op for op in result.operations if str(op.target) == "A/12"]


def test_altloc_selection_takes_the_whole_residue(inspector_fixtures):
    """Never mix conformations: the result would exist in no observation."""
    snapshot = read_snapshot(inspector_fixtures / "altloc.pdb")
    result = detect_altlocs(snapshot)
    plan = PreparationPlan(source=snapshot.path, operations=result.operations)
    plan.accept_all()
    prepared = apply_plan(snapshot, plan)

    residue = next(r for r in prepared.snapshot.residues if r.uid.resseq == 5)
    assert not residue.altlocs
    assert prepared.mapping.discarded_atoms > 0


def test_unresolved_altloc_is_reported_at_apply_time(inspector_fixtures):
    snapshot = read_snapshot(inspector_fixtures / "altloc.pdb")
    empty = PreparationPlan(source=snapshot.path, operations=[])
    prepared = apply_plan(snapshot, empty)
    assert "PREPARE.ALTLOC_UNRESOLVED" in codes(prepared.diagnostics)


# ----------------------------------------------------------------- disulfides


def test_disulfide_is_proposed_at_bonding_distance(inspector_fixtures):
    snapshot = read_snapshot(inspector_fixtures / "disulfide.pdb")
    result = detect_disulfides(snapshot)

    bridges = [op for op in result.operations]
    assert len(bridges) == 1
    assert bridges[0].distance_angstrom == pytest.approx(2.05, abs=0.02)
    assert bridges[0].confidence == "high"


def test_cysteines_merely_nearby_are_not_bridged(fixtures, inspector_fixtures):
    """PfPK2 has CYS 627/660 at 3.41 A in every chain. That is not a disulfide."""
    snapshot = read_snapshot(inspector_fixtures / "small_protein.pdb")
    result = detect_disulfides(snapshot)
    assert not [op for op in result.operations]


def test_disulfide_renames_both_and_drops_the_thiol_hydrogen(inspector_fixtures):
    snapshot = read_snapshot(inspector_fixtures / "disulfide.pdb")
    result = detect_disulfides(snapshot)
    plan = PreparationPlan(source=snapshot.path, operations=result.operations)
    plan.accept_all()
    prepared = apply_plan(snapshot, plan)

    names = {r.name for r in prepared.snapshot.residues}
    assert names == {"CYX"}
    assert len(prepared.disulfides) == 1


def test_disulfide_masks_use_the_unit_index_not_pdb_numbering(inspector_fixtures):
    """`bond mol.N.SG` addresses the Nth residue of the unit, not residue N."""
    snapshot = read_snapshot(inspector_fixtures / "disulfide.pdb")
    result = detect_disulfides(snapshot)
    plan = PreparationPlan(source=snapshot.path, operations=result.operations)
    plan.accept_all()
    prepared = apply_plan(snapshot, plan)

    masks = prepared.disulfide_masks()
    assert masks == [("mol.1.SG", "mol.2.SG")]
    # The PDB numbers are 627 and 660 — using those would bond the wrong atoms.
    assert "627" not in masks[0][0]


# -------------------------------------------------------------------- termini


def test_chain_start_and_end_are_marked(inspector_fixtures):
    snapshot = read_snapshot(inspector_fixtures / "small_protein.pdb")
    result = detect_termini(snapshot)

    kinds = {op.terminus for op in result.operations}
    assert kinds == {"n_terminus", "c_terminus"}
    assert all(op.confidence == "high" for op in result.operations)


def test_a_numbering_gap_is_reported_as_a_break(inspector_fixtures, tmp_path):
    text = (inspector_fixtures / "small_protein.pdb").read_text()
    kept = [
        line
        for line in text.splitlines()
        if not line.startswith("ATOM") or int(line[22:26]) not in (10, 11, 12)
    ]
    broken = tmp_path / "broken.pdb"
    broken.write_text("\n".join(kept) + "\nEND\n")

    result = detect_termini(read_snapshot(broken))
    breaks = [d for d in result.diagnostics if d.code == "INSPECT.CHAIN_BREAK"]
    assert breaks
    assert breaks[0].severity == "warning"

    # Both sides of a break are termini, but low confidence — they are not real ends.
    low = [op for op in result.operations if op.justification == "chain_break"]
    assert low and all(op.confidence == "low" for op in low)


# --------------------------------------------------------------- completeness


def test_missing_backbone_atoms_are_an_error(inspector_fixtures, tmp_path):
    text = (inspector_fixtures / "small_protein.pdb").read_text()
    kept = [
        line
        for line in text.splitlines()
        if not (line.startswith("ATOM") and int(line[22:26]) == 7 and line[12:16].strip() == "CA")
    ]
    damaged = tmp_path / "damaged.pdb"
    damaged.write_text("\n".join(kept) + "\nEND\n")

    result = detect_incomplete_residues(read_snapshot(damaged))
    assert "INSPECT.INCOMPLETE_BACKBONE" in codes(result.diagnostics)


# ------------------------------------------------------------------- mapping


def test_mapping_records_the_original_identity(fixtures):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    result = detect_identity_hazards(snapshot)
    plan = PreparationPlan(source=snapshot.path, operations=result.operations)
    plan.accept_all()
    prepared = apply_plan(snapshot, plan)

    potassium = [e for e in prepared.mapping.entries if e.original_resname == "K"]
    assert len(potassium) == 4
    assert {e.original_resseq for e in potassium} == {704}
    assert len({e.prepared_resseq for e in potassium}) == 4
    assert {e.original_chain for e in potassium} == {"A", "B", "C", "D"}


def test_mapping_round_trips_through_json(fixtures, tmp_path):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    result = detect_identity_hazards(snapshot)
    plan = PreparationPlan(source=snapshot.path, operations=result.operations)
    plan.accept_all()
    prepared = apply_plan(snapshot, plan)

    path = prepared.mapping.write(tmp_path / "mapping.json")
    from titan.structure.plan import PreparationMapping

    reloaded = PreparationMapping.model_validate_json(path.read_text())
    assert len(reloaded.entries) == len(prepared.mapping.entries)


# --------------------------------------------------------------- plan review


def test_suggestions_do_nothing_until_accepted(fixtures):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    result = detect_identity_hazards(snapshot)
    plan = PreparationPlan(source=snapshot.path, operations=result.operations)

    assert plan.pending and not plan.accepted
    prepared = apply_plan(snapshot, plan)
    assert "PREPARE.MERGE_HAZARD_REMAINS" in codes(prepared.diagnostics)


def test_plan_round_trips_through_json(fixtures, tmp_path):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    result = detect_identity_hazards(snapshot)
    plan = PreparationPlan(source=snapshot.path, operations=result.operations)
    plan.accept_all()

    path = plan.save(tmp_path / "plan.json")
    reloaded = PreparationPlan.load(path)
    assert len(reloaded.accepted) == len(plan.accepted)
    assert reloaded.describe() == plan.describe()


def test_plan_summary_counts_by_operation_type(fixtures):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    plan = PreparationPlan(
        source=snapshot.path, operations=detect_identity_hazards(snapshot).operations
    )
    assert plan.summary()["renumber_residue"] == 8


# ------------------------------------------------------------------- writing


def test_written_pdb_can_be_read_back_identically(fixtures, tmp_path):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    result = detect_identity_hazards(snapshot)
    plan = PreparationPlan(source=snapshot.path, operations=result.operations)
    plan.accept_all()
    prepared = apply_plan(snapshot, plan)

    out = write_pdb(prepared, tmp_path / "prepared.pdb")
    reread = read_snapshot(out)

    assert reread.composition() == prepared.snapshot.composition()
    assert reread.atom_count == prepared.snapshot.atom_count
    assert not detect_identity_hazards(reread).blocking


def test_written_pdb_preserves_elements(fixtures, tmp_path):
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    plan = PreparationPlan(
        source=snapshot.path, operations=detect_identity_hazards(snapshot).operations
    )
    plan.accept_all()
    prepared = apply_plan(snapshot, plan)
    reread = read_snapshot(write_pdb(prepared, tmp_path / "prepared.pdb"))

    magnesium = [r for r in reread.residues if r.name == "MG"]
    assert magnesium
    assert all(r.atoms[0].element.upper() == "MG" for r in magnesium)
