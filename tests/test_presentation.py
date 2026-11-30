"""The backend-to-interface contract.

The acceptance criterion for this layer is one sentence: **four K⁺ ions written
as `K 704` in four chains must remain four distinct entities all the way to the
viewer.** They are the residues tleap merged into one, and a viewer that keys
them the same way would reproduce a chemistry bug as a selection bug.
"""

from __future__ import annotations

import json

import pytest

from titan.presentation import (
    build_scene,
    build_structure_view,
    parse_uid_key,
    uid_key,
)
from titan.structure import (
    PreparationPlan,
    ResidueUID,
    apply_plan,
    detect_identity_hazards,
    read_snapshot,
)
from titan.structure.detectors import all_detectors


@pytest.fixture
def duplicate_ions(fixtures):
    return read_snapshot(fixtures / "duplicate_ion_numbering.pdb")


@pytest.fixture
def scene_with_prepared(duplicate_ions):
    detected = all_detectors(duplicate_ions)
    plan = PreparationPlan(source=duplicate_ions.path, operations=detected.operations)
    plan.accept_all()
    prepared = apply_plan(duplicate_ions, plan)
    return build_scene(
        duplicate_ions, detected.diagnostics, plan, prepared=prepared, detail="full"
    )


# --------------------------------------------------------------- identity


def test_uid_key_round_trips():
    for uid in (
        ResidueUID(chain="A", resseq=704),
        ResidueUID(chain="B", resseq=52, icode="A", occurrence=3),
        ResidueUID(model=2, chain="X", resseq=-3),
    ):
        assert parse_uid_key(uid_key(uid)) == uid.model_copy(update={"hetero": False})


def test_uid_key_always_writes_the_occurrence():
    """So nothing downstream treats the short form as equivalent."""
    assert uid_key(ResidueUID(chain="A", resseq=704)) == "1/A/704#1"
    assert uid_key(ResidueUID(chain="A", resseq=704, occurrence=2)) == "1/A/704#2"


def test_four_potassiums_are_four_entities(scene_with_prepared):
    """The whole point of this layer."""
    potassium = [r for r in scene_with_prepared.original.residues if r.name == "K"]

    assert len(potassium) == 4
    assert len({r.id for r in potassium}) == 4
    assert sorted(r.id for r in potassium) == [
        "1/A/704#1", "1/B/704#1", "1/C/704#1", "1/D/704#1"
    ]
    # Every one carries its full structured identity, not just a display label.
    for residue in potassium:
        assert residue.uid.resseq == 704
        assert residue.uid.occurrence == 1
        assert residue.chain in ("A", "B", "C", "D")


def test_each_potassium_gets_its_own_revision(scene_with_prepared):
    potassium = [r for r in scene_with_prepared.original.residues if r.name == "K"]
    proposals = {r.id: r.proposal_ids for r in potassium}

    assert all(ids for ids in proposals.values())
    flat = [pid for ids in proposals.values() for pid in ids]
    assert len(flat) == len(set(flat)), "a revision was shared between two ions"


def test_the_blocking_finding_reaches_all_four(scene_with_prepared):
    merge = next(
        d for d in scene_with_prepared.diagnostics
        if d.code == "INSPECT.RESIDUES_WILL_MERGE"
    )
    assert merge.blocking
    assert len(merge.residue_ids) == 4
    assert len(set(merge.residue_ids)) == 4


# ---------------------------------------------------------- referential


def test_every_atom_belongs_to_a_residue_in_the_scene(scene_with_prepared):
    ids = {r.id for r in scene_with_prepared.original.residues}
    orphans = [a for a in scene_with_prepared.original.atoms if a.residue_id not in ids]
    assert not orphans


def test_findings_and_proposals_reference_real_residues(scene_with_prepared):
    ids = {r.id for r in scene_with_prepared.original.residues}
    for diagnostic in scene_with_prepared.diagnostics:
        assert set(diagnostic.residue_ids) <= ids, diagnostic.code
    for proposal in scene_with_prepared.proposals:
        assert set(proposal.residue_ids) <= ids, proposal.op


def test_residue_ids_are_unique(scene_with_prepared):
    ids = [r.id for r in scene_with_prepared.original.residues]
    assert len(ids) == len(set(ids))


def test_mapping_links_original_identity_to_prepared(scene_with_prepared):
    potassium = {
        m.original_id: m for m in scene_with_prepared.mapping if "K " in m.original_label
    }
    assert len(potassium) == 4

    prepared_ids = {m.prepared_id for m in potassium.values()}
    assert len(prepared_ids) == 4, "renumbering must give each ion a distinct identity"

    # And the tleap unit index, which is not the PDB number.
    assert all(m.tleap_index > 0 for m in potassium.values())


# ----------------------------------------------------------- level of detail


@pytest.mark.parametrize("detail", ["full", "backbone", "trace"])
def test_heteroatoms_are_never_decimated(fixtures, detail):
    """Ligands and ions are the content the findings are about."""
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    view = build_structure_view(snapshot, detail=detail)

    for residue in view.residues:
        if not residue.is_polymer:
            assert not residue.truncated
            assert len(residue.atom_ids) == residue.atom_count


def test_polymer_detail_reduces_the_payload(fixtures):
    snapshot = read_snapshot(fixtures / "inspector" / "small_protein.pdb")
    full = build_structure_view(snapshot, detail="full")
    trace = build_structure_view(snapshot, detail="trace")

    assert len(trace.atoms) < len(full.atoms)
    assert trace.atom_count_total == full.atom_count_total
    assert len(trace.residues) == len(full.residues), "residues are never dropped"


# ------------------------------------------------------- the file's ordering


def test_a_scene_atom_carries_the_files_own_index(fixtures):
    """A drawn index is not a file index, and only one of them survives.

    A position in `view.atoms` addresses the *drawn* set, so it moves with the
    level of detail; the backend indexes the file. On the 202-atom inspector
    fixture at `backbone`, drawn atom 52 is file atom 108 — and both numbers
    are valid indices, so a consumer handed the wrong one resolves a different
    atom with no error anywhere.

    The geometry route has carried `topology_index` since that was found. This
    route drew the same molecule and carried only the drawn index, and because
    a scene *replaces* the atoms the geometry route built, opening any scene
    put the viewer back to naming the wrong atom.
    """
    snapshot = read_snapshot(fixtures / "inspector" / "small_protein.pdb")
    view = build_structure_view(snapshot, detail="backbone")
    full = build_structure_view(snapshot, detail="full")

    assert len(view.atoms) == 100 and len(full.atoms) == 202
    assert view.atoms[52].topology_index == 108
    assert full.atoms[108].id == view.atoms[52].id

    # At `full` the two orderings coincide, which is exactly why a fallback to
    # the drawn index looked correct wherever anyone checked it.
    assert [a.topology_index for a in full.atoms] == list(range(len(full.atoms)))


@pytest.mark.parametrize("detail,tier", [("full", "all"), ("backbone", "backbone")])
def test_both_routes_agree_about_the_file_index(fixtures, detail, tier):
    """The scene and the geometry payload describe one file. So must the index.

    They are built by separate traversals in separate modules, and the shell
    keys backend-bound work on whichever route drew last. Two rules that agreed
    by construction and not by test is how the drift got in.
    """
    from titan.workspace.geometry import build_geometry

    snapshot = read_snapshot(fixtures / "inspector" / "small_protein.pdb")
    view = build_structure_view(snapshot, detail=detail)
    payload = build_geometry(snapshot, tier=tier, with_bonds=False)

    assert len(view.atoms) == payload.atom_count
    assert [a.topology_index for a in view.atoms] == _u32(payload.topology_index)


def _u32(buffer) -> list[int]:
    """Read a packed u32 buffer back, the way the renderer's decoder does."""
    import array
    import base64

    values = array.array("I")
    values.frombytes(base64.b64decode(buffer.data))
    return list(values)


# ------------------------------------------------------------------ ribbon


@pytest.mark.parametrize("detail", ["full", "backbone", "trace"])
def test_a_scene_carries_the_ribbon(fixtures, detail):
    """Without this the app draws a worm, and every residue looks like the next.

    The viewer's `cartoonSegments()` keeps only residues with
    `cartoon_fragment >= 0`; a structure with none falls back to the tube. The
    geometry route assigned all 25 residues of this fixture — 13 helix, 12 loop
    — and the scene route assigned none, so opening any scene silently demoted
    the ribbon to a featureless cord. Same defect as the atom index in ADR 0024,
    one field along: two structure routes, one of them poorer.
    """
    snapshot = read_snapshot(fixtures / "inspector" / "small_protein.pdb")
    view = build_structure_view(snapshot, detail=detail)

    assigned = [r for r in view.residues if r.cartoon_fragment >= 0]
    assert len(assigned) == 25, "every polymer residue belongs to a ribbon run"
    assert {r.cartoon for r in assigned} == {"helix", "loop"}
    assert all(r.dssp for r in assigned)
    # The edges are what tell the sweep where a run starts and stops.
    assert {r.cartoon_edge for r in assigned} <= {"start", "middle", "end", "single"}


@pytest.mark.parametrize("detail,tier", [("full", "all"), ("backbone", "backbone")])
def test_both_routes_agree_about_the_ribbon(fixtures, detail, tier):
    """One molecule, one assignment — whichever route drew it.

    The level of detail must not reach the assignment: the alpha carbons that
    decide where a ribbon may be swept are a fact about the molecule, and
    dropping a side chain has not moved them.
    """
    from titan.workspace.geometry import build_geometry

    snapshot = read_snapshot(fixtures / "inspector" / "small_protein.pdb")
    view = build_structure_view(snapshot, detail=detail)
    payload = build_geometry(snapshot, tier=tier, with_bonds=False)

    def ribbon(residues):
        return [
            (r.id, r.dssp, r.cartoon, r.cartoon_segment, r.cartoon_fragment, r.cartoon_edge)
            for r in residues
        ]

    assert ribbon(view.residues) == ribbon(payload.residues)


def test_the_ribbon_is_never_swept_across_a_break(fixtures, tmp_path):
    """A fragment is an unbroken run; a gap in the molecule must end one."""
    text = (fixtures / "inspector" / "small_protein.pdb").read_text()
    kept = [
        line for line in text.splitlines()
        if not line.startswith("ATOM") or int(line[22:26]) not in (10, 11, 12)
    ]
    broken = tmp_path / "broken.pdb"
    broken.write_text("\n".join(kept) + "\nEND\n")

    view = build_structure_view(read_snapshot(broken), detail="full")
    fragments = {r.cartoon_fragment for r in view.residues if r.cartoon_fragment >= 0}
    assert len(fragments) >= 2, (
        "the ribbon runs straight through a three-residue hole; a sweep across "
        "it asserts a continuous chain the Inspector reports as broken"
    )


# ------------------------------------------------------------------ traces


def test_a_trace_is_built_per_chain(fixtures):
    snapshot = read_snapshot(fixtures / "inspector" / "small_protein.pdb")
    view = build_structure_view(snapshot, detail="trace")

    assert len(view.traces) == 1
    trace = view.traces[0]
    assert trace.chain == "A"
    assert len(trace.points) == len(trace.residue_ids)
    assert not trace.broken_after


def test_a_chain_break_is_marked_not_bridged(fixtures, tmp_path):
    """Drawing through a gap would hide the defect the Inspector reports."""
    text = (fixtures / "inspector" / "small_protein.pdb").read_text()
    kept = [
        line for line in text.splitlines()
        if not line.startswith("ATOM") or int(line[22:26]) not in (10, 11, 12)
    ]
    broken = tmp_path / "broken.pdb"
    broken.write_text("\n".join(kept) + "\nEND\n")

    view = build_structure_view(read_snapshot(broken), detail="trace")
    assert view.traces
    assert view.traces[0].broken_after, "the gap must be marked"


# ------------------------------------------------------------ serialisation


def test_scene_survives_a_json_round_trip(scene_with_prepared, tmp_path):
    path = scene_with_prepared.write(tmp_path / "scene.json")
    reloaded = json.loads(path.read_text())

    assert reloaded["schema_version"] == 1
    assert len(reloaded["original"]["residues"]) == len(
        scene_with_prepared.original.residues
    )
    potassium = [r for r in reloaded["original"]["residues"] if r["name"] == "K"]
    assert len({r["id"] for r in potassium}) == 4
    assert all("occurrence" in r["uid"] for r in potassium)


def test_prepared_state_is_present_without_a_build(scene_with_prepared):
    """Seeing the effect of preparation must not require running tleap."""
    assert scene_with_prepared.prepared is not None
    assert scene_with_prepared.prepared.label == "prepared"
    assert (
        scene_with_prepared.prepared.composition
        == scene_with_prepared.original.composition
    )


def test_prepared_state_has_no_merge_hazard(scene_with_prepared, fixtures):
    prepared_ids = {r.id for r in scene_with_prepared.prepared.residues}
    assert len(prepared_ids) == len(scene_with_prepared.prepared.residues)

    from titan.structure.snapshot import read_snapshot as _read

    del _read, fixtures
    potassium = [r for r in scene_with_prepared.prepared.residues if r.name == "K"]
    assert len({r.resseq for r in potassium}) == 4
