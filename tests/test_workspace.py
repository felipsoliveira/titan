"""The Inspect workspace: geometry, bonding, selection, analysis, panels.

Two things every test here is written to hold onto.

**No test may depend on a fixture's names.** The fixtures are named `LIG`, `SUG`
and `NUC` and every assertion is about a *property* — a role, a formula, a
connectivity — never about a string. A test that asserts `name == "LIG"` passes
on this repository and tells you nothing about the next structure.

**Every check the code makes has a test for the case it does not catch.** The
bonding module refuses to bond metals; there is a test that the refusal happens
*and* a test that the coordination analysis is what fills the gap. The hydrogen
bond analysis cannot see donors without hydrogens; there is a test that says so.
A limitation with no test is a limitation somebody will delete.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from titan.structure.snapshot import read_snapshot
from titan.workspace import analysis as A
from titan.workspace import selection as S
from titan.workspace.bonding import (
    BOND_TOLERANCE,
    NON_BONDING_ELEMENTS,
    SpatialGrid,
    covalent_radius,
    infer_bonds,
)
from titan.workspace.commands import (
    BY_ID,
    CATALOGUE,
    CommandContext,
    availability,
    menu_for,
)
from titan.workspace.geometry import (
    FLAG_HYDROGEN,
    FLAG_METAL,
    build_geometry,
    choose_tier,
    pack,
)
from titan.workspace.measure import (
    Measurement,
    angle,
    dihedral,
    distance,
    evaluate,
)
from titan.workspace.service import WorkspaceService

FIXTURES = Path(__file__).parent / "fixtures"
COMPONENTS = FIXTURES / "components"


def geometry_of(name: str, **kwargs):
    return build_geometry(read_snapshot(COMPONENTS / name), **kwargs)


def service_of(name: str, **kwargs) -> WorkspaceService:
    return WorkspaceService(geometry_of(name, **kwargs))


# ------------------------------------------------------------------ buffers


def test_a_buffer_round_trips_through_base64():
    values = [1.5, -2.25, 0.0, 1e6]
    buffer = pack(values, "f32")
    assert buffer.length == 4
    assert buffer.byte_length == 16
    decoded = S._view(buffer, None, "f32")
    assert decoded == pytest.approx(values)


def test_an_empty_buffer_is_empty_not_an_error():
    buffer = pack([], "u32")
    assert buffer.length == 0
    assert S._view(buffer, None, "u32") == []


def test_a_buffer_is_decoded_from_its_own_length_not_a_caller_hint():
    """The regression: `_view` returned nothing when told `count=0`.

    A caller that did not know how many elements a buffer held passed zero, and
    a guard reading `count == 0` handed back an empty list for a buffer holding
    seventeen bonds. Every depiction then showed "0 bonds" for a molecule that
    plainly had them.
    """
    buffer = pack([7, 8, 9], "u32")
    assert S._view(buffer, 0, "u32") == [7, 8, 9]
    assert S._view(buffer, None, "u32") == [7, 8, 9]


# ------------------------------------------------------------------ bonding


def test_bonding_is_linear_in_the_atom_count():
    """The constraint that froze the application at 17,000 atoms.

    Measured as a ratio rather than an absolute time, so this holds on a slower
    machine. A quadratic implementation given eight times the atoms takes
    sixty-four times as long; this asserts well inside that, with enough slack
    that ordinary timing noise cannot fail it.
    """
    import time

    def timed(n: int) -> float:
        # A cubic lattice at 1.5 Å spacing: every atom has neighbours, so this
        # exercises the populated-cell path rather than an empty grid.
        side = round(n ** (1 / 3))
        xs, ys, zs = [], [], []
        for i in range(side):
            for j in range(side):
                for k in range(side):
                    xs.append(i * 1.5)
                    ys.append(j * 1.5)
                    zs.append(k * 1.5)
        elements = ["C"] * len(xs)
        start = time.perf_counter()
        infer_bonds(xs, ys, zs, elements)
        return time.perf_counter() - start, len(xs)

    small_time, small_count = timed(8000)
    large_time, large_count = timed(64000)

    ratio = large_time / max(small_time, 1e-6)
    scale = large_count / small_count
    assert ratio < scale * 3, (
        f"bonding {large_count} atoms took {ratio:.1f}x as long as {small_count}, "
        f"against a {scale:.1f}x increase in atoms. Anything approaching "
        f"{scale ** 2:.0f}x is a pairwise sweep, which is what this forbids."
    )


def test_a_metal_gets_no_covalent_bonds_and_the_refusal_is_reported():
    payload = geometry_of("coordinated_metal.pdb")
    metals = [
        index for index, entry in enumerate(payload.residues) if entry.role == "ion"
    ]
    assert metals, "the fixture must contain a metal for this test to mean anything"

    index = S.PayloadIndex(payload)
    partners = index.partners()
    for position in metals:
        entry = payload.residues[position]
        for atom in range(entry.atom_start, entry.atom_end):
            assert not partners.get(atom), (
                "a metal must not acquire covalent bonds from distance geometry"
            )

    assert payload.non_bonding_atom_count > 0, (
        "the count of atoms held out of bonding must be reported, not silent"
    )


def test_what_bonding_refuses_the_coordination_analysis_supplies():
    """The blind spot, and the thing that covers it.

    Bonding will not draw a metal–ligand bond. That is deliberate and it would
    be a defect on its own, so the coordination analysis must find the same
    contacts and report them as coordination with their distances.
    """
    service = service_of("coordinated_metal.pdb")
    result = service.analyse("metal_coordination")
    assert result.count >= 1
    hit = result.hits[0]
    assert hit.value and hit.value >= 1, "the metal must have donors"
    assert "Å" in hit.detail, "the distances must be stated, not just a count"
    assert result.limitations, "the analysis must state what it does not decide"


def test_alternate_locations_are_not_bonded_to_one_another():
    """The measured defect: a residue in two conformations had a six-bond CA.

    Each copy of every atom bonded to both copies of its neighbours, which then
    produced a valence finding, clash findings, and a depiction with impossible
    connectivity — none of them about the structure.
    """
    xs = [0.0, 1.5, 1.5, 3.0]
    ys = [0.0, 0.0, 0.3, 0.0]
    zs = [0.0, 0.0, 0.0, 0.0]
    elements = ["C", "C", "C", "C"]
    altlocs = [0, 1, 2, 0]  # atom 0 and 3 unlabelled; 1 is altloc A, 2 is altloc B

    bonds = infer_bonds(xs, ys, zs, elements, altlocs=altlocs)
    pairs = {(bond.i, bond.j) for bond in bonds.bonds}
    assert (1, 2) not in pairs, "two alternate locations must not be bonded"
    assert (0, 1) in pairs and (0, 2) in pairs, (
        "an unlabelled atom bonds to every alternate location — that is what a "
        "shared backbone is"
    )


def test_two_records_at_the_same_position_are_counted_not_bonded():
    bonds = infer_bonds([0.0, 0.05], [0.0, 0.0], [0.0, 0.0], ["C", "C"])
    assert not bonds.bonds
    assert bonds.coincident_pairs == 1


def test_bond_orders_are_never_claimed_from_geometry():
    payload = geometry_of("carbohydrate.pdb")
    assert payload.bond_count > 0
    assert payload.bond_orders_known is False
    orders = S._view(payload.bond_order, None, "u8")
    assert set(orders) <= {0}, "geometry must report order 0, meaning unknown"


def test_an_unknown_element_still_bonds():
    """A radius table miss must not silently disconnect an atom."""
    assert covalent_radius("Xx") == covalent_radius("C")
    bonds = infer_bonds([0.0, 1.4], [0.0, 0.0], [0.0, 0.0], ["Xx", "C"])
    assert len(bonds.bonds) == 1


def test_the_grid_finds_every_neighbour_a_brute_force_scan_would():
    import random

    random.seed(11)
    count = 400
    xs = [random.uniform(0, 25) for _ in range(count)]
    ys = [random.uniform(0, 25) for _ in range(count)]
    zs = [random.uniform(0, 25) for _ in range(count)]
    grid = SpatialGrid(xs, ys, zs, cell=5.0)

    radius = 4.0
    for probe in range(0, count, 37):
        expected = {
            other for other in range(count)
            if math.dist((xs[probe], ys[probe], zs[probe]), (xs[other], ys[other], zs[other]))
            <= radius
        }
        found = set(grid.within(xs[probe], ys[probe], zs[probe], radius))
        assert found == expected


# ------------------------------------------------------------------ geometry


def test_level_of_detail_declares_what_it_omitted():
    payload = build_geometry(
        read_snapshot(FIXTURES / "inspector" / "small_protein.pdb"), tier="trace"
    )
    assert payload.detail.tier == "trace"
    assert not payload.detail.complete
    summary = payload.detail.summary()
    assert "of" in summary and "atoms" in summary


def test_the_automatic_tier_never_drops_a_non_polymer_component():
    """Bulk solvent may go. A ligand, a metal or a cofactor may not."""
    for tier in ("polymer_plus_hetero", "backbone", "trace"):
        payload = geometry_of("protein_charged_ligand.pdb", tier=tier)
        roles = {entry.role for entry in payload.residues}
        assert "amino_acid" in roles
        non_polymer = [entry for entry in payload.residues if not entry.is_polymer]
        assert non_polymer, f"tier {tier} dropped every non-polymer component"
        for entry in non_polymer:
            assert entry.atom_end > entry.atom_start, (
                f"tier {tier} drew a non-polymer component with no atoms"
            )
            assert not entry.truncated, (
                f"tier {tier} decimated a non-polymer component"
            )


def test_the_tier_chosen_for_a_large_system_states_its_reason():
    tier, reason = choose_tier(275_126, 230_802)
    assert tier != "all"
    assert "230,802" in reason and "solvent" in reason
    assert "solute" in reason


def test_a_small_system_is_drawn_in_full():
    tier, reason = choose_tier(16_095, 950)
    assert tier == "all"
    assert reason == ""


def test_flags_describe_atoms_without_naming_residues():
    payload = geometry_of("coordinated_metal.pdb")
    flags = S._view(payload.flags, None, "u8")
    metal_atoms = [
        atom for atom, value in enumerate(flags) if value & FLAG_METAL
    ]
    assert metal_atoms, "the metal must carry the metal flag"
    index = S.PayloadIndex(payload)
    for atom in metal_atoms:
        entry = payload.residues[index.residue_index_of_atom[atom]]
        assert entry.role == "ion"


def test_the_payload_is_much_smaller_than_the_object_scene():
    """The measurement that motivated the whole format.

    Asserted as a ratio against the same content rendered as JSON objects, so
    it holds for any structure rather than encoding one file's numbers.
    """
    payload = build_geometry(read_snapshot(FIXTURES / "inspector" / "small_protein.pdb"))
    from titan.presentation.scene import build_structure_view

    view = build_structure_view(read_snapshot(FIXTURES / "inspector" / "small_protein.pdb"))
    object_bytes = len(view.model_dump_json())
    buffer_bytes = payload.byte_size()
    assert buffer_bytes * 3 < object_bytes, (
        f"buffers are {buffer_bytes} bytes against {object_bytes} as objects; "
        "the format exists to be several times smaller"
    )


# ----------------------------------------------------------------- selection


def test_selection_levels_nest():
    service = service_of("protein_charged_ligand.pdb")
    atom = service.select("atom", atom_index=1)
    residue = service.select("residue", atom_index=1)
    chain = service.select("chain", atom_index=1)

    assert set(atom.atom_indices) <= set(residue.atom_indices)
    assert set(residue.atom_indices) <= set(chain.atom_indices)
    assert atom.level == "atom" and residue.level == "residue"


def test_a_component_selection_takes_every_occurrence():
    payload = geometry_of("three_equivalent_ligands.pdb")
    index = S.PayloadIndex(payload)
    non_polymer = [
        position for position, entry in enumerate(payload.residues)
        if not entry.is_polymer
    ]
    assert len(non_polymer) >= 2, "the fixture must repeat a component"

    first = payload.residues[non_polymer[0]]
    chosen = S.select_component(index, first.atom_start)
    assert len(chosen.residue_ids) == len(non_polymer), (
        "selecting a component must select every occurrence of it"
    )


def test_a_selection_survives_a_change_of_level_of_detail():
    """The claim: identity is the anchor, not the buffer index."""
    full = build_geometry(read_snapshot(FIXTURES / "inspector" / "small_protein.pdb"))
    reduced = build_geometry(
        read_snapshot(FIXTURES / "inspector" / "small_protein.pdb"), tier="backbone"
    )

    full_index = S.PayloadIndex(full)
    chosen = S.select_residue(full_index, 4)
    assert chosen.anchors

    reduced_index = S.PayloadIndex(reduced)
    carried = S.resolve(reduced_index, chosen)
    assert carried.residue_ids == chosen.residue_ids, (
        "the residue must still be identified after the tier changed"
    )
    assert carried.unresolved, (
        "atoms the reduced tier does not draw must be reported as unresolved, "
        "not silently dropped"
    )


def test_an_unresolvable_anchor_is_reported_rather_than_dropped():
    payload = geometry_of("protein_only.pdb")
    index = S.PayloadIndex(payload)
    invented = S.Selection(
        level="atom",
        anchors=[S.AtomAnchor(residue_id="9/Z/999#1", atom_name="QQ")],
    )
    resolved = S.resolve(index, invented)
    assert resolved.atom_indices == []
    assert len(resolved.unresolved) == 1


def test_toggle_adds_the_rest_of_a_partly_selected_set_before_removing():
    """Ctrl-click twice must not undo itself.

    With "remove if any atom is present", clicking an atom then ctrl-clicking
    its residue removed the atom instead of completing the residue.
    """
    service = service_of("protein_only.pdb")
    index = service.index
    atom = S.select_atom(index, 1)
    residue = S.select_residue(index, 1)

    grown = S.toggle(index, atom, residue)
    assert set(grown.atom_indices) == set(residue.atom_indices)

    shrunk = S.toggle(index, grown, residue)
    assert shrunk.atom_indices == []


def test_expand_refuses_where_there_is_no_enclosing_level():
    service = service_of("protein_only.pdb")
    service.select("atom", atom_index=0)
    service.selection.level = "set"
    _, why = service.expand_selection()
    assert "no enclosing level" in why


def test_a_named_selection_stores_anchors_not_indices():
    service = service_of("protein_only.pdb")
    service.select("residue", atom_index=2)
    entry = service.name_selection("site")
    assert entry.selection.anchors
    assert service.named.get("site") is not None
    assert "site" in service.named.names()


def test_naming_the_same_selection_twice_is_refused_by_add():
    store = S.SelectionStore()
    entry = S.NamedSelection(name="a", selection=S.Selection())
    store.add(entry)
    with pytest.raises(ValueError, match="already exists"):
        store.add(entry)
    store.replace(entry)  # explicit replacement is allowed


# ------------------------------------------------------------------ analysis


def test_every_analysis_declares_its_method_and_parameters():
    service = service_of("protein_charged_ligand.pdb")
    for kind in A.WHOLE_STRUCTURE_ANALYSES:
        result = service.analyse(kind)
        assert result.method.strip(), f"{kind} reported no method"
        assert isinstance(result.parameters, dict)
        assert result.summary.strip(), f"{kind} reported no summary"


def test_no_analysis_changes_the_structure():
    """The Inspect contract, asserted rather than assumed."""
    service = service_of("coordinated_metal.pdb")
    before = (
        list(service.workspace.positions),
        S._view(service.payload.bond_index, None, "u32"),
        [entry.model_dump() for entry in service.payload.residues],
    )
    for kind in A.WHOLE_STRUCTURE_ANALYSES:
        service.analyse(kind)
    after = (
        list(service.workspace.positions),
        S._view(service.payload.bond_index, None, "u32"),
        [entry.model_dump() for entry in service.payload.residues],
    )
    assert before == after


def test_a_hydrogen_bond_is_not_reported_between_atoms_three_bonds_apart():
    """The measured false positive: a residue's own N and carbonyl O.

    They are 1-4 through N–CA–C=O, sit about 2.8 Å apart, and satisfied a
    distance-only criterion — one per residue, so 2,000 of them on a 16,000-atom
    protein, none real.
    """
    service = service_of("protein_only.pdb")
    result = service.analyse("hydrogen_bonds")
    index = service.index
    for hit in result.hits:
        donor, acceptor = hit.atom_indices[0], hit.atom_indices[1]
        reachable = A._within_three_bonds(index.partners(), donor)
        assert acceptor not in reachable, (
            f"{hit.label} is within three bonds and is geometry, not an interaction"
        )


def test_hydrogen_bonds_state_the_criterion_they_could_actually_apply():
    """Without hydrogens the angular criterion cannot be applied, and it says so."""
    service = service_of("protein_only.pdb")
    result = service.analyse("hydrogen_bonds")
    has_hydrogens = any(
        service.workspace.is_hydrogen(atom)
        for atom in range(service.payload.atom_count)
    )
    if has_hydrogens:
        assert "angle" in result.method or "D–H···A" in result.method
    else:
        assert "no hydrogens" in result.method
        assert any("donor and acceptor" in note for note in result.limitations)


def test_a_coordinated_metal_is_not_reported_as_a_clash():
    """The measured false positive: every ion–carboxylate contact.

    A potassium sits 2.7 Å from a carboxylate oxygen against a 4.27 Å van der
    Waals sum. That is coordination. Judging it by radii reported all 68
    "clashes" of one structure as ion contacts and buried anything real.
    """
    service = service_of("coordinated_metal.pdb")
    result = service.analyse("clashes")
    for hit in result.hits:
        for atom in hit.atom_indices:
            assert service.workspace.elements[atom] not in NON_BONDING_ELEMENTS, (
                f"{hit.label} is a metal contact and belongs to the coordination "
                "analysis, not the clash analysis"
            )
    assert any("coordination" in note for note in result.limitations)


def test_salt_bridges_are_found_by_connectivity_not_by_residue_name():
    """The criterion must not be "any N near any O".

    That is satisfied by every backbone amide and its neighbour's carbonyl, and
    reported 7,671 hits on a 16,000-atom protein — the whole secondary
    structure, presented as ion pairs.
    """
    service = service_of("protein_only.pdb")
    result = service.analyse("salt_bridges")
    anionic, cationic = A._ionisable_groups(service.workspace)

    for hit in result.hits:
        a, b = hit.atom_indices[0], hit.atom_indices[1]
        assert a in cationic and b in anionic

    residues = len(service.payload.residues)
    assert result.count <= residues, (
        f"{result.count} salt bridges among {residues} residues is the "
        "any-N-near-any-O criterion, not a charge criterion"
    )


def test_a_monatomic_residue_is_not_a_valence_defect():
    """A water oxygen in a hydrogen-free structure has no bonds. That is correct."""
    service = service_of("protein_with_ion.pdb")
    result = service.analyse("unusual_valence")
    for hit in result.hits:
        entry = service.workspace.residue_entry(hit.atom_indices[0])
        assert entry.atom_end - entry.atom_start > 1, (
            f"{hit.label} is a monatomic residue and having no bonds is what it is"
        )


def test_an_analysis_over_a_selection_needs_a_selection():
    service = service_of("protein_only.pdb")
    with pytest.raises(ValueError, match="needs a selection"):
        service.analyse("local_environment")


def test_the_local_environment_reports_by_role_not_by_count_alone():
    service = service_of("coordinated_metal.pdb")
    metal = next(
        entry for entry in service.payload.residues if entry.role == "ion"
    )
    service.select("atom", atom_index=metal.atom_start)
    result = service.analyse("local_environment", radius=4.0)
    assert result.summary
    assert result.count >= 1


# --------------------------------------------------------------- measurement


def test_distance_angle_and_dihedral_against_known_geometry():
    assert distance((0, 0, 0), (3, 4, 0)) == pytest.approx(5.0)
    assert angle((1, 0, 0), (0, 0, 0), (0, 1, 0)) == pytest.approx(90.0)
    assert angle((1, 0, 0), (0, 0, 0), (-1, 0, 0)) == pytest.approx(180.0)
    # A perfectly eclipsed torsion is 0; anti is 180.
    assert dihedral((1, 1, 0), (0, 1, 0), (0, 0, 0), (1, 0, 0)) == pytest.approx(0.0, abs=1e-6)
    assert abs(dihedral((1, 1, 0), (0, 1, 0), (0, 0, 0), (-1, 0, 0))) == pytest.approx(180.0)


def test_a_straight_angle_does_not_raise_from_floating_point():
    """`acos(1.0000000002)` is a domain error, not 180 degrees."""
    assert angle((1e6, 0, 0), (0, 0, 0), (-1e6, 0, 0)) == pytest.approx(180.0)


def test_a_measurement_stores_atoms_and_is_recomputed_not_cached():
    service = service_of("protein_only.pdb")
    service.select("atom", atom_index=0)
    measurement = service.start_measurement("distance")
    service.extend_measurement(measurement.id, 1)

    first = service.read_measurement(measurement.id)
    assert first.ok and first.unit == "Å"

    # Move an atom and read again. A cached number would not change.
    service.workspace.positions[3] += 10.0
    service.workspace.xs = service.workspace.positions[0::3]
    second = service.read_measurement(measurement.id)
    assert second.value != pytest.approx(first.value)


def test_the_minimum_image_convention_is_refused_without_a_box():
    measurement = Measurement(
        id="m", kind="distance", periodic=True,
        atoms=[
            S.AtomAnchor(residue_id="1/A/1#1", atom_name="N"),
            S.AtomAnchor(residue_id="1/A/1#1", atom_name="CA"),
        ],
    )
    positions = [0.0, 0.0, 0.0, 3.0, 0.0, 0.0]
    lookup = {("1/A/1#1", "N", ""): 0, ("1/A/1#1", "CA", ""): 1}
    value = evaluate(measurement, positions, lambda anchor: lookup.get(anchor.key))
    assert value.periodic_applied is False
    assert "no periodic box" in value.unavailable


def test_a_measurement_with_the_wrong_number_of_atoms_says_so():
    measurement = Measurement(
        id="m", kind="angle",
        atoms=[S.AtomAnchor(residue_id="1/A/1#1", atom_name="N")],
    )
    value = evaluate(measurement, [0.0, 0.0, 0.0], lambda anchor: 0)
    assert value.value is None
    assert "needs 3 atoms" in value.unavailable


# ----------------------------------------------------------------- commands


def test_every_command_has_an_executor_matching_its_mutability():
    for command in CATALOGUE:
        expected = "viewport" if command.mutability == "renderer_only" else "backend"
        assert command.executor == expected, (
            f"{command.command_id} is {command.mutability} but executes on "
            f"{command.executor}"
        )


def test_no_command_can_change_the_structure():
    """There is no fourth mutability, and that is the read-only guarantee."""
    allowed = {"renderer_only", "backend_analysis", "workflow_proposal"}
    for command in CATALOGUE:
        assert command.mutability in allowed


def test_command_ids_are_unique():
    ids = [command.command_id for command in CATALOGUE]
    assert len(ids) == len(set(ids))


def test_an_unavailable_command_always_gives_a_reason():
    context = CommandContext()  # nothing selected, nothing known
    for command in menu_for(context):
        if not command.availability.available:
            assert command.availability.reason.strip(), (
                f"{command.command_id} is disabled with no reason given"
            )


def test_charge_colouring_is_refused_until_charges_exist():
    context = CommandContext(selection_level="atom", atom_count=1)
    result = availability(BY_ID["color.charge"], context)
    assert not result.available
    assert "Parameterize" in result.reason


def test_coordination_is_offered_only_for_a_metal():
    metal = CommandContext(selection_level="residue", atom_count=1, is_metal=True)
    other = CommandContext(selection_level="residue", atom_count=8, is_metal=False)
    assert availability(BY_ID["analysis.coordination"], metal).available
    assert not availability(BY_ID["analysis.coordination"], other).available


def test_cartoon_is_refused_for_something_that_is_not_a_polymer():
    ligand = CommandContext(selection_level="chain", atom_count=20, is_polymer=False)
    result = availability(BY_ID["representation.cartoon"], ligand)
    assert not result.available
    assert "polymer" in result.reason


def test_a_cartoon_needs_two_residues_to_have_a_direction():
    """The limit that replaced the chain-or-larger scope.

    Cartoon and Backbone used to be refused below a chain, which is what made
    "Cartoon" look broken on a selection — the ribbon was all-or-nothing, so a
    selection could not have one. It can now, and the real constraint is the
    sweep's: a ribbon has a tangent and one alpha carbon does not. Refusing a
    twenty-residue segment was wrong; refusing one residue is the truth, and it
    has to say so rather than run and draw nothing.
    """
    one = CommandContext(
        selection_level="residue", atom_count=7, residue_count=1, is_polymer=True,
    )
    stretch = CommandContext(
        selection_level="residue", atom_count=48, residue_count=6, is_polymer=True,
    )
    refused = availability(BY_ID["representation.cartoon"], one)
    assert not refused.available
    assert "two residues" in refused.reason
    assert availability(BY_ID["representation.cartoon"], stretch).available

    # And the scope is gone from both, so a segment is no longer refused for
    # being smaller than a chain.
    for command_id in ("representation.cartoon", "representation.backbone"):
        assert not BY_ID[command_id].scope, (
            f"{command_id} refuses a selection by level again; the level was "
            "never the constraint, the sweep's length is"
        )


def test_only_the_commands_that_act_on_the_scene_are_marked_scene():
    """The flag that decides where a command is offered, not what it does.

    The context menu is a menu about a selection and every other entry takes
    one. "Reset view" returns the camera and the visibility of the whole
    structure; "Clear representation override" with nothing selected returns
    every atom to the scene's representation. Offered beside Focus and Isolate
    they read as acting on what was clicked — the same confusion the
    representation commands used to cause by actually doing it.

    Asserted as an exact set, because the failure mode is a command drifting
    into the scene panel where the user cannot aim it at anything.
    """
    marked = {command.command_id for command in CATALOGUE if command.scene}
    # view.slab / view.fog / view.undo are scene commands by nature: a section plane, depth fog and "take back my last
    # appearance change" have no target. slab and fog need a value, so the scene panel leaves them to the command line.
    assert marked == {"view.reset", "representation.clear", "view.slab", "view.fog", "view.undo"}, (
        f"the set of scene commands changed: {sorted(marked)}"
    )
    # They stay in the catalogue and stay runnable. This is about placement,
    # and a command the shell hides is still a command the shell can send.
    for command_id in marked:
        assert BY_ID[command_id].mutability == "renderer_only"


def test_the_shell_puts_the_scene_commands_where_the_flag_says():
    """The two halves of the move, read from the shell's own source.

    A flag in the catalogue is a statement about placement, and a statement
    about placement that nothing reads is a comment. Both sides are checked:
    the context menu filters them out, and the scene panel renders exactly what
    carries the flag — from the flag, not from a second list of ids that would
    drift the first time one was added.
    """
    root = Path(__file__).resolve().parents[1] / "desktop" / "src"
    menu = (root / "components" / "ContextMenu.tsx").read_text()
    panel = (root / "components" / "ScenePanel.tsx").read_text()
    app = (root / "App.tsx").read_text()
    workspace = (root / "lib" / "useWorkspace.ts").read_text()

    assert "menu.commands.filter((command) => !command.scene)" in menu, (
        "the context menu offers the scene commands again, where a user reads "
        "them as acting on what they right-clicked"
    )
    assert "sceneCommands.map(" in panel, (
        "the scene panel does not render the scene commands, so the move "
        "removed them from the interface rather than relocating them"
    )
    assert "c.scene && Object.keys(c.parameters).length === 0" in app, (
        "the panel is handed a hand-written list of commands instead of the "
        "ones the catalogue marks"
    )
    # And they are sent with no atoms, or "return every atom to the scene's
    # representation" quietly becomes "return this residue".
    assert "atoms: command.scene ? [] : (ui.selection?.atom_indices ?? [])" in workspace, (
        "a scene command carries the current selection, so it acts on the "
        "selection from a panel that cannot show one"
    )


def test_the_menu_offers_the_unavailable_items_too():
    """Hiding an action teaches the user it does not exist."""
    service = service_of("protein_only.pdb")
    service.select("atom", atom_index=0)
    menu = service.menu()
    assert len(menu["commands"]) == len(CATALOGUE)
    assert any(not c["availability"]["available"] for c in menu["commands"])


def test_the_menu_header_names_the_selected_level():
    service = service_of("protein_only.pdb")
    assert service.menu()["header"] == "Nothing selected"
    service.select("residue", atom_index=0)
    assert service.menu()["header"] == "Selected residue"


# ------------------------------------------------------------------- panels


def test_an_unknown_field_says_why_it_is_unknown_rather_than_showing_zero():
    service = service_of("protein_charged_ligand.pdb")
    panel = service.atom(0)
    for field in (panel.formal_charge, panel.partial_charge, panel.atom_type):
        assert not field.known
        assert field.reason.strip(), "an absent value must say why it is absent"
        assert field.value is None, "an unknown value must not be filled with a default"


def test_the_atom_panel_reports_its_bonded_neighbours_with_the_bond_source():
    service = service_of("carbohydrate.pdb")
    panel = service.atom(0)
    assert panel.bonded
    for neighbour in panel.bonded:
        assert neighbour.distance > 0
        assert neighbour.order_source in ("geometry", "declared")


def test_the_residue_panel_separates_not_modelled_from_not_drawn():
    payload = build_geometry(
        read_snapshot(FIXTURES / "inspector" / "small_protein.pdb"), tier="backbone"
    )
    service = WorkspaceService(payload)
    truncated = next(
        (position for position, entry in enumerate(payload.residues) if entry.truncated),
        None,
    )
    assert truncated is not None
    panel = service.residue(truncated)
    assert panel.not_drawn > 0
    assert any("not drawn" in note for note in panel.notes)
    assert not panel.missing_atoms.known, (
        "which atoms are missing needs a template and is not decided here"
    )


def test_the_component_panel_counts_every_occurrence():
    service = service_of("three_equivalent_ligands.pdb")
    entry = next(e for e in service.payload.residues if not e.is_polymer)
    panel = service.component(entry.name, entry.role)
    assert panel.occurrences >= 2
    assert len(panel.occurrence_ids) == panel.occurrences
    assert panel.formula


def test_the_chain_panel_shows_gaps_as_gaps():
    service = WorkspaceService(
        build_geometry(read_snapshot(FIXTURES / "inspector" / "small_protein.pdb"))
    )
    panel = service.chain(0)
    assert panel.sequence_letters
    assert len(panel.sequence_letters) == panel.polymer_residue_count
    assert len(panel.segments) >= 1


def test_an_unrecognised_residue_is_x_in_the_sequence_not_silently_dropped():
    from titan.workspace.panels import one_letter

    assert one_letter("ALA") == "A"
    assert one_letter("HIE") == "H", "a protonation variant keeps its parent letter"
    assert one_letter("QQQ") == "X", "an unknown residue is X, and is still a position"


# ---------------------------------------------------------------- hierarchy


def test_the_hierarchy_addresses_every_node_canonically():
    service = service_of("coordinated_metal.pdb")
    tree = service.hierarchy()

    def walk(node):
        yield node
        for child in node.children:
            yield from walk(child)

    for node in walk(tree):
        if node.kind in ("residue", "component"):
            assert node.selection_key, f"{node.label} cannot be selected"
            assert "#" in node.selection_key, (
                "a residue must be addressed by its canonical uid, occurrence "
                "included"
            )


def test_a_sequence_gap_is_a_gap_and_not_a_renumbering():
    payload = build_geometry(read_snapshot(FIXTURES / "inspector" / "small_protein.pdb"))
    service = WorkspaceService(payload)
    tracks = service.sequence()
    assert tracks
    for track in tracks:
        for gap in track.gaps:
            assert gap.from_resseq < gap.to_resseq
            assert gap.label.strip()
        # The letters string must have one character per drawn residue and must
        # not have been padded across a gap.
        assert len(track.letters) == len(track.residues)


# ------------------------------------------------------------------ findings


def test_a_finding_carries_geometry_an_overlay_and_actions():
    from titan.workspace.findings import bind_findings

    service = service_of("protein_charged_ligand.pdb")

    class FakeDiagnostic:
        id = "diag-0001"
        code = "ALTLOC.MULTIPLE"
        severity = "warning"
        title = "two locations"
        detail = ""
        hint = None
        source = "structure.detectors"
        blocking = False
        residue_ids = [service.payload.residues[0].id]

    findings = bind_findings(service.workspace, [FakeDiagnostic()], run_id="r1")
    finding = findings[0]
    assert finding.atom_indices, "a finding must know where it is"
    assert finding.overlay.kind != "none"
    assert finding.actions, "a finding must offer something to do about it"
    for action in finding.actions:
        assert action.command_id in BY_ID, (
            "a finding must not offer a command that does not exist"
        )
        assert action.reason.strip()


def test_a_finding_about_nothing_locatable_says_so_rather_than_focusing_anywhere():
    from titan.workspace.findings import bind_findings

    service = service_of("protein_only.pdb")

    class Filewide:
        id = "diag-0002"
        code = "SESSION.RUN_FAILED"
        severity = "error"
        title = "the file could not be read"
        detail = ""
        hint = None
        source = "session"
        blocking = True
        residue_ids: list[str] = []

    finding = bind_findings(service.workspace, [Filewide()])[0]
    assert not finding.locatable
    assert finding.focus_atom_indices == []


# ------------------------------------------------------------------ workflow


def test_a_proposal_records_intent_and_changes_nothing():
    service = service_of("protein_charged_ligand.pdb")
    before = list(service.workspace.positions)
    service.select("residue", atom_index=0)
    proposal = service.propose("protonation_review", note="check this")
    assert proposal.selection.anchors
    assert list(service.workspace.positions) == before
    assert service.state().proposals == [proposal.id]


def test_the_review_list_keeps_the_selection_that_made_it():
    service = service_of("protein_only.pdb")
    service.select("residue", atom_index=1)
    item = service.add_to_review("look again")
    assert item.selection.anchors == service.selection.anchors


# ---------------------------------------------- the selection cascade, up/down


def _peptide() -> WorkspaceService:
    return WorkspaceService(build_geometry(read_snapshot(FIXTURES / "charged_peptide.pdb")))


def test_expanding_climbs_the_containment_cascade():
    """↑ is the interaction that replaced five menu entries.

    Select atom / residue / observed segment / chain were the same question
    asked four times. No reference offers that list: ChimeraX puts the whole
    cascade on the arrow keys, PyMOL and Mol* make the level a global picking
    mode. The property under test is that each step *contains* the one before,
    which is what makes it a cascade rather than four unrelated commands.
    """
    service = _peptide()
    service.select(level="atom", atom_index=10)
    sizes = [len(service.selection.atom_indices)]
    levels = [service.selection.level]
    for _ in range(4):
        grown, _why = service.expand_selection()
        sizes.append(len(grown.atom_indices))
        levels.append(grown.level)

    assert levels == ["atom", "residue", "segment", "chain", "model"]
    assert sizes == sorted(sizes), f"a step inward: {sizes}"
    assert sizes[0] == 1 and sizes[-1] > sizes[0]


def test_narrowing_returns_exactly_what_expanding_grew_from():
    """↓ is a history, not a recomputation, and it cannot be anything else.

    Narrowing a chain by taking each atom's segment and unioning them returns
    the chain — going outward is a function of the selection, coming back in is
    not. UCSF Chimera's own wording for the same pair is that Narrow "narrows a
    *previously broadened* selection", so the stack is the mechanism there too.

    Checked on a selection built by hand out of two residues, which is the case
    a recomputed narrow would silently reduce to one.
    """
    service = _peptide()
    service.select(level="residue", atom_index=10)
    service.select(level="residue", atom_index=40, mode="add")
    before = list(service.selection.atom_indices)
    assert len(before) > 1

    grown, _ = service.expand_selection()
    assert len(grown.atom_indices) > len(before), "↑ did not broaden"

    back, why = service.narrow_selection()
    assert list(back.atom_indices) == before, why
    assert back.level == "residue"


def test_adding_to_a_selection_keeps_the_level_so_it_can_still_be_broadened():
    """Shift-click then ↑ did nothing at all, and this is why.

    `union` returned level `set` whatever it was handed, and `set` means
    "chosen by hand, not inside anything" — which `expand` refuses by design.
    So the most ordinary thing a user does before broadening, adding a second
    residue, was exactly what disabled broadening.

    A union of *different* levels is still a set: an atom plus a chain is not
    an atom-thing or a chain-thing and there is no honest level for it.
    """
    service = _peptide()
    service.select(level="residue", atom_index=10)
    service.select(level="residue", atom_index=40, mode="add")
    assert service.selection.level == "residue"

    _grown, why = service.expand_selection()
    assert service.selection.level == "segment", why

    service.select(level="atom", atom_index=10)
    service.select(level="chain", atom_index=40, mode="add")
    assert service.selection.level == "set", (
        "two different levels unioned claim to be one of them"
    )


def test_narrowing_a_selection_that_was_never_broadened_is_refused_not_guessed():
    """A chain selected directly is not "a broadened" anything.

    Inventing a residue inside it would be picking one of two hundred for the
    user. The refusal names the reason, which is what the menu shows and what
    ↓ reports.
    """
    service = _peptide()
    service.select(level="chain", atom_index=10)
    before = list(service.selection.atom_indices)

    back, why = service.narrow_selection()
    assert list(back.atom_indices) == before, "it narrowed anyway"
    assert "made directly" in why and "chain" in why


def test_a_new_click_forgets_the_cascade():
    """Or ↓ resurrects a selection the user abandoned three clicks ago.

    Which, from the viewport, is indistinguishable from the viewer selecting
    something on its own.
    """
    service = _peptide()
    service.select(level="atom", atom_index=10)
    service.expand_selection()

    service.select(level="atom", atom_index=40)
    unrelated = list(service.selection.atom_indices)
    back, why = service.narrow_selection()
    assert list(back.atom_indices) == unrelated, why
    assert "made directly" in why


def test_the_select_group_is_the_verb_and_has_no_per_level_entries():
    """Fourteen entries became eight, and the group was renamed.

    Every other group *acts* on the selection, so "Selection" distinguished
    nothing; "Select" is the only group that changes what is selected. The four
    per-level entries went to the cascade. `select.component` stayed because it
    is identity rather than containment — every HEM in the file — and no amount
    of broadening reaches it.
    """
    ids = {command.command_id for command in CATALOGUE if command.group == "select"}
    assert ids == {
        "select.expand", "select.narrow", "select.connected", "select.component",
        "select.within", "select.invert", "select.name", "select.clear",
    }, sorted(ids)

    assert not any(command.group == "selection" for command in CATALOGUE), (
        'the group is "select", the verb; "Selection" named what every group does'
    )

    by_id = {command.command_id: command for command in CATALOGUE}
    assert by_id["select.expand"].shortcut == "Up"
    assert by_id["select.narrow"].shortcut == "Down"


def test_the_cascade_commands_run_on_the_backend():
    """They were `renderer_only`, and that made them do nothing.

    The shell routes purely on mutability, so a renderer command goes to the
    viewport — which has no branch for any of them and answers `default: return
    false`. Expand and Invert were menu items that did nothing, silently, while
    the RPCs to do them sat in the client with no caller.

    They belong on the backend because they need the topology index: which
    chain an atom is in is not a question the viewport can answer at a reduced
    detail tier, where it is not holding every atom.
    """
    by_id = {command.command_id: command for command in CATALOGUE}
    for command_id in ("select.expand", "select.narrow", "select.invert",
                       "select.connected", "select.component"):
        assert by_id[command_id].mutability == "backend_analysis", (
            f"{command_id} is a renderer command again, so the viewport "
            "receives it and silently drops it"
        )
        assert by_id[command_id].executor == "backend"


def test_narrow_is_offered_only_when_there_is_an_expansion_to_undo():
    """Shown disabled with the reason, not offered and then refused.

    The arrow keys read this same availability, so ↓ on a selection that was
    never broadened says why instead of doing nothing — which is the failure
    mode the whole cascade replaced.
    """
    service = _peptide()
    service.select(level="atom", atom_index=10)
    narrow = availability(BY_ID["select.narrow"], service.context())
    assert not narrow.available
    assert "nothing to narrow back to" in narrow.reason

    service.expand_selection()
    narrow = availability(BY_ID["select.narrow"], service.context())
    assert narrow.available, narrow.reason

    service.narrow_selection()
    assert not availability(BY_ID["select.narrow"], service.context()).available


# ------------------------------------------------------ the menu has two levels


SHELL = Path(__file__).resolve().parents[1] / "desktop" / "src"


def test_the_menus_first_level_is_short():
    """One flat column of 46 live commands is not a menu.

    Measured before the change, on protein G: right-clicking a single residue
    left 46 of 55 commands *available* — not greyed out, live — under six
    headings. The disabled ones were never the size problem; only nine were
    disabled, and each said why.

    Nothing in the field presents 46. ChimeraX's context menu is about five
    entries and the rest of the program lives in its menu bar, its toolbars and
    its command line; PyMOL reaches as many actions as we have through five
    buttons that each open a submenu.

    The bound is on the *first level*: a handful of promoted commands plus one
    row per group. Growing the catalogue is free; growing what you must read
    before you can act is not.
    """
    promoted = [command for command in CATALOGUE if command.promoted]
    groups = {command.group for command in CATALOGUE}
    first_level = len(promoted) + len(groups)
    assert first_level <= 12, (
        f"the menu's first level is {first_level} rows: {len(promoted)} promoted "
        f"commands and {len(groups)} groups. Promote less, or nest more."
    )
    assert len(promoted) >= 1, "nothing is reachable without opening a submenu"


def test_the_promoted_commands_are_the_ones_a_click_is_usually_for():
    """Named, so promoting a fifth is a decision somebody makes on purpose.

    Focus and Clear carry the two keyboard shortcuts. Hide is the other half of
    Focus — look at this, stop looking at that. Show sticks is the explicit ask
    the whole reveal feature exists to serve: a selection marks, and *this* is
    what draws it.
    """
    promoted = {command.command_id for command in CATALOGUE if command.promoted}
    assert promoted == {
        "view.focus", "view.hide", "representation.show_sticks", "select.clear",
    }, sorted(promoted)


def test_measuring_is_its_own_group():
    """A measurement is a mode; an analysis is a question already answerable.

    Thirteen entries under one heading mixed five commands that arm the click
    stream and wait for more picks with eight that come back with a result —
    and put "then click" chips beside entries that never wait.
    """
    measure = [c for c in CATALOGUE if c.group == "measure"]
    analysis = [c for c in CATALOGUE if c.group == "analysis"]
    assert measure and analysis
    assert all(c.command_id.startswith("measure.") for c in measure)
    assert all(c.interactive for c in measure), (
        "a command that does not wait for another click is not a measurement"
    )

    # The converse does *not* hold, and pretending it did would have moved a
    # command to suit a test. `analysis.compare` waits too, but for a second
    # *selection* rather than for picks, and it returns a comparison rather
    # than a geometric quantity. It is the one interactive entry outside
    # Measure, named here so a second one is a decision rather than a drift.
    interactive_analysis = {c.command_id for c in analysis if c.interactive}
    assert interactive_analysis == {"analysis.compare"}, sorted(interactive_analysis)


def test_the_shell_renders_every_group_the_catalogue_uses():
    """The menu is the catalogue, so a group with no heading is invisible.

    `GROUP_ORDER` drives rendering and filters on it, so a command in a group
    the shell does not list is dropped silently — it is in the catalogue, the
    backend resolves its availability, and it never appears.
    """
    order = (SHELL / "lib" / "workspace.ts").read_text()
    listed = set(re.findall(r'\{ group: "(\w+)", title: "', order))
    used = {command.group for command in CATALOGUE}
    assert used <= listed, f"no heading for {sorted(used - listed)}"
    assert listed <= used, f"heading for a group nothing is in: {sorted(listed - used)}"


def test_the_menu_does_not_clip_its_own_submenus():
    """`overflow-y: auto` on the parent would cut every submenu off.

    A scroll container clips absolutely positioned descendants, and the panels
    are positioned against their row *inside* the menu. The scroll existed for
    the 46-item list; with an eleven-row first level there is nothing left to
    scroll, and leaving it in place would have traded a long menu for submenus
    that are invisible past the menu's own edge.
    """
    css = (SHELL / "styles.css").read_text()
    block = css[css.index(".context-menu {"):]
    block = block[: block.index("}")]
    assert "overflow: visible" in block, (
        "the context menu scrolls again, which clips the submenu panels"
    )
    assert "context-menu-panel" in css, "the submenu panel has no styles"


# ------------------------------- the inspection scene must not replace geometry


def test_the_scene_route_carries_less_than_the_geometry_route():
    """The measurement behind the rule, so it is a fact and not a memory.

    Both describe the same file. The scene route is the older presentation
    layer and it drops the two things a viewport cannot re-derive: the bonds,
    and the residue's role. Loading it over a live geometry therefore throws
    away every bond in the molecule — Sticks and Lines draw nothing, Select
    whole molecule and the bonded analyses go unavailable — and breaks colour
    by component role, which reads a field that is simply not there.

    Asserted as a *difference*, not as a defect in `build_structure_view`: the
    scene is a presentation contract with its own job, and the fix is that the
    shell stops swapping one for the other.
    """
    from titan.presentation.scene import build_structure_view

    snapshot = read_snapshot(FIXTURES / "charged_peptide.pdb")
    view = build_structure_view(snapshot, label="original", detail="full")
    payload = build_geometry(read_snapshot(FIXTURES / "charged_peptide.pdb"))

    assert len(view.atoms) == payload.atom_count, (
        "the two routes disagree about how many atoms the file has"
    )
    assert payload.bond_count > 0
    assert not getattr(view, "bonds", None), (
        "the scene now carries bonds; if that is deliberate, this test and the "
        "rule in App.tsx that keeps geometry loaded should both be revisited"
    )
    assert not hasattr(view.residues[0], "role"), (
        "the scene now carries a residue role; see the note above"
    )
    # And the field the fallback depends on is there, so a click after a scene
    # load still names the file's atom rather than a scene position.
    assert view.atoms[0].topology_index == 0


def test_an_inspection_scene_does_not_replace_a_loaded_geometry():
    """The shell was doing what the backend explicitly says it does not.

    `sidecar.py` states that findings attach to the structure the user has been
    navigating and "do not replace it". The backend kept that promise; the
    shell watched for the artifact and swapped the structure on its own, which
    is why Sticks, colour by role and connectivity all broke at the moment
    Inspect finished and not before.

    The prepared scene still replaces, and must: it carries a *different*
    structure and the mapping to it.
    """
    app = (SHELL / "App.tsx").read_text()
    block = app[app.index("const prepared = sceneRun?.artifacts.find"):]
    block = block[: block.index("if (!artifact)")]
    assert "hasGeometry ? undefined : inspection" in block, (
        "an inspection scene replaces the geometry again, taking every bond "
        "in the molecule with it"
    )
    assert "prepared ??" in block, (
        "the prepared scene no longer wins, so the original/prepared toggle "
        "has nothing to toggle between"
    )
