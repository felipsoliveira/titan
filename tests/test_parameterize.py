"""Parameterize, over a matrix of systems it has never been told the names of.

Every fixture here is synthetic and deliberately unremarkable: `LIG`, `SUG`,
`MOD`, `UNK`. If the classifier or the router needed to recognise a molecule to
handle it, none of these would work — which is the point. The systems this
project was developed against appear only in `test_ions_and_routing.py` and the
integration tests, as regression.

The claims under test, in order:

    a component is what its chemistry says, not what its residue is called
    two occurrences share parameters only after an atom-by-atom check
    a route is chosen by capability, never by name
    a metal never reaches the organic route
    missing bond orders block; missing hydrogens block; ambiguity blocks
    a covalent component is refused rather than cut out
    nothing is silently dropped
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from titan.parameterize.categories import (
    ClassificationInput,
    ComponentCategory,
    classify,
)
from titan.parameterize.chemistry import (
    ChemistrySourceKind,
    apply_chemistry,
    chemistry_from_geometry,
    read_conect_records,
    read_mol2_graph,
    read_sdf_graph,
)
from titan.parameterize.execution import ParameterizationExecutionResult
from titan.parameterize.forcefield import (
    ProjectForceFieldContext,
    compatibility_diagnostics,
    propose_context,
)
from titan.parameterize.graph import (
    BondEvidence,
    GraphAtom,
    GraphBond,
    MoleculeGraph,
    atom_correspondence,
    graph_hash,
    metal_coordination,
    propose_bonds_from_geometry,
)
from titan.parameterize.identity import identity_of, may_share_parameters
from titan.parameterize.inventory import build_inventory
from titan.parameterize.libraries import build_library_index
from titan.parameterize.router import Route, plan_routes
from titan.structure import read_snapshot

COMPONENTS = Path(__file__).parent / "fixtures" / "components"


@pytest.fixture(scope="module")
def toolkit_root():
    from titan.environment import discover

    usable = [i for i in discover() if i.usable]
    if not usable:
        pytest.skip("no usable MD toolkit installation")
    return usable[0]


@pytest.fixture(scope="module")
def library(toolkit_root):
    return build_library_index(str(toolkit_root.root), toolkit_root.id)


def survey(name: str, library, **kwargs):
    """Inventory, context and routes for one fixture."""
    snapshot = read_snapshot(COMPONENTS / name)
    inventory = build_inventory(snapshot, library=library, **kwargs)
    context = propose_context(library.root, inventory.categories)
    return inventory, context, plan_routes(inventory.entries, context)


def graph(spec, bonds, charges=None, evidence=BondEvidence.CHEMISTRY_FILE):
    charges = charges or {}
    return MoleculeGraph(
        atoms=[
            GraphAtom(index=i, element=e, formal_charge=charges.get(i, 0))
            for i, e in enumerate(spec)
        ],
        bonds=[
            GraphBond(a=a, b=b, order=o, evidence=evidence) for a, b, o in bonds
        ],
        evidence=evidence,
    )


# ------------------------------------------------------- the graph itself


def test_bond_orders_are_never_invented_from_distance():
    """The whole reason a distance-derived graph is a different kind of thing."""
    atoms = [GraphAtom(index=i, element=e) for i, e in enumerate(["C", "C", "O"])]
    bonds = propose_bonds_from_geometry(
        atoms, [(0, 0, 0), (1.5, 0, 0), (2.0, 1.2, 0)]
    )
    assert bonds, "nothing was proposed at bonding distance"
    assert all(b.order is None for b in bonds)
    assert all(b.evidence is BondEvidence.GEOMETRY for b in bonds)

    proposed = MoleculeGraph(atoms=atoms, bonds=bonds, evidence=BondEvidence.GEOMETRY)
    assert not proposed.has_bond_orders


def test_a_metal_contact_is_not_a_bond():
    """Measured: a first-shell metal-oxygen contact is inside the covalent cutoff.

    Emitting a bond there fuses the metal into whatever it coordinates, and the
    merged thing classifies as neither.
    """
    atoms = [
        GraphAtom(index=0, element="Mg"),
        GraphAtom(index=1, element="O"),
        GraphAtom(index=2, element="O"),
    ]
    coordinates = [(0, 0, 0), (2.0, 0, 0), (-2.0, 0, 0)]

    assert propose_bonds_from_geometry(atoms, coordinates) == []
    contacts = metal_coordination(atoms, coordinates)
    assert contacts == {0: [1, 2]}, "the coordination is recorded, not discarded"


def test_a_graph_with_unknown_orders_never_hashes_like_one_with_orders():
    known = graph(["C", "C", "O"], [(0, 1, 1), (1, 2, 1)])
    unknown = MoleculeGraph(
        atoms=known.atoms,
        bonds=[
            GraphBond(a=0, b=1, order=None, evidence=BondEvidence.GEOMETRY),
            GraphBond(a=1, b=2, order=None, evidence=BondEvidence.GEOMETRY),
        ],
        evidence=BondEvidence.GEOMETRY,
    )
    assert graph_hash(known) != graph_hash(unknown)


def test_different_bond_orders_are_different_molecules():
    assert graph_hash(graph(["C", "C", "O"], [(0, 1, 1), (1, 2, 1)])) != graph_hash(
        graph(["C", "C", "O"], [(0, 1, 2), (1, 2, 1)])
    )


def test_different_formal_charges_are_different_molecules():
    """A protonation state is a molecule, for parameterisation purposes."""
    neutral = graph(["N", "H", "H", "H"], [(0, 1, 1), (0, 2, 1), (0, 3, 1)])
    charged = graph(
        ["N", "H", "H", "H"], [(0, 1, 1), (0, 2, 1), (0, 3, 1)], charges={0: 1}
    )
    assert graph_hash(neutral) != graph_hash(charged)


def test_symmetric_atoms_are_matched_rather_than_refused():
    """Water's two hydrogens share a label because they are interchangeable."""
    water = graph(["O", "H", "H"], [(0, 1, 1), (0, 2, 1)])
    mapping = atom_correspondence(water, graph(["O", "H", "H"], [(0, 1, 1), (0, 2, 1)]))
    assert mapping is not None and len(mapping) == 3


def test_a_single_atom_has_known_bond_orders():
    """It has no bonds to be uncertain about — and four identical ions must merge."""
    lone = MoleculeGraph(atoms=[GraphAtom(index=0, element="K", formal_charge=1)])
    assert lone.has_bond_orders

    many_atoms_no_bonds = MoleculeGraph(
        atoms=[GraphAtom(index=i, element="C") for i in range(3)]
    )
    assert not many_atoms_no_bonds.has_bond_orders, (
        "atoms nothing has connected is a missing graph, not a bondless molecule"
    )


# ----------------------------------------------------------- classification


@pytest.mark.parametrize(
    "fixture,expected",
    [
        ("protein_only.pdb", ComponentCategory.STANDARD_PROTEIN),
        ("carbohydrate.pdb", ComponentCategory.CARBOHYDRATE),
        ("lipid_tail.pdb", ComponentCategory.LIPID),
        ("covalent_modification.pdb", ComponentCategory.MODIFIED_PROTEIN),
        ("unknown_component.pdb", ComponentCategory.UNKNOWN_NONPOLYMER),
    ],
)
def test_components_are_classified_from_chemistry(fixture, expected, library):
    """None of these fixtures uses a name any rule could recognise."""
    inventory, _, _ = survey(fixture, library)
    assert expected in inventory.categories, (
        f"{fixture} classified as {inventory.counts()}"
    )


def test_a_lone_unknown_atom_is_not_called_an_ion(library):
    """One atom is not enough. Whether ion parameters exist is what matters."""
    inventory, _, plan = survey("unknown_component.pdb", library)
    entry = inventory.entries[0]
    assert entry.category is ComponentCategory.UNKNOWN_NONPOLYMER
    assert plan.for_component(entry.component_id).route is Route.UNIDENTIFIED


def test_every_classification_carries_its_evidence_and_its_runners_up():
    """Two categories that fit almost equally is a fact the user needs."""
    chain = graph(
        [f"C" for _ in range(16)], [(i, i + 1, 1) for i in range(15)]
    )
    result = classify(ClassificationInput(graph=chain))
    assert result.evidence, "no evidence was recorded for the winner"
    assert result.competing, "the runners-up were discarded"
    assert all(c.confidence <= result.confidence for c in result.competing)
    assert {c.category for c in result.competing} & {
        ComponentCategory.LIGAND, ComponentCategory.COFACTOR
    }


def test_a_motif_outranks_the_residual():
    """A positive signature must beat 'a free carbon-containing component'."""
    chain = graph([f"C" for _ in range(16)], [(i, i + 1, 1) for i in range(15)])
    result = classify(ClassificationInput(graph=chain))
    assert result.category is ComponentCategory.LIPID
    assert result.competing[0].category is ComponentCategory.LIGAND


def test_a_user_declaration_outranks_everything(library):
    inventory, _, _ = survey(
        "lipid_tail.pdb", library,
        declared_categories={"LIP": ComponentCategory.LIGAND},
    )
    assert inventory.entries[0].category is ComponentCategory.LIGAND


# ---------------------------------------------------------------- identity


def test_equivalent_occurrences_merge_only_with_real_chemistry(library):
    """Three identical ligands are one entity — once their orders are known.

    Without a chemistry source they stay three, and that is correct: a graph
    with no orders is shared by every tautomer, so merging on it would pool
    molecules that are not the same.
    """
    without, _, _ = survey("three_equivalent_ligands.pdb", library)
    ligands = without.of_category(ComponentCategory.LIGAND)
    assert len(ligands) == 3, "merged without knowing the bond orders"

    with_chemistry, _, _ = survey(
        "three_equivalent_ligands.pdb", library,
        chemistry_files={"LIG": COMPONENTS / "ethanol.sdf"},
    )
    merged = with_chemistry.of_category(ComponentCategory.LIGAND)
    assert len(merged) == 1
    assert merged[0].occurrence_count == 3


def test_merged_occurrences_each_keep_their_own_atom_mapping(library):
    """This is what puts a charge derived once on the right atom of copy three."""
    inventory, _, _ = survey(
        "three_equivalent_ligands.pdb", library,
        chemistry_files={"LIG": COMPONENTS / "ethanol.sdf"},
    )
    entity = inventory.of_category(ComponentCategory.LIGAND)[0]
    assert entity.occurrence_count == 3
    for occurrence in entity.occurrences:
        assert occurrence.atom_mapping, "an occurrence with no mapping"
        assert len(occurrence.atom_mapping) == len(entity.graph.atoms)
    # Different structural atoms, one canonical numbering.
    assert len({tuple(sorted(o.atom_indices)) for o in entity.occurrences}) == 3
    assert len({o.occurrence_id for o in entity.occurrences}) == 3


def test_chemically_distinct_ligands_never_merge(library):
    inventory, _, _ = survey(
        "two_distinct_ligands.pdb", library,
        chemistry_files={
            "LIG": COMPONENTS / "ethanol.sdf",
        },
    )
    formulas = {e.formula for e in inventory.of_category(ComponentCategory.LIGAND)}
    assert len(formulas) == 2, formulas


def test_parameters_are_not_shared_across_force_fields():
    """The same molecule under two force fields is two answers."""
    molecule = graph(["C", "C", "O"], [(0, 1, 1), (1, 2, 1)])
    left = identity_of(molecule, net_charge=0, force_field="gaff2", charge_method="bcc")
    right = identity_of(molecule, net_charge=0, force_field="gaff", charge_method="bcc")

    verdict = may_share_parameters(
        molecule, molecule, left_identity=left, right_identity=right
    )
    assert not verdict.equivalent
    assert "force field" in verdict.reason


def test_parameters_are_not_shared_across_charge_methods():
    molecule = graph(["C", "C", "O"], [(0, 1, 1), (1, 2, 1)])
    left = identity_of(molecule, net_charge=0, force_field="gaff2", charge_method="bcc")
    right = identity_of(molecule, net_charge=0, force_field="gaff2", charge_method="resp")
    assert not may_share_parameters(
        molecule, molecule, left_identity=left, right_identity=right
    ).equivalent


def test_an_unordered_graph_is_never_reusable():
    skeleton = MoleculeGraph(
        atoms=[GraphAtom(index=i, element=e) for i, e in enumerate(["C", "C", "O"])],
        bonds=[
            GraphBond(a=0, b=1, order=None, evidence=BondEvidence.GEOMETRY),
            GraphBond(a=1, b=2, order=None, evidence=BondEvidence.GEOMETRY),
        ],
        evidence=BondEvidence.GEOMETRY,
    )
    identity = identity_of(skeleton, net_charge=0)
    assert not identity.reusable
    verdict = may_share_parameters(
        skeleton, skeleton, left_identity=identity, right_identity=identity
    )
    assert not verdict.equivalent
    assert "tautomer" in verdict.reason


# --------------------------------------------------------------- chemistry


def test_an_sdf_supplies_orders_and_charges():
    molecule = read_sdf_graph(COMPONENTS / "acetate.sdf")
    assert molecule.has_bond_orders
    assert molecule.formal_charge == -1
    assert 2.0 in {b.order for b in molecule.bonds}


def test_a_mol2_with_unknown_orders_stays_unknown():
    """`un` is not silently promoted to a single bond."""
    molecule = read_mol2_graph(COMPONENTS / "ambiguous_orders.mol2")
    assert not molecule.has_bond_orders
    assert any(b.order is None for b in molecule.bonds)


def test_chemistry_is_refused_when_the_atoms_do_not_correspond():
    """An SDF for a different molecule is rejected, not applied."""
    skeleton_atoms = [
        GraphAtom(index=i, element=e, name=f"{e}{i}")
        for i, e in enumerate(["C", "C", "O"])
    ]
    skeleton = chemistry_from_geometry(
        skeleton_atoms, [(0, 0, 0), (1.5, 0, 0), (2.0, 1.2, 0)]
    ).graph
    wrong = read_sdf_graph(COMPONENTS / "acetate.sdf")

    applied = apply_chemistry(
        skeleton, wrong, source=ChemistrySourceKind.USER_CHEMISTRY_FILE,
        source_path=COMPONENTS / "acetate.sdf",
    )
    assert not applied.carries_bond_orders
    assert any(
        d.code.startswith("PARAMETERIZATION.CHEMISTRY") for d in applied.diagnostics
    )


def test_applying_chemistry_keeps_the_structures_own_atom_names():
    """The names are what every mapping downstream is keyed on."""
    skeleton_atoms = [
        GraphAtom(index=i, element=e, name=n)
        for i, (e, n) in enumerate([("C", "CA"), ("C", "CB"), ("O", "OG")])
    ]
    skeleton = chemistry_from_geometry(
        skeleton_atoms, [(0, 0, 0), (1.5, 0, 0), (2.0, 1.2, 0)]
    ).graph
    donor = graph(["C", "C", "O"], [(0, 1, 1), (1, 2, 1)])

    applied = apply_chemistry(
        skeleton, donor, source=ChemistrySourceKind.USER_CHEMISTRY_FILE
    )
    assert applied.carries_bond_orders
    assert [a.name for a in applied.graph.atoms] == ["CA", "CB", "OG"]


def test_conect_records_are_read_as_connectivity_without_orders(tmp_path):
    path = tmp_path / "with_conect.pdb"
    path.write_text(
        "ATOM      1  C1  LIG A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  C2  LIG A   1      10.000   0.000   0.000  1.00  0.00           C\n"
        "CONECT    1    2\n"
        "END\n"
    )
    declared = read_conect_records(path)
    assert declared == {1: {2}}
    # Ten Angstroms apart: geometry would never propose this bond, so the graph
    # having it proves the CONECT record was used.
    from titan.parameterize.inventory import build_structure_graph

    structure_graph, _, _ = build_structure_graph(
        read_snapshot(path), conect=declared
    )
    assert len(structure_graph.bonds) == 1
    assert structure_graph.bonds[0].order is None
    assert structure_graph.bonds[0].evidence is BondEvidence.STRUCTURE_DECLARED


# ------------------------------------------------------------------ routes


def test_a_metal_never_reaches_the_organic_route(library):
    """The closure criterion, asserted directly."""
    inventory, _, plan = survey("coordinated_metal.pdb", library)
    for entry in inventory.entries:
        if entry.graph.metals:
            decision = plan.for_component(entry.component_id)
            assert decision.route is not Route.ORGANIC_LIGAND
            assert decision.route is Route.METAL_CENTRE
            assert not decision.executable
            assert "PARAMETERIZATION.SPECIALIZED_METAL_MODEL_REQUIRED" in [
                d.code for d in decision.diagnostics
            ]
            break
    else:
        pytest.fail("the fixture contains no metal")


def test_a_free_ion_takes_the_ion_route_and_a_coordinated_one_does_not(library):
    free, _, free_plan = survey("protein_with_ion.pdb", library)
    ion = next(e for e in free.entries if e.graph.metals or len(e.graph.atoms) == 1
               and e.category is ComponentCategory.MONOATOMIC_ION)
    assert free_plan.for_component(ion.component_id).route is Route.MONOATOMIC_ION
    assert ion.metal_coordination_number == 0

    bound, _, bound_plan = survey("coordinated_metal.pdb", library)
    metal = next(e for e in bound.entries if e.graph.metals)
    assert metal.metal_coordination_number > 0
    assert bound_plan.for_component(metal.component_id).route is Route.METAL_CENTRE


def test_missing_bond_orders_block_the_organic_route(library):
    inventory, _, plan = survey("protein_neutral_ligand.pdb", library)
    ligand = inventory.of_category(ComponentCategory.LIGAND)[0]
    decision = plan.for_component(ligand.component_id)
    assert not decision.executable
    assert "PARAMETERIZATION.BOND_ORDERS_REQUIRED" in [
        d.code for d in decision.diagnostics
    ]


def test_supplying_the_chemistry_unblocks_it(library):
    inventory, _, plan = survey(
        "protein_neutral_ligand.pdb", library,
        chemistry_files={"LIG": COMPONENTS / "ethanol.sdf"},
    )
    ligand = inventory.of_category(ComponentCategory.LIGAND)[0]
    decision = plan.for_component(ligand.component_id)
    assert decision.executable, [d.code for d in decision.diagnostics]
    assert decision.route is Route.ORGANIC_LIGAND


def test_a_charged_ligand_carries_its_charge_into_the_spec(library):
    inventory, _, plan = survey(
        "protein_charged_ligand.pdb", library,
        chemistry_files={"LIG": COMPONENTS / "acetate.sdf"},
    )
    ligand = inventory.of_category(ComponentCategory.LIGAND)[0]
    assert ligand.graph.formal_charge == -1
    assert ligand.identity.net_charge == -1
    assert plan.for_component(ligand.component_id).executable


def test_a_covalent_component_is_refused_not_fragmented(library):
    inventory, _, plan = survey("covalent_modification.pdb", library)
    entry = inventory.entries[0]
    decision = plan.for_component(entry.component_id)

    assert decision.route is Route.COVALENT_COMPONENT
    assert not decision.executable
    assert "PARAMETERIZATION.COVALENT_COMPONENT_REQUIRES_REVIEW" in [
        d.code for d in decision.diagnostics
    ]
    # And it is still one component: the modification was not cut off the chain.
    assert len(inventory.entries) == 1


def test_a_carbohydrate_is_not_sent_to_the_general_organic_route(library):
    inventory, context, plan = survey("carbohydrate.pdb", library)
    entry = inventory.of_category(ComponentCategory.CARBOHYDRATE)[0]
    decision = plan.for_component(entry.component_id)
    assert decision.route is Route.CARBOHYDRATE
    assert Route.ORGANIC_LIGAND in decision.alternatives

    # And with no carbohydrate force field selected, it blocks rather than
    # falling through to GAFF.
    bare = ProjectForceFieldContext()
    blocked = plan_routes(inventory.entries, bare).for_component(entry.component_id)
    assert not blocked.executable
    assert "PARAMETERIZATION.CARBOHYDRATE_FORCE_FIELD_REQUIRED" in [
        d.code for d in blocked.diagnostics
    ]


def test_a_lipid_is_not_sent_to_the_general_organic_route(library):
    inventory, _, plan = survey("lipid_tail.pdb", library)
    entry = inventory.of_category(ComponentCategory.LIPID)[0]
    assert plan.for_component(entry.component_id).route is Route.LIPID


def test_a_standard_polymer_never_runs_antechamber(library):
    inventory, _, plan = survey("protein_only.pdb", library)
    decision = plan.for_component(inventory.entries[0].component_id)
    assert decision.route is Route.POLYMER_TEMPLATE
    assert decision.executable
    assert "template" in decision.reason


def test_every_component_gets_a_route(library):
    """Routing is total. A component with no decision is one nothing decided."""
    for fixture in sorted(COMPONENTS.glob("*.pdb")):
        inventory, _, plan = survey(fixture.name, library)
        assert len(plan.decisions) == len(inventory.entries), fixture.name
        for entry in inventory.entries:
            assert plan.for_component(entry.component_id) is not None


# ----------------------------------------------------------- force fields


def test_a_missing_force_field_blocks_rather_than_defaulting():
    from titan.parameterize.categories import ComponentCategory as C

    diagnostics = compatibility_diagnostics(
        ProjectForceFieldContext(), {C.STANDARD_PROTEIN, C.LIGAND}
    )
    codes = [d.code for d in diagnostics]
    assert codes.count("FORCEFIELD.MISSING_FOR_CATEGORY") == 2
    assert all(d.severity == "error" for d in diagnostics)


def test_ion_parameters_must_match_the_water_model():
    from titan.parameterize.forcefield import ForceFieldChoice

    context = ProjectForceFieldContext(
        water_model=ForceFieldChoice(value="opc", confirmed=True),
        ion_set=ForceFieldChoice(value="li_merz_126_tip3p", confirmed=True),
    )
    codes = [
        d.code for d in compatibility_diagnostics(context, {ComponentCategory.SOLVENT})
    ]
    assert "FORCEFIELD.ION_WATER_MISMATCH" in codes


def test_every_proposal_is_reported_as_unconfirmed(library):
    """A default nobody saw is a scientific decision nobody made."""
    inventory, context, _ = survey("protein_neutral_ligand.pdb", library)
    assert context.unconfirmed, "a context was proposed with nothing to confirm"
    codes = [
        d.code for d in compatibility_diagnostics(context, inventory.categories)
    ]
    assert "FORCEFIELD.PROPOSAL_UNCONFIRMED" in codes


# ------------------------------------------------------------- the result


def test_a_result_cannot_drop_a_component(library):
    """The failure this type exists to make unrepresentable."""
    from titan.parameterize.execution import ValidationReport

    inventory, context, routing = survey("two_distinct_ligands.pdb", library)
    assert len(inventory.entries) >= 2

    with pytest.raises(Exception) as raised:
        ParameterizationExecutionResult(
            inventory=inventory, routing=routing, context=context,
            parameterized_components=[], library_components=[],
            unsupported_components=[],          # nothing accounted for
            validation=ValidationReport(),
        )
    assert "neither parameterised" in str(raised.value)


def test_a_result_accounts_for_blocked_components_as_unsupported(library):
    from titan.parameterize.execution import ValidationReport

    inventory, context, routing = survey("coordinated_metal.pdb", library)
    result = ParameterizationExecutionResult(
        inventory=inventory, routing=routing, context=context,
        unsupported_components=[e.component_id for e in inventory.entries],
        validation=ValidationReport(),
    )
    assert result.counts()["unsupported"] == len(inventory.entries)


# ------------------------------------------------------------------- cache


def test_the_cache_is_keyed_on_chemistry_not_on_a_name(tmp_path):
    from titan.parameterize.execution import ParameterCache, ParameterizationSpec

    cache = ParameterCache(tmp_path)
    left = ParameterizationSpec(
        component_id="c01-aaa", route=Route.ORGANIC_LIGAND,
        identity_key="the-same-molecule", net_charge=0,
        force_field="gaff2", charge_method="bcc",
    )
    right = left.model_copy(update={"component_id": "c07-zzz"})
    different_charge = left.model_copy(update={"net_charge": -1})

    assert cache.slot(left) == cache.slot(right), (
        "two ids for one molecule must share a slot"
    )
    assert cache.slot(left) != cache.slot(different_charge), (
        "a different net charge is a different computation"
    )


def test_a_cache_entry_whose_files_are_gone_is_a_miss(tmp_path):
    from titan.parameterize.execution import ParameterCache, ParameterizationSpec

    cache = ParameterCache(tmp_path)
    spec = ParameterizationSpec(
        component_id="c01", route=Route.ORGANIC_LIGAND, identity_key="k",
    )
    produced = tmp_path / "out.mol2"
    produced.write_text("@<TRIPOS>MOLECULE\n")
    cache.store(spec, {"mol2": produced}, {"atoms": []})

    assert cache.lookup(spec) is not None
    for path in cache.slot(spec).glob("*.mol2"):
        path.unlink()
    assert cache.lookup(spec) is None, "a stale slot reported a hit"


# -------------------------------------------------------------- artifacts


def test_the_inventory_artifact_records_evidence_and_competing_categories(
    tmp_path, library, toolkit_root
):
    """What the interface shows has to be in the file, not recomputed."""
    from titan.parameterize.service import ParameterizationService
    import asyncio

    snapshot = read_snapshot(COMPONENTS / "protein_neutral_ligand.pdb")
    service = ParameterizationService(toolkit_root)
    result = asyncio.run(
        service.execute(
            run_id="r1", snapshot=snapshot, directory=tmp_path / "out",
            allow_excluded=frozenset(
                e.component_id
                for e in build_inventory(snapshot, library=library).entries
            ),
        )
    )
    inventory_file = json.loads(
        Path(result.artifacts["component_inventory"]).read_text()
    )
    assert inventory_file["components"]
    for component in inventory_file["components"]:
        assert component["identity_key"]
        assert component["graph_hash"]
        assert "evidence" in component and component["evidence"]
        assert "competing" in component
        assert component["occurrences"]
        assert "bond_orders_known" in component


# ------------------------------------------------------------- performance
#
# These are correctness tests that happen to be about cost. The bond proposal
# was O(n²) and took 67 seconds on a 17,392-atom tetramer — the desktop showed
# an empty viewport and a still progress bar for that whole time, which a user
# reported as "nothing loaded and I could not cancel". A grid made it 0.17 s.


def _grid_free_pairs(atoms, coordinates, tolerance=0.45):
    """The original pairwise implementation, kept as the definition.

    The fast path is only allowed to be fast; it is not allowed to find
    different bonds. This is the reference it is checked against.
    """
    from titan.parameterize.graph import COVALENT_RADII

    found = []
    for i, atom in enumerate(atoms):
        radius_i = COVALENT_RADII.get(atom.element.capitalize())
        if radius_i is None or atom.is_metal:
            continue
        xi, yi, zi = coordinates[i]
        for j in range(i + 1, len(atoms)):
            other = atoms[j]
            if other.is_metal:
                continue
            radius_j = COVALENT_RADII.get(other.element.capitalize())
            if radius_j is None:
                continue
            if atom.is_hydrogen and other.is_hydrogen:
                continue
            xj, yj, zj = coordinates[j]
            limit = radius_i + radius_j + tolerance
            if (xi - xj) ** 2 + (yi - yj) ** 2 + (zi - zj) ** 2 <= limit * limit:
                found.append((atom.index, other.index))
    return sorted(found)


def _lattice(count: int, spacing: float = 1.4):
    """A dense block of atoms of mixed element, deterministic."""
    elements = ["C", "N", "O", "S", "H", "Mg"]
    atoms, coordinates = [], []
    side = int(round(count ** (1 / 3))) + 1
    index = 0
    for x in range(side):
        for y in range(side):
            for z in range(side):
                if index >= count:
                    break
                atoms.append(
                    GraphAtom(index=index, element=elements[index % len(elements)])
                )
                coordinates.append((x * spacing, y * spacing, z * spacing))
                index += 1
    return atoms, coordinates


def test_the_grid_finds_exactly_the_pairwise_bonds():
    """A faster answer that is a different answer is not an optimisation."""
    atoms, coordinates = _lattice(900)
    assert [
        (b.a, b.b) for b in propose_bonds_from_geometry(atoms, coordinates)
    ] == _grid_free_pairs(atoms, coordinates)


def test_the_grid_agrees_on_a_sparse_structure_too():
    """Atoms spread far enough apart that most cells are empty."""
    atoms, coordinates = _lattice(400, spacing=6.0)
    assert [
        (b.a, b.b) for b in propose_bonds_from_geometry(atoms, coordinates)
    ] == _grid_free_pairs(atoms, coordinates)


def test_bond_proposal_stays_usable_at_biological_scale():
    """A real tetramer is ~17,000 atoms. It has to finish in a moment."""
    import time

    atoms, coordinates = _lattice(20000)
    started = time.perf_counter()
    bonds = propose_bonds_from_geometry(atoms, coordinates)
    elapsed = time.perf_counter() - started

    assert bonds, "nothing was proposed on a dense lattice"
    # Generous by two orders of magnitude against the measured 0.17 s, so this
    # fails on a return to quadratic behaviour and not on a slow machine.
    assert elapsed < 15, (
        f"{len(atoms)} atoms took {elapsed:.1f}s. The pairwise version took 67s "
        "on a real structure and the window looked frozen."
    )


def test_motifs_are_not_searched_on_a_polymer_sized_component():
    """`_small_rings` walks every path of length six from every atom.

    On a whole chain that does not finish, and the question is meaningless
    anyway: a protein is not a carbohydrate however many rings it contains.
    """
    import time

    from titan.parameterize.categories import MOTIF_ATOM_LIMIT

    atoms, coordinates = _lattice(3000)
    assert len(atoms) > MOTIF_ATOM_LIMIT
    big = MoleculeGraph(
        atoms=atoms,
        bonds=propose_bonds_from_geometry(atoms, coordinates),
        evidence=BondEvidence.GEOMETRY,
    )

    started = time.perf_counter()
    result = classify(ClassificationInput(graph=big))
    elapsed = time.perf_counter() - started

    assert result.category is not None
    assert elapsed < 15, f"classifying a {len(atoms)}-atom component took {elapsed:.1f}s"
