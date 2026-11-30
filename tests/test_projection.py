"""Projecting a topology selection onto the atoms the viewer draws.

The rule this module exists for: a mask with an atom filter (`&!@H=`) must light
exactly the atoms it selects. Highlighting whole residues would show hydrogens
being restrained that are not — a picture that is confidently wrong about the
thing the user opened the viewer to check.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from titan.presentation import (
    build_structure_view,
    compress_indices,
    project_selection,
)
from titan.protocol import SelectionResolver, SelectionSpec
from titan.structure import read_snapshot
from titan.structure.plan import PreparationMapping, ResidueMappingEntry


@pytest.fixture
def snapshot(fixtures):
    return read_snapshot(fixtures / "duplicate_ion_numbering.pdb")


@pytest.fixture
def mapping(snapshot) -> PreparationMapping:
    """Identity mapping: every residue keeps its place, index = order."""
    mapping = PreparationMapping(source=snapshot.path)
    for index, residue in enumerate(
        sorted(snapshot.residues, key=lambda r: r.order), start=1
    ):
        mapping.entries.append(
            ResidueMappingEntry(
                original_chain=residue.uid.chain,
                original_resseq=residue.uid.resseq,
                original_icode=residue.uid.icode,
                original_resname=residue.name,
                original_occurrence=residue.uid.occurrence,
                prepared_chain=residue.uid.chain,
                prepared_resseq=residue.uid.resseq,
                prepared_resname=residue.name,
                tleap_index=index,
            )
        )
    return mapping


# ------------------------------------------------------------- compression


@pytest.mark.parametrize(
    "indices,expected",
    [
        ([0, 1, 2], [(0, 2)]),
        ([0, 2, 4], [(0, 0), (2, 2), (4, 4)]),
        ([0, 1, 2, 5, 7, 8], [(0, 2), (5, 5), (7, 8)]),
        ([], []),
        ([7], [(7, 7)]),
    ],
)
def test_index_compression(indices, expected):
    assert compress_indices(indices) == expected


def test_compression_keeps_the_payload_small():
    """22,052 contiguous atoms cost one pair, not 22,052 identifiers."""
    ranges = compress_indices(list(range(22_052)))
    assert ranges == [(0, 22_051)]


def test_compression_round_trips():
    from titan.presentation.projection import SelectionProjection

    indices = [0, 1, 2, 9, 10, 40]
    projection = SelectionProjection(
        semantic="test", atom_index_ranges=compress_indices(indices)
    )
    assert projection.atom_indices() == indices


# -------------------------------------------------------- residue fallback


def test_without_a_topology_the_projection_is_residue_level(snapshot, mapping):
    view = build_structure_view(snapshot, detail="full")
    resolver = SelectionResolver(mapping)
    resolved = resolver.resolve(SelectionSpec(semantic="ions"))

    projection = project_selection(resolved, view, mapping, topology=None)

    assert projection.granularity == "residue"
    assert not projection.exact
    assert any(
        d.code == "PROJECTION.RESIDUE_GRANULARITY" for d in projection.diagnostics
    )


def test_the_fallback_says_it_may_over_light(snapshot, mapping):
    """It must not quietly pretend to atom accuracy."""
    view = build_structure_view(snapshot, detail="full")
    resolved = SelectionResolver(mapping).resolve(
        SelectionSpec(semantic="solute_heavy_atoms")
    )
    projection = project_selection(resolved, view, mapping, topology=None)

    warning = next(
        d for d in projection.diagnostics if d.code == "PROJECTION.RESIDUE_GRANULARITY"
    )
    assert "&!@H=" in warning.detail


def test_a_selection_with_no_mask_is_an_error(snapshot, mapping):
    from titan.protocol.selection import ResolvedSelection

    view = build_structure_view(snapshot, detail="full")
    projection = project_selection(
        ResolvedSelection(semantic="broken", tool_mask=""), view, mapping, None
    )
    assert any(d.code == "PROJECTION.NO_MASK" and d.blocking for d in projection.diagnostics)


# ----------------------------------------------------- with a real topology

pytestmark_toolkit = pytest.mark.toolkit


@pytest.fixture
def built_system(installation, tmp_path, fixtures):
    """A real solvated system, so masks can be applied by ParmedMask."""
    import asyncio
    import shutil

    from titan.application import BuildSystemService
    from titan.domain.system import (
        ForceFieldSelection,
        IonizationSpec,
        SolvationSpec,
        SystemRecipe,
    )
    from titan.tleap import BuildInputs

    (tmp_path / "inputs").mkdir()
    shutil.copy2(fixtures / "charged_peptide.pdb", tmp_path / "inputs" / "p.pdb")

    recipe = SystemRecipe(
        structure_revision_id="s",
        force_fields=ForceFieldSelection(
            protein="leaprc.protein.ff19SB",
            water="leaprc.water.opc",
            small_molecule=None,
        ),
        solvation=SolvationSpec(clearance_angstrom=8.0),
        ionization=IonizationSpec(),
    )
    build = asyncio.run(
        BuildSystemService(installation, tmp_path).build(
            recipe, BuildInputs(structure_pdb="inputs/p.pdb"), build_id="b"
        )
    )
    assert build.succeeded
    return tmp_path / "builds" / "b" / "system.prmtop"


@pytest.fixture
def topology_mapping(built_system) -> PreparationMapping:
    import parmed

    structure = parmed.load_file(str(built_system))
    mapping = PreparationMapping(source=built_system)
    for index, residue in enumerate(structure.residues, start=1):
        mapping.entries.append(
            ResidueMappingEntry(
                original_chain="A",
                original_resseq=index,
                original_resname=residue.name,
                prepared_chain="A",
                prepared_resseq=index,
                prepared_resname=residue.name,
                tleap_index=index,
            )
        )
    return mapping


@pytest.fixture
def topology_view(built_system):
    """A scene built from the topology's own coordinates."""
    from titan.presentation.scene import (
        AtomView,
        ResidueView,
        StructureView,
    )
    from titan.structure.identity import ResidueUID

    import parmed

    structure = parmed.load_file(str(built_system))
    view = StructureView(label="original", detail="full")
    for index, residue in enumerate(structure.residues, start=1):
        uid = ResidueUID(chain="A", resseq=index)
        residue_id = f"1/A/{index}#1"
        atom_ids = []
        for atom in residue.atoms:
            atom_id = f"{residue_id}:{atom.name}"
            view.atoms.append(
                AtomView(
                    id=atom_id,
                    residue_id=residue_id,
                    name=atom.name,
                    element=atom.element_name or "C",
                    # This view *is* the topology, walked in its own order, so
                    # the drawn index and the file index coincide here. They do
                    # not in general — which is why the field is required.
                    topology_index=len(view.atoms),
                    x=atom.xx if hasattr(atom, "xx") else 0.0,
                    y=atom.xy if hasattr(atom, "xy") else 0.0,
                    z=atom.xz if hasattr(atom, "xz") else 0.0,
                )
            )
            atom_ids.append(atom_id)
        view.residues.append(
            ResidueView(
                id=residue_id,
                uid=uid,
                name=residue.name,
                chain="A",
                resseq=index,
                kind="amino_acid",
                label=f"{residue.name} A/{index}",
                atom_ids=atom_ids,
                atom_count=len(residue.atoms),
                is_polymer=True,
            )
        )
        view.atom_count_total += len(residue.atoms)
    return view


@pytest.mark.toolkit
@pytest.mark.slow
def test_a_heavy_atom_mask_lights_no_hydrogens(
    built_system, topology_mapping, topology_view
):
    """The criterion the whole module exists for."""
    resolver = SelectionResolver(topology_mapping, topology=built_system)
    resolved = resolver.resolve(SelectionSpec(semantic="protein_heavy_atoms"))
    projection = project_selection(
        resolved, topology_view, topology_mapping, built_system
    )

    assert projection.exact
    assert projection.granularity == "atom"
    assert projection.scene_atom_count == projection.topology_atom_count

    lit = {topology_view.atoms[i].element.upper() for i in projection.atom_indices()}
    assert "H" not in lit, lit


@pytest.mark.toolkit
@pytest.mark.slow
def test_the_projected_count_matches_toolmask(
    built_system, topology_mapping, topology_view
):
    """What the viewer shows is what ParmedMask says, not an approximation."""
    import parmed
    from parmed.amber import AmberMask as ParmedMask

    resolver = SelectionResolver(topology_mapping, topology=built_system)
    resolved = resolver.resolve(SelectionSpec(semantic="protein_heavy_atoms"))
    projection = project_selection(
        resolved, topology_view, topology_mapping, built_system
    )

    structure = parmed.load_file(str(built_system))
    expected = int(sum(ParmedMask(structure, resolved.tool_mask).Selection()))

    assert projection.topology_atom_count == expected
    assert projection.scene_atom_count == expected


@pytest.mark.toolkit
@pytest.mark.slow
def test_a_mismatch_the_detail_does_not_explain_is_blocking(
    built_system, topology_mapping, topology_view
):
    """Nearly the right selection is worse than none."""
    resolver = SelectionResolver(topology_mapping, topology=built_system)
    resolved = resolver.resolve(SelectionSpec(semantic="protein_heavy_atoms"))

    # Drop one atom from a residue that is otherwise fully present, which is
    # exactly the situation the level of detail cannot account for.
    victim = next(
        atom for atom in topology_view.atoms if not atom.element.upper() == "H"
    )
    topology_view.atoms = [a for a in topology_view.atoms if a.id != victim.id]

    projection = project_selection(
        resolved, topology_view, topology_mapping, built_system
    )
    assert not projection.exact
    assert any(
        d.code == "PROJECTION.SCENE_TOPOLOGY_MISMATCH" and d.severity == "critical"
        for d in projection.diagnostics
    )


@pytest.mark.toolkit
@pytest.mark.slow
def test_atoms_omitted_by_detail_are_reported_not_blocking(
    built_system, topology_mapping, topology_view
):
    """A reduced scene is expected to draw fewer atoms; that is not an error."""
    resolver = SelectionResolver(topology_mapping, topology=built_system)
    resolved = resolver.resolve(SelectionSpec(semantic="protein_heavy_atoms"))

    for residue in topology_view.residues:
        residue.truncated = True
    keep = {topology_view.residues[0].id}
    topology_view.atoms = [a for a in topology_view.atoms if a.residue_id in keep]

    projection = project_selection(
        resolved, topology_view, topology_mapping, built_system
    )
    assert not projection.blocking
    assert projection.omitted_by_detail > 0
    assert any(
        d.code == "PROJECTION.PARTIAL_AT_THIS_DETAIL" for d in projection.diagnostics
    )
    assert (
        projection.scene_atom_count + projection.omitted_by_detail
        == projection.topology_atom_count
    )
