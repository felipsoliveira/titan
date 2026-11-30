"""The canonical identity lineage.

One entity, five numberings. Every translation between them goes through here,
because doing it locally has produced a silent failure three times: merged
potassiums, disulfides against the wrong numbering, and 148 ligand atoms lost in
the restraint projection.
"""

from __future__ import annotations

import pytest

from titan.structure import build_lineage, identity_mapping, read_snapshot
from titan.structure.lineage import LineageIndex
from titan.structure.plan import PreparationMapping, ResidueMappingEntry


def mapping_with_renumbering() -> PreparationMapping:
    """Four K⁺ at residue 704 in four chains, renumbered to distinct values."""
    mapping = PreparationMapping(source="test.pdb")
    for index, chain in enumerate("ABCD"):
        mapping.entries.append(
            ResidueMappingEntry(
                original_chain=chain,
                original_resseq=704,
                original_resname="K",
                prepared_chain=chain,
                prepared_resseq=683 + index * 687,
                prepared_resname="K",
                tleap_index=2681 + index,
            )
        )
    return mapping


def test_the_five_identities_are_all_distinct():
    index = build_lineage(mapping_with_renumbering())
    lineage = index.by_original_key("1/A/704#1")

    assert lineage is not None
    assert lineage.original.resseq == 704
    assert lineage.prepared.resseq == 683
    assert lineage.tleap_index == 2681
    assert lineage.topology_residue_index == 2680
    assert lineage.renumbered


def test_four_ions_stay_four_entities():
    index = build_lineage(mapping_with_renumbering())
    entities = [index.by_original_key(f"1/{c}/704#1") for c in "ABCD"]

    assert all(e is not None for e in entities)
    assert len({e.tleap_index for e in entities}) == 4
    assert len({e.prepared.resseq for e in entities}) == 4
    # The identity the PDB can express is the same for all four — that is the
    # whole problem, and why the lineage exists.
    assert len({e.original.resseq for e in entities}) == 1


def test_lookup_by_every_numbering():
    index = build_lineage(mapping_with_renumbering())
    expected = index.by_original_key("1/C/704#1")

    assert index.by_tleap_index(2683) == expected
    assert index.by_prepared_key(expected.prepared_key) == expected


def test_the_scene_key_map_follows_the_view_label():
    """Choosing the wrong map is what lost 148 ligand atoms."""
    index = build_lineage(mapping_with_renumbering())
    lineage = index.by_original_key("1/A/704#1")

    assert index.by_scene_key(lineage.original_key, scene_label="original") == lineage
    assert index.by_scene_key(lineage.prepared_key, scene_label="prepared") == lineage
    # And the mismatched combination finds nothing rather than the wrong thing.
    assert index.by_scene_key(lineage.prepared_key, scene_label="original") is None


def test_an_unrenumbered_residue_reports_as_such():
    mapping = PreparationMapping(source="t.pdb")
    mapping.entries.append(
        ResidueMappingEntry(
            original_chain="A", original_resseq=10, original_resname="ALA",
            prepared_chain="A", prepared_resseq=10, prepared_resname="ALA",
            tleap_index=10,
        )
    )
    index = build_lineage(mapping)
    assert not index.by_tleap_index(10).renumbered
    assert not index.renumbered_residues


def test_identity_mapping_reads_the_chain_from_the_file(fixtures):
    """tleap's savePdb writes a blank chain; assuming 'A' matches nothing."""
    snapshot = read_snapshot(fixtures / "duplicate_ion_numbering.pdb")
    mapping = identity_mapping(snapshot)

    assert len(mapping.entries) == len(snapshot.residues)
    chains = {entry.original_chain for entry in mapping.entries}
    assert chains == set(snapshot.chain_order)
    assert [e.tleap_index for e in mapping.entries] == list(
        range(1, len(snapshot.residues) + 1)
    )


def test_an_empty_lineage_answers_nothing_rather_than_guessing():
    index = LineageIndex()
    assert index.by_tleap_index(1) is None
    assert index.atom_by_topology_index(0) is None
    assert index.summary()["residues"] == 0


# ------------------------------------------------------- with a topology


@pytest.mark.toolkit
@pytest.mark.slow
def test_atoms_are_anchored_on_the_topology_index(installation, tmp_path, fixtures):
    """The anchor everything dynamic uses."""
    import asyncio
    import shutil

    from titan.application import BuildSystemService
    from titan.domain.system import (
        ForceFieldSelection,
        IonizationSpec,
        SolvationSpec,
        SystemRecipe,
    )
    from titan.presentation import build_structure_view
    from titan.tleap import BuildInputs

    (tmp_path / "inputs").mkdir()
    shutil.copy2(fixtures / "charged_peptide.pdb", tmp_path / "inputs" / "p.pdb")
    build = asyncio.run(
        BuildSystemService(installation, tmp_path).build(
            SystemRecipe(
                structure_revision_id="s",
                force_fields=ForceFieldSelection(
                    protein="leaprc.protein.ff19SB",
                    water="leaprc.water.opc",
                    small_molecule=None,
                ),
                solvation=SolvationSpec(clearance_angstrom=6.0),
                ionization=IonizationSpec(),
            ),
            BuildInputs(structure_pdb="inputs/p.pdb"),
            build_id="b",
        )
    )
    assert build.succeeded

    workdir = tmp_path / "builds" / "b"
    snapshot = read_snapshot(workdir / "system.pdb")
    view = build_structure_view(snapshot, detail="full")
    index = build_lineage(
        identity_mapping(snapshot),
        topology=workdir / "system.prmtop",
        scene=view,
    )

    summary = index.summary()
    assert summary["atoms"] == index.topology_atom_count
    assert summary["drawn_atoms"] == len(view.atoms)

    # Round trip through the topology index, which is what a frame is indexed by.
    atom = index.atoms[100]
    assert index.atom_by_topology_index(atom.topology_atom_index) == atom
    assert index.atom_by_scene_index(atom.scene_atom_index) == atom

    found, missing = index.scene_indices_for_topology(
        [a.topology_atom_index for a in index.atoms[:50]]
    )
    assert not missing
    assert len(found) == 50
