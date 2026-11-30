"""The local environment: what is near one atom, and what the scene can show.

The recurring trap in this project appears here in its newest form. A neighbour
list built from the atoms currently *drawn* answers a smaller question than the
one the user asked, and answers it without saying so. Every test that counts
things here checks the scientific count and the drawn count separately.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.structure.identity import ResidueUID
from titan.structure.lineage import AtomLineage, EntityLineage, LineageIndex
from titan.trajectory.environment import (
    MAX_RADIUS_ANGSTROM,
    find_local_environment,
)
from titan.trajectory.imaging import UnitCell

ORTHO = UnitCell(lengths=(34.0, 38.8, 26.6), angles=(90.0, 90.0, 90.0))
OCTAHEDRON = UnitCell(lengths=(40.2848151,) * 3, angles=(109.471219,) * 3)


def brute_force_neighbours(cell, coordinates, centre_index, radius, reach=2):
    """The definition, computed slowly, over every replica."""
    points = np.asarray(coordinates, dtype="f8")
    centre = points[centre_index]
    offsets = np.array(
        [
            (i, j, k)
            for i in range(-reach, reach + 1)
            for j in range(-reach, reach + 1)
            for k in range(-reach, reach + 1)
        ],
        dtype="f8",
    )
    found = []
    for index, point in enumerate(points):
        if index == centre_index:
            continue
        candidates = (point - centre) - offsets @ cell.vectors
        if np.linalg.norm(candidates, axis=1).min() <= radius:
            found.append(index)
    return set(found)


def lineage_for(entries, *, drawn=None):
    """Build a lineage by hand: (topology_index, resname, tleap_index, name, chain)."""
    index = LineageIndex(topology_atom_count=len(entries))
    residues: dict[int, EntityLineage] = {}
    for topology_index, resname, tleap_index, atom_name, chain in entries:
        if tleap_index not in residues:
            residues[tleap_index] = EntityLineage(
                original=ResidueUID(chain=chain, resseq=700 + tleap_index),
                prepared=ResidueUID(chain=chain, resseq=700 + tleap_index),
                residue_name=resname,
                tleap_index=tleap_index,
                topology_residue_index=tleap_index - 1,
                scene_residue_id=f"1/{chain}/{700 + tleap_index}#1",
            )
            index.residues.append(residues[tleap_index])
        index.atoms.append(
            AtomLineage(
                topology_atom_index=topology_index,
                atom_name=atom_name,
                residue=residues[tleap_index],
                scene_atom_index=(
                    topology_index
                    if drawn is None or topology_index in drawn
                    else None
                ),
            )
        )
    return index


# --------------------------------------------------------- radius contract


def test_the_radius_must_carry_a_unit():
    coordinates = np.zeros((4, 3))
    environment = find_local_environment(coordinates, 0, radius="6", cell=None)
    assert any(d.code == "ENVIRONMENT.BAD_RADIUS" for d in environment.diagnostics)
    assert environment.blocking


def test_a_radius_in_nanometres_is_understood():
    coordinates = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [9.0, 0.0, 0.0]])
    environment = find_local_environment(coordinates, 0, radius="0.6 nm", cell=None)
    assert environment.radius_angstrom == pytest.approx(6.0)
    assert environment.selected_count == 1


def test_an_unbounded_radius_is_refused():
    coordinates = np.zeros((4, 3))
    environment = find_local_environment(
        coordinates, 0, radius=f"{MAX_RADIUS_ANGSTROM + 1} Å", cell=None
    )
    assert any(
        d.code == "ENVIRONMENT.RADIUS_TOO_LARGE" for d in environment.diagnostics
    )


# ------------------------------------------------- searching the full frame


def test_neighbours_are_found_against_the_whole_topology_not_the_scene():
    """Criterion 5, and the count contract of criterion 17."""
    coordinates = np.array(
        [[0.0, 0.0, 0.0]] + [[float(i), 0.0, 0.0] for i in range(1, 9)]
    )
    entries = [(i, "WAT", i + 1, "O", "A") for i in range(9)]
    # Only three of the nine atoms are drawn.
    lineage = lineage_for(entries, drawn={0, 1, 2})

    environment = find_local_environment(
        coordinates, 0, radius="6 Å", cell=None, lineage=lineage
    )

    assert environment.selected_count == 6, "atoms at 1..6 A"
    assert environment.drawn_count == 2, "only 1 A and 2 A are drawn"
    assert environment.omitted_count == 4
    assert environment.drawn_count + environment.omitted_count == (
        environment.selected_count
    )
    assert any(
        d.code == "ENVIRONMENT.NEIGHBOURS_NOT_DRAWN" for d in environment.diagnostics
    )


def test_reduced_detail_never_shrinks_the_scientific_answer():
    """Criterion 19. Absence from the picture is not absence from the system."""
    coordinates = np.array(
        [[0.0, 0.0, 0.0]] + [[float(i), 0.0, 0.0] for i in range(1, 9)]
    )
    entries = [(i, "WAT", i + 1, "O", "A") for i in range(9)]

    full = find_local_environment(
        coordinates, 0, radius="6 Å", cell=None, lineage=lineage_for(entries)
    )
    trace = find_local_environment(
        coordinates, 0, radius="6 Å", cell=None,
        lineage=lineage_for(entries, drawn={0, 1}),
    )

    assert full.selected_count == trace.selected_count == 6
    assert [h.topology_atom_index for h in full.hits] == [
        h.topology_atom_index for h in trace.hits
    ], "criterion 6: the same topology indices at every level of detail"
    assert full.drawn_count == 6 and trace.drawn_count == 1
    assert full.omitted_count == 0 and trace.omitted_count == 5


def test_the_centre_policy_is_explicit():
    coordinates = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    excluded = find_local_environment(
        coordinates, 0, radius="6 Å", cell=None, centre_policy="exclude_centre"
    )
    included = find_local_environment(
        coordinates, 0, radius="6 Å", cell=None, centre_policy="include_centre"
    )
    assert excluded.selected_count == 1
    assert included.selected_count == 2
    assert included.hits[0].topology_atom_index == 0
    assert included.hits[0].distance_angstrom == pytest.approx(0.0)


def test_the_order_is_deterministic():
    rng = np.random.default_rng(2)
    coordinates = np.vstack([[0.0, 0.0, 0.0], rng.uniform(-5, 5, (60, 3))])

    first = find_local_environment(coordinates, 0, radius="6 Å", cell=None)
    second = find_local_environment(coordinates, 0, radius="6 Å", cell=None)

    order = [h.topology_atom_index for h in first.hits]
    assert order == [h.topology_atom_index for h in second.hits]
    distances = [h.distance_angstrom for h in first.hits]
    assert distances == sorted(distances), "nearest first"


# ------------------------------------------------------- periodic images


def test_neighbours_across_a_boundary_are_found_and_carry_their_replica():
    """Criterion 12 and 16: the replica is reported so the viewer can draw it."""
    coordinates = np.array([[33.0, 5.0, 5.0], [1.0, 5.0, 5.0]])

    environment = find_local_environment(coordinates, 0, radius="6 Å", cell=ORTHO)

    assert environment.selected_count == 1
    hit = environment.hits[0]
    assert hit.distance_angstrom == pytest.approx(2.0, abs=1e-9)
    assert hit.lattice_shift == (1, 0, 0)
    assert hit.wrapped
    # The displacement places it 2 A along +x from the centre, not 32 A back.
    assert hit.displacement_imaged[0] == pytest.approx(2.0, abs=1e-9)
    assert any(
        d.code == "ENVIRONMENT.NEIGHBOURS_ACROSS_BOUNDARY"
        for d in environment.diagnostics
    )


def test_without_imaging_the_same_pair_is_missed():
    coordinates = np.array([[33.0, 5.0, 5.0], [1.0, 5.0, 5.0]])
    environment = find_local_environment(coordinates, 0, radius="6 Å", cell=None)
    assert environment.selected_count == 0
    assert any(
        d.code == "ENVIRONMENT.NO_PERIODIC_CORRECTION"
        for d in environment.diagnostics
    )


def test_the_octahedral_search_matches_brute_force():
    """Criteria 10 and 11 on the shape PfPK2 uses."""
    rng = np.random.default_rng(21)
    coordinates = rng.uniform(-45, 45, (600, 3))
    coordinates[0] = np.array([2.0, 3.0, 1.0])

    environment = find_local_environment(
        coordinates, 0, radius="9 Å", cell=OCTAHEDRON
    )
    expected = brute_force_neighbours(OCTAHEDRON, coordinates, 0, 9.0)

    assert {h.topology_atom_index for h in environment.hits} == expected
    assert environment.selected_count == len(expected)


def test_the_orthorhombic_search_matches_the_analytic_answer():
    """Criterion 9: for a rectangular box the answer is per-axis wrapping."""
    rng = np.random.default_rng(5)
    coordinates = rng.uniform(-40, 70, (500, 3))
    coordinates[0] = np.array([1.0, 1.0, 1.0])

    environment = find_local_environment(coordinates, 0, radius="8 Å", cell=ORTHO)

    lengths = np.asarray(ORTHO.lengths)
    delta = coordinates - coordinates[0]
    analytic = delta - np.round(delta / lengths) * lengths
    inside = set(np.nonzero(np.linalg.norm(analytic, axis=1) <= 8.0)[0]) - {0}

    assert {h.topology_atom_index for h in environment.hits} == inside


# ------------------------------------ a mixed shell, and the four ions


def test_a_shell_containing_polymer_ligand_ion_and_solvent():
    coordinates = np.array(
        [
            [0.0, 0.0, 0.0],    # centre: a ligand atom
            [2.0, 0.0, 0.0],    # polymer
            [0.0, 3.0, 0.0],    # ion
            [0.0, 0.0, 4.0],    # water
            [5.0, 0.0, 0.0],    # ligand
            [20.0, 0.0, 0.0],   # far away
        ]
    )
    lineage = lineage_for(
        [
            (0, "ADP", 1, "PA", "A"),
            (1, "ALA", 2, "CA", "A"),
            (2, "K+", 3, "K+", "B"),
            (3, "WAT", 4, "O", "C"),
            (4, "PEP", 5, "C1", "A"),
            (5, "WAT", 6, "O", "C"),
        ]
    )

    environment = find_local_environment(
        coordinates, 0, radius="6 Å", cell=None, lineage=lineage
    )

    assert environment.selected_count == 4
    assert [h.category for h in environment.hits] == [
        "polymer", "ion", "water", "ligand"
    ]
    assert environment.centre_label.startswith("PA")


def test_four_ions_with_matching_pdb_numbers_stay_four_neighbours():
    """Criterion 7. The identifier the input file can express merges them."""
    coordinates = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0],
         [4.0, 0.0, 0.0], [5.0, 0.0, 0.0]]
    )
    index = LineageIndex(topology_atom_count=5)
    centre = EntityLineage(
        original=ResidueUID(chain="A", resseq=1),
        prepared=ResidueUID(chain="A", resseq=1),
        residue_name="ADP", tleap_index=1, topology_residue_index=0,
        scene_residue_id="1/A/1#1",
    )
    index.residues.append(centre)
    index.atoms.append(
        AtomLineage(
            topology_atom_index=0, atom_name="PA", residue=centre, scene_atom_index=0
        )
    )
    for position, chain in enumerate("ABCD"):
        # Same resseq 704 in four chains — one PDB identity, four topologies.
        residue = EntityLineage(
            original=ResidueUID(chain=chain, resseq=704),
            prepared=ResidueUID(chain=chain, resseq=683 + position * 687),
            residue_name="K+", tleap_index=2681 + position,
            topology_residue_index=2680 + position,
            scene_residue_id=f"1/{chain}/704#1",
        )
        index.residues.append(residue)
        index.atoms.append(
            AtomLineage(
                topology_atom_index=1 + position, atom_name="K+",
                residue=residue, scene_atom_index=1 + position,
            )
        )

    environment = find_local_environment(
        coordinates, 0, radius="6 Å", cell=None, lineage=index
    )

    assert environment.selected_count == 4
    assert [h.topology_atom_index for h in environment.hits] == [1, 2, 3, 4]
    assert len({h.topology_residue_index for h in environment.hits}) == 4
    # Every one of them is "K+ 704" in the file.
    assert {h.residue_name for h in environment.hits} == {"K+"}
    assert len({h.distance_angstrom for h in environment.hits}) == 4


def test_an_isolated_atom_reports_an_empty_shell_rather_than_nothing():
    coordinates = np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]])
    environment = find_local_environment(coordinates, 0, radius="6 Å", cell=None)

    assert environment.selected_count == 0
    assert environment.counts() == {
        "selected_by_topology": 0, "drawn_in_scene": 0, "omitted_by_detail_level": 0,
    }
    assert any(d.code == "ENVIRONMENT.EMPTY" for d in environment.diagnostics)
    assert not environment.blocking


def test_a_centre_outside_the_frame_is_critical():
    environment = find_local_environment(np.zeros((3, 3)), 99, radius="6 Å", cell=None)
    finding = next(
        d for d in environment.diagnostics
        if d.code == "ENVIRONMENT.CENTRE_OUT_OF_RANGE"
    )
    assert finding.severity == "critical"


def test_the_search_does_not_modify_the_frame():
    """The local environment is a question, not an edit."""
    coordinates = np.array([[33.0, 5.0, 5.0], [1.0, 5.0, 5.0]])
    original = coordinates.copy()

    find_local_environment(coordinates, 0, radius="6 Å", cell=ORTHO)

    assert np.array_equal(coordinates, original)


def test_the_aligned_displacement_is_the_rotated_minimum_image_vector():
    """Criterion 16: the viewer draws the neighbour where the maths put it."""
    coordinates = np.array([[33.0, 5.0, 5.0], [1.0, 5.0, 5.0]])
    environment = find_local_environment(coordinates, 0, radius="6 Å", cell=ORTHO)
    hit = environment.hits[0]

    angle = np.deg2rad(35.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0],
         [np.sin(angle), np.cos(angle), 0],
         [0, 0, 1]]
    )
    aligned = np.asarray(hit.aligned_displacement(rotation))

    assert np.allclose(aligned, rotation @ np.asarray(hit.displacement_imaged))
    assert np.linalg.norm(aligned) == pytest.approx(hit.distance_angstrom, abs=1e-9)


def test_changing_frames_re_runs_the_search_without_carrying_state():
    """A frame's environment must be reconstructible on its own.

    The slider seeks. If frame 900 needed frame 899 to have been computed, the
    answer would depend on how the user got there.
    """
    first = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [20.0, 0.0, 0.0]])
    second = np.array([[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [3.0, 0.0, 0.0]])

    a = find_local_environment(first, 0, radius="6 Å", cell=None, frame_index=0)
    b = find_local_environment(second, 0, radius="6 Å", cell=None, frame_index=1)
    a_again = find_local_environment(first, 0, radius="6 Å", cell=None, frame_index=0)

    assert [h.topology_atom_index for h in a.hits] == [1]
    assert [h.topology_atom_index for h in b.hits] == [2]
    # Recomputing frame 0 after frame 1 gives the same answer: no carried state.
    assert [h.topology_atom_index for h in a_again.hits] == [1]
    assert a_again.hits[0].distance_angstrom == a.hits[0].distance_angstrom
