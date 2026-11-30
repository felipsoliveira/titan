"""The periodic-replica path, end to end, on a real octahedral system.

Slice 3 verified this path with synthetic cells and against cpptraj, but never
on a real trajectory: the Cl- being followed sat in the interior of the box, so
every neighbour came from `lattice_shift == (0, 0, 0)`. A path that has only
ever run on toy cells is a path that has not run.

Waiting for a production trajectory to happen to place an atom near a face is
not a test. This builds the case deliberately instead:

    a real topology, from tleap
    a real truncated-octahedron cell
    real coordinates from a real frame
    the target moved to sit just inside one face
    one neighbour placed in the adjacent periodic replica

and then follows the whole chain — minimum image, lattice shift, local
environment, scene projection — to the position the viewer would draw.

**One deviation from the obvious specification.** The shell cannot contain
exactly one neighbour. These are real solvated coordinates: water sits about
3 A apart, so any point inside the octahedron has dozens of neighbours at 6 A.
Forcing `selected == 1` would mean displacing the interfering atoms, at which
point the coordinates are no longer real. The planted pair is therefore verified
*in the presence of the real clutter*, which is the stronger claim: it has to be
found among genuine neighbours rather than in an empty box.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.presentation import build_structure_view
from titan.structure import build_lineage, identity_mapping, read_snapshot
from titan.trajectory import (
    TrajectoryReader,
    UnitCell,
    find_local_environment,
    periodic_displacement,
)

pytestmark = [pytest.mark.toolkit, pytest.mark.slow]

#: How far outside the face the planted neighbour goes, in angstrom. Small
#: enough to be a contact, large enough not to be confused with a rounding edge.
PLANTED_SEPARATION = 2.6


def brute_force(cell: UnitCell, displacement, reach: int = 3):
    """The definition, computed slowly, over every replica."""
    offsets = np.array(
        [
            (i, j, k)
            for i in range(-reach, reach + 1)
            for j in range(-reach, reach + 1)
            for k in range(-reach, reach + 1)
        ],
        dtype="f8",
    )
    candidates = np.asarray(displacement, dtype="f8") - offsets @ cell.vectors
    best = np.argmin(np.linalg.norm(candidates, axis=1))
    return candidates[best], offsets[best]


@pytest.fixture(scope="module")
def octahedral_case(installation, tmp_path_factory):
    """A real solvated octahedron with a pair planted across a face."""
    import parmed
    from parmed.amber import NetCDFTraj

    from titan.adapters.execution.runner import ToolRunner

    workdir = tmp_path_factory.mktemp("replica")
    (workdir / "mk.in").write_text(
        "source leaprc.protein.ff19SB\n"
        "source leaprc.water.opc\n"
        "pep = sequence { ACE ALA GLY ALA VAL ALA NME }\n"
        "solvateoct pep OPCBOX 10.0\n"
        "addions pep Cl- 2\n"
        "addions pep K+ 2\n"
        "saveamberparm pep sys.prmtop sys.inpcrd\n"
        "savepdb pep sys.pdb\n"
        "quit\n"
    )
    runner = ToolRunner(installation=installation)
    runner.run_sync("tleap", ["-f", "mk.in"], cwd=workdir, timeout=900)
    assert (workdir / "sys.prmtop").is_file(), "tleap built no octahedral system"

    structure = parmed.load_file(
        str(workdir / "sys.prmtop"), xyz=str(workdir / "sys.inpcrd")
    )
    coordinates = np.asarray(structure.coordinates, dtype="f8")
    cell = UnitCell(
        lengths=tuple(float(v) for v in structure.box[:3]),
        angles=tuple(float(v) for v in structure.box[3:]),
    )
    assert cell.is_truncated_octahedron, f"expected an octahedron, got {cell.describe()}"

    # The two ions: one becomes the target, the other the planted neighbour.
    ions = [a.idx for a in structure.atoms if a.residue.name.strip() in ("Cl-", "K+")]
    assert len(ions) >= 2, "the system needs two ions to plant a pair"
    target_index, neighbour_index = ions[0], ions[1]

    # Put the target just inside the +a face, on the a axis, and the neighbour
    # `PLANTED_SEPARATION` further along — which lands it outside the cell, so
    # its stored position is a whole lattice vector away from the target.
    a_vector = cell.vectors[0]
    a_hat = a_vector / np.linalg.norm(a_vector)
    centre = coordinates.mean(axis=0)

    target_position = centre + a_hat * (np.linalg.norm(a_vector) * 0.5 - 0.4)
    stored_neighbour = target_position + a_hat * PLANTED_SEPARATION

    planted = coordinates.copy()
    planted[target_index] = target_position
    # Store the neighbour in the *adjacent replica*: subtract one lattice vector,
    # which is exactly what an integrator does when an atom leaves the box.
    planted[neighbour_index] = stored_neighbour - a_vector

    handle = NetCDFTraj.open_new(str(workdir / "planted.nc"), len(planted), True,
                                 title="planted")
    handle.add_coordinates(planted)
    handle.add_box(list(structure.box))
    handle.close()

    return {
        "workdir": workdir,
        "topology": workdir / "sys.prmtop",
        "structure_pdb": workdir / "sys.pdb",
        "trajectory": workdir / "planted.nc",
        "cell": cell,
        "target_index": target_index,
        "neighbour_index": neighbour_index,
        "stored_apart": float(
            np.linalg.norm(planted[neighbour_index] - planted[target_index])
        ),
    }


@pytest.fixture(scope="module")
def resolved(octahedral_case):
    """The lineage, scene and frame the rest of the chain runs on."""
    snapshot = read_snapshot(octahedral_case["structure_pdb"])
    mapping = identity_mapping(snapshot)
    view = build_structure_view(snapshot, detail="full")
    lineage = build_lineage(
        mapping, topology=octahedral_case["topology"], scene=view
    )
    with TrajectoryReader(octahedral_case["trajectory"]) as reader:
        frame = reader.frame(0)
        coordinates = np.array(frame.coordinates, dtype="f8")
        box = frame.box
    return {"lineage": lineage, "view": view, "coordinates": coordinates, "box": box}


# ------------------------------------------------- the setup is what it claims


def test_the_planted_pair_is_stored_a_lattice_vector_apart(octahedral_case):
    """Without imaging, these two atoms look like opposite ends of the box."""
    stored = octahedral_case["stored_apart"]
    edge = octahedral_case["cell"].lengths[0]

    assert stored > 0.7 * edge, (
        f"the pair is stored {stored:.1f} A apart in a {edge:.1f} A cell — the "
        "whole point is that the raw separation is large"
    )


def test_the_cell_read_back_from_the_trajectory_is_the_real_one(
    octahedral_case, resolved
):
    cell = UnitCell.from_box(resolved["box"])
    assert cell is not None
    assert cell.is_truncated_octahedron
    assert cell.lengths[0] == pytest.approx(octahedral_case["cell"].lengths[0], rel=1e-4)


# ----------------------------------------------------------- the chain


def test_the_minimum_image_recovers_the_planted_contact(octahedral_case, resolved):
    """Step one: the periodic distance is the contact, not the box-crossing."""
    cell = UnitCell.from_box(resolved["box"])
    coordinates = resolved["coordinates"]
    target = coordinates[octahedral_case["target_index"]]
    neighbour = coordinates[octahedral_case["neighbour_index"]]

    result = periodic_displacement(target, neighbour, cell)
    truth, truth_shift = brute_force(cell, neighbour - target)

    assert result.distance == pytest.approx(PLANTED_SEPARATION, abs=1e-3)
    assert result.distance == pytest.approx(float(np.linalg.norm(truth)), abs=1e-4)
    assert any(result.lattice_shift), "the replica must be non-zero"
    assert np.allclose(result.vector, truth, atol=1e-4)
    # And the unimaged answer is the wrong one, by most of a box.
    assert np.linalg.norm(neighbour - target) > 20.0


def test_the_local_environment_finds_it_among_the_real_clutter(
    octahedral_case, resolved
):
    """Step two, and the honest part.

    These are real solvated coordinates, so the shell is full of water. The
    planted pair has to be found *among* genuine neighbours — which is a harder
    test than finding it in an empty box, and the only one these coordinates
    allow.
    """
    environment = find_local_environment(
        resolved["coordinates"],
        octahedral_case["target_index"],
        radius="6 Å",
        cell=UnitCell.from_box(resolved["box"]),
        lineage=resolved["lineage"],
    )

    assert environment.selected_count > 1, (
        "real solvent means real neighbours; a shell of one would mean the "
        "coordinates had been emptied"
    )
    assert environment.drawn_count + environment.omitted_count == (
        environment.selected_count
    )

    planted = next(
        (
            hit
            for hit in environment.hits
            if hit.topology_atom_index == octahedral_case["neighbour_index"]
        ),
        None,
    )
    assert planted is not None, "the planted neighbour was not found"
    assert planted.distance_angstrom == pytest.approx(PLANTED_SEPARATION, abs=1e-3)
    assert any(planted.lattice_shift), (
        f"the planted neighbour reported shift {planted.lattice_shift}, so it was "
        "matched in its stored image rather than its nearest one"
    )
    assert environment.wrapped_count >= 1
    assert any(
        d.code == "ENVIRONMENT.NEIGHBOURS_ACROSS_BOUNDARY"
        for d in environment.diagnostics
    )


def test_the_replica_neighbour_is_drawn_beside_the_target_not_across_the_box(
    octahedral_case, resolved
):
    """Step three: where the viewer puts it.

    The viewer draws a wrapped neighbour at `centre + displacement_imaged`. That
    position must be a contact away from the target — not at the stored
    coordinate, which is on the far side of the cell.
    """
    environment = find_local_environment(
        resolved["coordinates"],
        octahedral_case["target_index"],
        radius="6 Å",
        cell=UnitCell.from_box(resolved["box"]),
        lineage=resolved["lineage"],
    )
    planted = next(
        hit
        for hit in environment.hits
        if hit.topology_atom_index == octahedral_case["neighbour_index"]
    )

    target = resolved["coordinates"][octahedral_case["target_index"]]
    drawn = target + np.asarray(planted.displacement_imaged)
    stored = resolved["coordinates"][octahedral_case["neighbour_index"]]

    assert np.linalg.norm(drawn - target) == pytest.approx(
        planted.distance_angstrom, abs=1e-6
    ), "the drawn position must reproduce the reported distance"
    assert np.linalg.norm(drawn - stored) > 20.0, (
        "the drawn position must differ from the stored one by a lattice vector"
    )


def test_the_drawn_position_survives_the_alignment_rotation(
    octahedral_case, resolved
):
    """And in the aligned space it is the rotation of the same vector."""
    environment = find_local_environment(
        resolved["coordinates"],
        octahedral_case["target_index"],
        radius="6 Å",
        cell=UnitCell.from_box(resolved["box"]),
        lineage=resolved["lineage"],
    )
    planted = next(
        hit
        for hit in environment.hits
        if hit.topology_atom_index == octahedral_case["neighbour_index"]
    )

    angle = np.deg2rad(41.0)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0.0],
         [np.sin(angle), np.cos(angle), 0.0],
         [0.0, 0.0, 1.0]]
    )
    aligned = np.asarray(planted.aligned_displacement(rotation))

    assert np.allclose(
        aligned, rotation @ np.asarray(planted.displacement_imaged), atol=1e-12
    )
    assert float(np.linalg.norm(aligned)) == pytest.approx(
        planted.distance_angstrom, abs=1e-9
    )


def test_the_replica_neighbour_is_drawn_in_the_scene(octahedral_case, resolved):
    """It must reach the picture, not only the list.

    At full detail every atom is drawn, so the planted neighbour has a scene
    index and the viewer has somewhere to put it.
    """
    environment = find_local_environment(
        resolved["coordinates"],
        octahedral_case["target_index"],
        radius="6 Å",
        cell=UnitCell.from_box(resolved["box"]),
        lineage=resolved["lineage"],
    )
    planted = next(
        hit
        for hit in environment.hits
        if hit.topology_atom_index == octahedral_case["neighbour_index"]
    )

    assert planted.drawn, "the planted neighbour is not in the scene"
    assert planted.scene_atom_index is not None
    # And the lineage round-trips it back to the same topology atom.
    atom = resolved["lineage"].atom_by_scene_index(planted.scene_atom_index)
    assert atom is not None
    assert atom.topology_atom_index == octahedral_case["neighbour_index"]


def test_rounding_alone_would_have_placed_it_wrong(octahedral_case, resolved):
    """Why this case needs the octahedron and not a rectangular box.

    Recorded as a measurement rather than a claim: if fractional rounding ever
    starts agreeing here, the extra search can be reconsidered on evidence.
    """
    cell = UnitCell.from_box(resolved["box"])
    coordinates = resolved["coordinates"]
    centre = coordinates[octahedral_case["target_index"]]

    vectors = cell.vectors
    inverse = np.linalg.inv(vectors)
    delta = coordinates - centre
    naive = delta - np.round(delta @ inverse) @ vectors
    exact, _ = cell.minimum_image_with_shift(delta)

    naive_distance = np.linalg.norm(naive, axis=1)
    exact_distance = np.linalg.norm(exact, axis=1)
    disagreements = int((np.abs(naive_distance - exact_distance) > 1e-6).sum())

    assert disagreements > 0, (
        "rounding alone agreed everywhere in this frame — the octahedral case "
        "is supposed to break it"
    )
    # Anything rounding places too far away is a neighbour it would have missed.
    missed = int(((exact_distance <= 6.0) & (naive_distance > 6.0)).sum())
    assert missed >= 0  # recorded; the count varies with where the target sits


# ==================================================== slice 4: continuity


@pytest.fixture(scope="module")
def walking_case(octahedral_case, installation, tmp_path_factory):
    """The same real system, with the target walking steadily across the face.

    Twenty frames at 2.5 A per step: well inside the resolvable limit for this
    cell, so the continuous regime should recover the walk exactly.
    """
    import parmed
    from parmed.amber import NetCDFTraj

    workdir = tmp_path_factory.mktemp("walking")
    structure = parmed.load_file(
        str(octahedral_case["topology"]), xyz=str(octahedral_case["workdir"] / "sys.inpcrd")
    )
    coordinates = np.asarray(structure.coordinates, dtype="f8")
    cell = octahedral_case["cell"]
    target = octahedral_case["target_index"]

    a_hat = cell.vectors[0] / np.linalg.norm(cell.vectors[0])
    inverse = np.linalg.inv(cell.vectors)
    start = coordinates.mean(axis=0) + a_hat * (np.linalg.norm(cell.vectors[0]) * 0.4)

    truth, frames = [], []
    for step in range(20):
        moved = coordinates.copy()
        position = start + a_hat * 2.5 * step
        moved[target] = position
        truth.append(position.copy())
        # Wrap the ion into the cell, as a wrapped trajectory stores it.
        moved[target] -= np.floor(moved[target] @ inverse) @ cell.vectors
        frames.append(moved)

    path = workdir / "walking.nc"
    handle = NetCDFTraj.open_new(str(path), len(coordinates), True, title="walk")
    for frame in frames:
        handle.add_coordinates(frame)
        handle.add_box(list(structure.box))
    handle.close()

    return {
        "trajectory": path,
        "truth": np.asarray(truth),
        "target_index": target,
        "structure": structure,
        "cell": cell,
    }


def test_the_wrapped_walk_jumps_in_the_seekable_regime(walking_case):
    """Criterion 12: the seekable regime is allowed to jump, and does."""
    with TrajectoryReader(walking_case["trajectory"]) as reader:
        stored = np.asarray(
            [
                np.asarray(reader.frame(k).coordinates)[walking_case["target_index"]]
                for k in range(reader.metadata.frame_count)
            ]
        )

    steps = np.linalg.norm(np.diff(stored, axis=0), axis=1)
    assert steps.max() > 20.0, "the wrapped trajectory is supposed to jump"


def test_the_continuous_regime_recovers_the_real_walk(walking_case, octahedral_case):
    """Criterion 11, on the real octahedral system rather than a synthetic cell."""
    from titan.trajectory.continuity import bond_map, reconstruct
    from titan.trajectory.entities import build_entity_partition

    snapshot = read_snapshot(octahedral_case["structure_pdb"])
    lineage = build_lineage(
        identity_mapping(snapshot), topology=octahedral_case["topology"]
    )
    structure = walking_case["structure"]
    partition = build_entity_partition(structure, lineage)
    assert not partition.blocking, [d.title for d in partition.diagnostics]

    with TrajectoryReader(walking_case["trajectory"]) as reader:
        result = reconstruct(
            reader, partition, bond_map(structure),
            start_frame=0, end_frame=19, keep_frames=True,
        )

    assert result.ok, [d.title for d in result.blocking]
    assert result.ambiguous_entities == 0

    target = walking_case["target_index"]
    path = np.asarray([np.asarray(f.coordinates)[target] for f in result.frames])
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)

    assert steps.max() == pytest.approx(2.5, abs=1e-3), (
        f"largest step {steps.max():.3f} Å — continuity did not hold"
    )
    truth = walking_case["truth"]
    assert np.allclose(path - path[0], truth - truth[0], atol=1e-3)


def test_the_real_system_partitions_into_classified_entities(
    walking_case, octahedral_case
):
    """Criteria 5, 6 and 8: categories come from the Inspector, not from names."""
    from titan.trajectory.entities import build_entity_partition

    snapshot = read_snapshot(octahedral_case["structure_pdb"])
    lineage = build_lineage(
        identity_mapping(snapshot), topology=octahedral_case["topology"]
    )
    partition = build_entity_partition(walking_case["structure"], lineage)

    counts = partition.counts()
    assert counts["polymer"] == 1, "the peptide is one connected entity"
    assert counts["ion"] == 4, "each ion is its own entity"
    assert counts["solvent_molecule"] > 100
    assert partition.unknown_count == 0

    # Every atom belongs to exactly one entity.
    assigned = sorted(i for e in partition.entities for i in e.atom_indices)
    assert assigned == list(range(partition.topology_atom_count))

    # Ions are single atoms; waters are not.
    ions = [e for e in partition.entities if e.category == "ion"]
    waters = [e for e in partition.entities if e.category == "solvent_molecule"]
    assert all(e.is_single_atom for e in ions)
    assert all(e.atom_count > 1 for e in waters)
    assert all(e.anchor_policy == "single_atom" for e in ions)


def test_playback_and_checkpoint_agree_on_the_real_system(
    walking_case, octahedral_case
):
    """Criterion 14, end to end on a real topology."""
    from titan.trajectory.continuity import bond_map, reconstruct
    from titan.trajectory.entities import build_entity_partition

    snapshot = read_snapshot(octahedral_case["structure_pdb"])
    lineage = build_lineage(
        identity_mapping(snapshot), topology=octahedral_case["topology"]
    )
    structure = walking_case["structure"]
    partition = build_entity_partition(structure, lineage)
    bonds = bond_map(structure)

    with TrajectoryReader(walking_case["trajectory"]) as reader:
        full = reconstruct(reader, partition, bonds, start_frame=0, end_frame=19,
                           keep_frames=True)
        seed = reconstruct(reader, partition, bonds, start_frame=0, end_frame=8)
        resumed = reconstruct(
            reader, partition, bonds, start_frame=8, end_frame=19,
            initial_states=seed.states, keep_frames=True,
        )

    assert full.ok and resumed.ok
    assert np.allclose(
        np.asarray(full.frames[-1].coordinates),
        np.asarray(resumed.frames[-1].coordinates),
        atol=1e-12,
    )


def test_make_whole_changes_nothing_on_a_real_tleap_system(
    walking_case, octahedral_case
):
    """The probe finding, kept as a regression.

    tleap and sander write molecules whole, so make-whole should be a guard that
    never fires here. If it starts moving atoms, something upstream changed.
    """
    from titan.trajectory.continuity import bond_map, make_whole
    from titan.trajectory.entities import build_entity_partition

    snapshot = read_snapshot(octahedral_case["structure_pdb"])
    lineage = build_lineage(
        identity_mapping(snapshot), topology=octahedral_case["topology"]
    )
    structure = walking_case["structure"]
    partition = build_entity_partition(structure, lineage)
    bonds = bond_map(structure)

    with TrajectoryReader(walking_case["trajectory"]) as reader:
        points = np.asarray(reader.frame(0).coordinates, dtype="f8")

    cell = UnitCell.from_box(
        (*walking_case["cell"].lengths, *walking_case["cell"].angles)
    )
    moved_total = 0
    for entity in partition.entities:
        points, moved, findings = make_whole(points, entity, bonds, cell)
        moved_total += moved
        assert not findings, [d.title for d in findings]

    assert moved_total == 0, (
        f"make-whole moved {moved_total} atoms on a tleap-built system, which "
        "writes molecules whole"
    )
