"""Following a target: identity, imaging, alignment and the three modes.

The trajectories here are written by hand so the right answer is known exactly.
A simulation is a bad test of an alignment: nothing in it is a pure rotation, so
"it looks aligned" is the strongest claim available. A frame built by applying a
known matrix to a known structure gives a number to assert.
"""

from __future__ import annotations

import numpy as np
import pytest

from titan.structure.identity import ResidueUID
from titan.structure.lineage import AtomLineage, EntityLineage, LineageIndex
from titan.trajectory import (
    AlignmentSelection,
    FollowTarget,
    TrajectoryReader,
    build_follow_plan,
    resolve_target_atom,
    resolve_target_from_scene,
    resolve_target_residue,
    transform_payload,
)

BOX = (34.0, 38.8, 26.6, 90.0, 90.0, 90.0)

#: 12 backbone-ish atoms to fit on, then 4 ions to follow.
FIT_ATOMS = list(range(12))
ION_ATOMS = [12, 13, 14, 15]


def rotation_matrix(axis: str, degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def base_structure() -> np.ndarray:
    """Twelve scattered atoms plus four ions at distinct places."""
    rng = np.random.default_rng(4242)
    body = rng.normal(scale=6.0, size=(12, 3)) + np.array([17.0, 19.0, 13.0])
    ions = np.array(
        [[5.0, 5.0, 5.0], [25.0, 8.0, 12.0], [12.0, 30.0, 7.0], [28.0, 25.0, 20.0]]
    )
    return np.vstack([body, ions])


def write_trajectory(path, frames, *, box=BOX) -> None:
    """A real NetCDF file, because the reader is what is under test."""
    from parmed.amber import NetCDFTraj

    handle = NetCDFTraj.open_new(
        str(path), frames[0].shape[0], box is not None, title="synthetic"
    )
    for frame in frames:
        handle.add_coordinates(np.asarray(frame, dtype="f8"))
        if box is not None:
            handle.add_box(list(box))
    handle.close()


def synthetic_lineage(*, drawn: set[int] | None = None) -> LineageIndex:
    """A lineage built by hand, with the four-ion trap reproduced.

    The four ions all carry PDB residue 704 — the identifier the input file can
    express — and four different topology indices. Anything that keys on the PDB
    numbering merges them; only `topology_atom_index` keeps them apart.
    """
    drawn = drawn if drawn is not None else set(range(16))
    index = LineageIndex(topology_atom_count=16)

    body = EntityLineage(
        original=ResidueUID(chain="A", resseq=1),
        prepared=ResidueUID(chain="A", resseq=1),
        residue_name="ALA",
        tleap_index=1,
        topology_residue_index=0,
        topology_atom_range=(0, 11),
        scene_residue_id="1/A/1#1",
    )
    index.residues.append(body)

    for position, atom_index in enumerate(FIT_ATOMS):
        index.atoms.append(
            AtomLineage(
                topology_atom_index=atom_index,
                atom_name=["N", "CA", "C", "O"][position % 4],
                element="C",
                residue=body,
                scene_atom_index=atom_index if atom_index in drawn else None,
            )
        )

    # Four potassiums: same resseq, four chains, four unit indices.
    for position, atom_index in enumerate(ION_ATOMS):
        chain = "ABCD"[position]
        residue = EntityLineage(
            original=ResidueUID(chain=chain, resseq=704),
            prepared=ResidueUID(chain=chain, resseq=683 + position * 687),
            residue_name="K+",
            tleap_index=2681 + position,
            topology_residue_index=2680 + position,
            topology_atom_range=(atom_index, atom_index),
            scene_residue_id=f"1/{chain}/704#1",
        )
        index.residues.append(residue)
        index.atoms.append(
            AtomLineage(
                topology_atom_index=atom_index,
                atom_name="K+",
                element="K",
                residue=residue,
                scene_atom_index=atom_index if atom_index in drawn else None,
            )
        )
    return index


def alignment_on_body(*, lineage: LineageIndex, indices=None) -> AlignmentSelection:
    """An alignment selection built directly, bypassing mask compilation."""
    chosen = list(FIT_ATOMS if indices is None else indices)
    drawn, missing = lineage.scene_indices_for_topology(chosen)
    return AlignmentSelection(
        semantic="protein_backbone",
        tool_mask=":1@N,CA,C,O",
        topology_atom_indices=chosen,
        scene_atom_count=len(drawn),
        omitted_from_scene=len(missing),
    )


@pytest.fixture
def lineage() -> LineageIndex:
    return synthetic_lineage()


# =================================================== identity resolution


def test_case_8_four_ions_share_a_pdb_number_and_stay_distinct(lineage):
    """The whole reason the lineage exists, exercised through the follow API."""
    targets = [resolve_target_residue(lineage, 2681 + i) for i in range(4)]

    assert all(t is not None for t in targets)
    assert len({t.topology_atom_indices for t in targets}) == 4
    # Every one of them is "K+ A/704"-shaped in the input; the labels differ only
    # by chain, and the topology indices are what actually separate them.
    assert len({t.topology_atom_indices[0] for t in targets}) == 4
    assert sorted(t.topology_atom_indices[0] for t in targets) == ION_ATOMS


def test_a_target_is_resolved_from_a_scene_click_through_the_lineage(lineage):
    target = resolve_target_from_scene(lineage, 14)

    assert target is not None
    assert target.topology_atom_indices == (14,)
    assert target.kind == "atom"


def test_an_undrawn_atom_is_still_a_valid_target(lineage_partial=None):
    """Following something the current level of detail does not draw is legal."""
    lineage = synthetic_lineage(drawn={0, 1, 2, 3})
    target = resolve_target_atom(lineage, 14)

    assert target is not None
    assert target.topology_atom_indices == (14,)
    assert not target.drawn
    assert target.omitted_from_scene == 1


def test_an_unknown_topology_index_resolves_to_nothing_rather_than_guessing(lineage):
    assert resolve_target_atom(lineage, 9999) is None
    assert resolve_target_residue(lineage, 9999) is None
    assert resolve_target_from_scene(lineage, 9999) is None


# ============================================ cases 1-3: rigid motion


@pytest.fixture
def translated(tmp_path):
    """Case 1: the whole system slides, nothing moves internally."""
    base = base_structure()
    frames = [base + np.array([2.0 * i, -1.0 * i, 0.5 * i]) for i in range(6)]
    path = tmp_path / "translation.nc"
    write_trajectory(path, frames)
    return path


@pytest.fixture
def rotated(tmp_path):
    """Case 2: the whole system turns about its own centroid."""
    base = base_structure()
    centre = base[FIT_ATOMS].mean(axis=0)
    frames = [
        (base - centre) @ rotation_matrix("z", 7.0 * i).T + centre for i in range(6)
    ]
    path = tmp_path / "rotation.nc"
    write_trajectory(path, frames)
    return path


@pytest.fixture
def rototranslated(tmp_path):
    """Case 3: both at once."""
    base = base_structure()
    centre = base[FIT_ATOMS].mean(axis=0)
    frames = []
    for i in range(6):
        r = rotation_matrix("z", 9.0 * i) @ rotation_matrix("x", 4.0 * i)
        frames.append((base - centre) @ r.T + centre + np.array([3.0 * i, i, -2.0 * i]))
    path = tmp_path / "both.nc"
    write_trajectory(path, frames)
    return path


def test_case_1_follow_imaged_preserves_global_translation(lineage, translated):
    with TrajectoryReader(translated) as reader:
        target = resolve_target_atom(lineage, 12)
        plan = build_follow_plan(
            reader, lineage, target, camera="follow_target", representation="raw"
        )

    assert plan.ok, [d.title for d in plan.blocking]
    assert plan.output_space == "raw"
    path = plan.target_path()
    # The system moved (2, -1, 0.5) per frame and the follow must show it.
    assert np.allclose(path[-1] - path[0], np.array([10.0, -5.0, 2.5]), atol=1e-4)
    assert all(f.is_identity_transform for f in plan.frames), (
        "follow_imaged must not transform the structure; only the camera moves"
    )


def test_case_1_follow_aligned_removes_global_translation(lineage, translated):
    with TrajectoryReader(translated) as reader:
        target = resolve_target_atom(lineage, 12)
        plan = build_follow_plan(
            reader,
            lineage,
            target,
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
        )

    assert plan.ok, [d.title for d in plan.blocking]
    assert plan.output_space == "aligned"
    path = plan.target_path()
    assert np.allclose(path, path[0], atol=1e-4), "translation was not removed"
    assert all(f.rmsd < 1e-5 for f in plan.frames)


def test_case_2_follow_aligned_removes_global_rotation(lineage, rotated):
    with TrajectoryReader(rotated) as reader:
        target = resolve_target_atom(lineage, 13)
        plan = build_follow_plan(
            reader,
            lineage,
            target,
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
        )

    assert plan.ok
    path = plan.target_path()
    assert np.allclose(path, path[0], atol=1e-4), "rotation was not removed"

    raw = np.asarray([f.target_position_input for f in plan.frames])
    assert np.linalg.norm(raw[-1] - raw[0]) > 1.0, "the ion did move before aligning"


def test_case_3_translation_and_rotation_together_are_both_removed(
    lineage, rototranslated
):
    with TrajectoryReader(rototranslated) as reader:
        target = resolve_target_atom(lineage, 15)
        plan = build_follow_plan(
            reader,
            lineage,
            target,
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
        )

    assert plan.ok
    path = plan.target_path()
    assert np.allclose(path, path[0], atol=1e-4)
    assert max(f.rmsd for f in plan.frames) < 1e-5
    assert max(f.rmsd_before for f in plan.frames) > 5.0


def test_highlight_moves_nothing_at_all(lineage, rototranslated):
    with TrajectoryReader(rototranslated) as reader:
        target = resolve_target_atom(lineage, 12)
        plan = build_follow_plan(
            reader, lineage, target, camera="highlight", representation="raw"
        )

    assert plan.ok
    assert plan.input_space == plan.output_space == "raw"
    assert all(f.is_identity_transform for f in plan.frames)
    # The reported position is the untouched file coordinate.
    assert plan.frames[0].target_position == plan.frames[0].target_position_input


# ================================ case 4: internal motion after alignment


def test_case_4_internal_motion_survives_alignment(lineage, tmp_path):
    """Global motion goes; the thing being watched keeps its own displacement."""
    base = base_structure()
    centre = base[FIT_ATOMS].mean(axis=0)
    frames = []
    for i in range(6):
        r = rotation_matrix("y", 11.0 * i)
        moved = base.copy()
        moved[12] += np.array([0.4 * i, 0.0, 0.0])          # the ion drifts
        frames.append((moved - centre) @ r.T + centre + np.array([5.0 * i, 0.0, 0.0]))
    path = tmp_path / "internal.nc"
    write_trajectory(path, frames)

    with TrajectoryReader(path) as reader:
        target = resolve_target_atom(lineage, 12)
        plan = build_follow_plan(
            reader,
            lineage,
            target,
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
        )

    assert plan.ok
    positions = plan.target_path()
    displacement = positions[-1] - positions[0]
    assert np.allclose(displacement, np.array([2.0, 0.0, 0.0]), atol=1e-3), (
        "the ion's own 2 A drift must survive; only the global motion is removed"
    )


# ======================================= case 5: periodic boundary crossing


def test_case_5_a_boundary_crossing_is_resolved_when_imaging_is_on(lineage, tmp_path):
    """The realistic case: the solute sits near a face and the ion walks past it.

    The anchor has to be near the target for a per-frame nearest-image choice to
    mean anything — see `test_stateless_imaging_cannot_remove_every_jump` in
    tests/test_imaging.py for the case where it cannot help.
    """
    rng = np.random.default_rng(9)
    base = np.vstack(
        [
            rng.normal(scale=1.5, size=(12, 3)) + np.array([32.0, 5.0, 5.0]),
            base_structure()[12:],
        ]
    )
    frames = []
    for i in range(4):
        moved = base.copy()
        # Walk the ion off the +x face; the file wraps it to the other side.
        moved[12] = np.array([33.0 + 1.0 * i, 5.0, 5.0]) % np.array(BOX[:3])
        frames.append(moved)
    path = tmp_path / "crossing.nc"
    write_trajectory(path, frames)

    with TrajectoryReader(path) as reader:
        target = resolve_target_atom(lineage, 12)
        raw_plan = build_follow_plan(
            reader, lineage, target, camera="follow_target", representation="raw"
        )
        imaged_plan = build_follow_plan(
            reader,
            lineage,
            target,
            camera="follow_target",
            representation="nearest_image_to_alignment",
            alignment=alignment_on_body(lineage=lineage),
        )

    raw_steps = np.linalg.norm(np.diff(raw_plan.target_path(), axis=0), axis=1)
    imaged_steps = np.linalg.norm(np.diff(imaged_plan.target_path(), axis=0), axis=1)

    assert raw_steps.max() > 30.0, "the unimaged trajectory jumps a box"
    assert imaged_steps.max() < 1.5, "imaging must remove the jump"
    assert imaged_plan.input_space == "imaged"
    assert imaged_plan.output_space == "imaged"


# =============================================== case 6: no box at all


def test_case_6_a_trajectory_without_a_box_blocks_pbc_modes(lineage, tmp_path):
    base = base_structure()
    path = tmp_path / "vacuum.nc"
    write_trajectory(path, [base, base + 1.0], box=None)

    with TrajectoryReader(path) as reader:
        assert not reader.metadata.has_box
        target = resolve_target_atom(lineage, 12)
        plan = build_follow_plan(
            reader,
            lineage,
            target,
            camera="follow_target",
            representation="nearest_image_to_alignment",
            alignment=alignment_on_body(lineage=lineage),
        )

    assert not plan.ok
    finding = next(
        d for d in plan.blocking if d.code == "TRAJECTORY.NO_BOX_FOR_IMAGING"
    )
    assert finding.hint and "none" in finding.hint


def test_case_6_a_boxless_trajectory_still_plays_without_imaging(lineage, tmp_path):
    base = base_structure()
    path = tmp_path / "vacuum2.nc"
    write_trajectory(path, [base, base + 1.0], box=None)

    with TrajectoryReader(path) as reader:
        target = resolve_target_atom(lineage, 12)
        plan = build_follow_plan(
            reader,
            lineage,
            target,
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
        )

    assert plan.ok, [d.title for d in plan.blocking]


# ============ case 7: alignment atoms in the topology, absent from the scene


def test_case_7_the_fit_uses_the_topology_not_the_scene(rototranslated):
    """Half the fitting atoms are undrawn; the transform must be identical."""
    full = synthetic_lineage()
    reduced = synthetic_lineage(drawn={0, 1, 2, 12, 13, 14, 15})

    plans = []
    for lineage in (full, reduced):
        with TrajectoryReader(rototranslated) as reader:
            plans.append(
                build_follow_plan(
                    reader,
                    lineage,
                    resolve_target_atom(lineage, 12),
                    camera="follow_target",
                    representation="aligned_internal_motion",
                    periodicity="none",
                    alignment=alignment_on_body(lineage=lineage),
                )
            )

    complete, partial = plans
    assert partial.alignment.omitted_from_scene == 9
    assert partial.alignment.atom_count == 12, "the fit set is unchanged"

    for a, b in zip(complete.frames, partial.frames):
        assert np.allclose(a.rotation, b.rotation, atol=1e-12)
        assert np.allclose(a.translation, b.translation, atol=1e-12)
        assert a.fitted_atom_count == b.fitted_atom_count == 12


def test_changing_the_level_of_detail_changes_neither_target_nor_space(rototranslated):
    full = synthetic_lineage()
    reduced = synthetic_lineage(drawn={0, 1, 2})

    results = []
    for lineage in (full, reduced):
        with TrajectoryReader(rototranslated) as reader:
            target = resolve_target_atom(lineage, 12)
            plan = build_follow_plan(
                reader,
                lineage,
                target,
                camera="follow_target",
                representation="aligned_internal_motion",
                periodicity="none",
                alignment=alignment_on_body(lineage=lineage),
            )
            results.append((target, plan))

    (target_a, plan_a), (target_b, plan_b) = results
    assert target_a.topology_atom_indices == target_b.topology_atom_indices
    assert plan_a.output_space == plan_b.output_space
    assert np.allclose(plan_a.target_path(), plan_b.target_path(), atol=1e-12)


# ======================================= case 9: an underdetermined fit


def test_case_9_an_alignment_too_small_to_fix_a_rotation_blocks(lineage, rotated):
    with TrajectoryReader(rotated) as reader:
        plan = build_follow_plan(
            reader,
            lineage,
            resolve_target_atom(lineage, 12),
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage, indices=[0, 1]),
        )

    assert not plan.ok
    assert any(d.code == "FOLLOW.ALIGNMENT_TOO_SMALL" for d in plan.blocking)


def test_an_empty_alignment_blocks_rather_than_becoming_the_identity(lineage, rotated):
    with TrajectoryReader(rotated) as reader:
        plan = build_follow_plan(
            reader,
            lineage,
            resolve_target_atom(lineage, 12),
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage, indices=[]),
        )

    assert not plan.ok
    assert any(d.code == "FOLLOW.ALIGNMENT_EMPTY" for d in plan.blocking)


def test_follow_aligned_without_an_alignment_is_refused(lineage, rotated):
    with TrajectoryReader(rotated) as reader:
        plan = build_follow_plan(
            reader, lineage, resolve_target_atom(lineage, 12),
            camera="follow_target", representation="aligned_internal_motion"
        )

    assert not plan.ok
    assert any(d.code == "FOLLOW.ALIGNMENT_REQUIRED" for d in plan.blocking)


# ================================== case 10: numerical stability in time


def test_case_10_consecutive_frames_produce_continuous_transforms(lineage, tmp_path):
    base = base_structure()
    centre = base[FIT_ATOMS].mean(axis=0)
    frames = [
        (base - centre) @ rotation_matrix("z", 0.4 * i).T + centre for i in range(50)
    ]
    path = tmp_path / "slow.nc"
    write_trajectory(path, frames)

    with TrajectoryReader(path) as reader:
        plan = build_follow_plan(
            reader,
            lineage,
            resolve_target_atom(lineage, 12),
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
        )

    assert plan.ok
    matrices = np.asarray([f.rotation for f in plan.frames])
    jumps = np.abs(np.diff(matrices, axis=0)).max(axis=(1, 2))
    assert jumps.max() < 0.02, f"largest frame-to-frame jump {jumps.max():.4f}"

    positions = plan.target_path()
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    assert steps.max() < 1e-3, "an aligned rigid body must not drift"


def test_a_stationary_system_gives_the_identity_on_every_frame(lineage, tmp_path):
    base = base_structure()
    path = tmp_path / "still.nc"
    write_trajectory(path, [base] * 5)

    with TrajectoryReader(path) as reader:
        plan = build_follow_plan(
            reader,
            lineage,
            resolve_target_atom(lineage, 12),
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
        )

    assert plan.ok
    assert all(f.is_identity_transform for f in plan.frames)


# ============================================== contract and provenance


def test_changing_the_camera_changes_neither_space_nor_target_nor_frames(
    lineage, rototranslated
):
    """Criterion 3. The camera is a viewpoint; it cannot touch the coordinates."""
    plans = {}
    with TrajectoryReader(rototranslated) as reader:
        target = resolve_target_atom(lineage, 12)
        for camera in ("highlight", "follow_target"):
            plans[camera] = build_follow_plan(
                reader,
                lineage,
                target,
                camera=camera,  # type: ignore[arg-type]
                representation="aligned_internal_motion",
                periodicity="none",
                alignment=alignment_on_body(lineage=lineage),
            )

    still, following = plans["highlight"], plans["follow_target"]
    assert still.input_space == following.input_space
    assert still.output_space == following.output_space
    assert still.target.topology_atom_indices == following.target.topology_atom_indices
    assert [f.source_frame_index for f in still.frames] == list(range(6))
    assert [f.source_frame_index for f in following.frames] == list(range(6))
    # Same coordinates, so the same transform on every frame.
    for a, b in zip(still.frames, following.frames):
        assert np.allclose(a.rotation, b.rotation, atol=1e-12)
        assert np.allclose(a.target_position, b.target_position, atol=1e-12)


def test_changing_the_representation_changes_neither_target_nor_frames(
    lineage, rototranslated
):
    """Criterion 4. Switching what the coordinates mean must not lose the target."""
    plans = {}
    with TrajectoryReader(rototranslated) as reader:
        target = resolve_target_atom(lineage, 12)
        for representation in (
            "raw", "nearest_image_to_alignment", "aligned_internal_motion",
        ):
            plans[representation] = build_follow_plan(
                reader,
                lineage,
                target,
                camera="follow_target",
                representation=representation,  # type: ignore[arg-type]
                alignment=alignment_on_body(lineage=lineage),
            )

    for plan in plans.values():
        assert plan.ok, [d.title for d in plan.blocking]
        assert plan.target.topology_atom_indices == (12,)
        assert [f.source_frame_index for f in plan.frames] == list(range(6))
        assert plan.camera == "follow_target"

    # And the spaces really do differ, or the axis would be decoration.
    assert plans["raw"].output_space == "raw"
    assert plans["nearest_image_to_alignment"].output_space == "imaged"
    assert plans["aligned_internal_motion"].output_space == "aligned"


def test_raw_is_never_reported_over_imaged_coordinates(lineage, rototranslated):
    """Criterion 1, at the source.

    The panel used to read "Raw coordinates" above `imaged -> imaged`, because
    a camera mode had been given the name of a coordinate space. The
    combination is now refused rather than relabelled.
    """
    from titan.trajectory import resolve_representation

    with TrajectoryReader(rototranslated) as reader:
        plan = build_follow_plan(
            reader,
            lineage,
            resolve_target_atom(lineage, 12),
            camera="follow_target",
            representation="raw",
            periodicity="nearest_image_to_alignment",
        )

    assert not plan.ok
    assert any(d.code == "REPRESENTATION.INVALID_COMBINATION" for d in plan.blocking)

    # And whenever 'raw' does resolve, both spaces are raw.
    resolved = resolve_representation("raw", camera="follow_target")
    assert (resolved.input_space, resolved.output_space) == ("raw", "raw")


def test_the_payload_carries_a_matrix_not_a_second_copy_of_the_coordinates(
    lineage, rototranslated
):
    with TrajectoryReader(rototranslated) as reader:
        plan = build_follow_plan(
            reader,
            lineage,
            resolve_target_atom(lineage, 12),
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
        )

    payload = transform_payload(plan)
    assert payload["output_space"] == "aligned"
    assert len(payload["frames"]) == 6
    for frame in payload["frames"]:
        assert np.asarray(frame["rotation"]).shape == (3, 3)
        assert len(frame["translation"]) == 3
        assert "coordinates" not in frame

    assert payload["provenance"]["algorithm"] == "kabsch-svd"
    assert "column vectors" in payload["provenance"]["convention"]
    assert payload["provenance"]["pipeline"] == ["image", "centre", "align"]


def test_the_payload_gives_the_target_in_both_spaces(lineage, rototranslated):
    """So switching mode does not aim the camera into the wrong space.

    The interface can switch between the three modes without asking for a new
    plan. Only `follow_aligned` applies the transform, so the other two need the
    pre-transform position. Sending only the aligned one put the camera 10.6 px
    off centre in `follow_imaged` — measured in the viewer, and it read as
    camera lag rather than as a wrong coordinate.
    """
    with TrajectoryReader(rototranslated) as reader:
        plan = build_follow_plan(
            reader,
            lineage,
            resolve_target_atom(lineage, 12),
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
        )

    payload = transform_payload(plan)
    for frame in payload["frames"]:
        assert len(frame["target_position_input_space"]) == 3
        assert len(frame["target_position_output_space"]) == 3
        assert frame["input_space"] == "raw"
        assert frame["output_space"] == "aligned"

    # The two differ once a transform is applied — otherwise the distinction
    # would be untested decoration.
    last = payload["frames"][-1]
    assert not np.allclose(
        last["target_position_input_space"],
        last["target_position_output_space"],
        atol=1e-6,
    )


def test_a_target_outside_the_trajectory_is_a_critical_failure(tmp_path):
    """The lineage and the trajectory describing different systems."""
    lineage = synthetic_lineage()
    small = base_structure()[:8]
    path = tmp_path / "small.nc"
    write_trajectory(path, [small, small])

    with TrajectoryReader(path) as reader:
        plan = build_follow_plan(
            reader, lineage, resolve_target_atom(lineage, 15), camera="highlight",
            representation="raw"
        )

    finding = next(
        d for d in plan.blocking if d.code == "FOLLOW.TARGET_OUTSIDE_TRAJECTORY"
    )
    assert finding.severity == "critical"


def test_a_reference_frame_outside_the_trajectory_is_refused(lineage, rotated):
    with TrajectoryReader(rotated) as reader:
        plan = build_follow_plan(
            reader,
            lineage,
            resolve_target_atom(lineage, 12),
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
            reference_frame=99,
        )

    assert not plan.ok
    assert any(d.code == "FOLLOW.REFERENCE_OUT_OF_RANGE" for d in plan.blocking)


def test_the_reference_frame_is_the_one_with_zero_rmsd(lineage, rototranslated):
    with TrajectoryReader(rototranslated) as reader:
        plan = build_follow_plan(
            reader,
            lineage,
            resolve_target_atom(lineage, 12),
            camera="follow_target",
            representation="aligned_internal_motion",
            periodicity="none",
            alignment=alignment_on_body(lineage=lineage),
            reference_frame=3,
        )

    assert plan.ok
    assert plan.frames[3].is_identity_transform
    assert plan.provenance.reference_frame == 3
