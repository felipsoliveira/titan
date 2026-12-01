"""A new project opens at once, in a scratch directory, and is saved later.

"New project" used to ask for a name and a place before showing anything. It now
creates a throwaway project under the TITAN home and opens it; the user
picks a real location (`save_as`) only when the work is worth keeping.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from titan.session.project import MANIFEST_NAME, Project


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def test_scratch_project_is_temporary_and_lives_under_home(home):
    project = Project.create_scratch()
    assert project.temporary is True
    assert project.root.parent == home / "scratch"
    assert (project.root / MANIFEST_NAME).is_file()
    assert project.view().temporary is True


def test_scratch_projects_never_collide(home):
    roots = {Project.create_scratch().root for _ in range(5)}
    assert len(roots) == 5


def test_ordinary_project_is_not_temporary(tmp_path):
    project = Project.create(tmp_path / "mine.titan", "mine")
    assert project.temporary is False
    assert project.view().temporary is False


def test_manifest_without_the_field_still_opens(tmp_path):
    """Projects written before `temporary` existed must open as permanent."""
    project = Project.create(tmp_path / "old.titan", "old")
    manifest = project.root / MANIFEST_NAME
    import json
    data = json.loads(manifest.read_text())
    data.pop("temporary", None)
    manifest.write_text(json.dumps(data))
    assert Project.open(project.root).temporary is False


def test_save_as_moves_the_project_and_makes_it_permanent(home, tmp_path):
    project = Project.create_scratch()
    (project.root / "inputs" / "x.pdb").write_text("ATOM")
    old_root = project.root
    dest = tmp_path / "elsewhere" / "crambin"

    project.save_as(dest)

    assert project.root == dest
    assert project.temporary is False
    assert project.name == "crambin"
    assert (dest / "inputs" / "x.pdb").read_text() == "ATOM"
    assert not old_root.exists(), "a saved project must not be left behind in scratch"
    reopened = Project.open(dest)
    assert reopened.temporary is False and reopened.name == "crambin"


def test_save_as_strips_the_project_suffix_from_the_name(tmp_path):
    project = Project.create_scratch()
    project.save_as(tmp_path / "ubiquitin.titan")
    assert project.name == "ubiquitin"


def test_save_as_refuses_to_overwrite_anything(tmp_path):
    project = Project.create_scratch()
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "keep.txt").write_text("mine")
    with pytest.raises(FileExistsError):
        project.save_as(taken)
    assert (taken / "keep.txt").read_text() == "mine"
    assert project.root.exists() and project.temporary is True, "a refused save changes nothing"


def test_save_as_accepts_an_existing_empty_directory(tmp_path):
    """A save dialog can hand back a folder it just created."""
    project = Project.create_scratch()
    empty = tmp_path / "empty"
    empty.mkdir()
    project.save_as(empty)
    assert project.root == empty and (empty / MANIFEST_NAME).is_file()


def test_save_as_rebases_paths_recorded_inside_the_project(tmp_path):
    from titan.session.protocol import ArtifactRecord

    project = Project.create_scratch()
    run = project.start_run("inspect")
    artifact_path = project.root / "runs" / run.run_id / "inspection.json"
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    artifact_path.write_text("{}")
    project.add_artifact(run.run_id, ArtifactRecord(kind="inspection", path=str(artifact_path)))

    dest = tmp_path / "saved"
    project.save_as(dest)

    reopened = Project.open(dest)
    recorded = [Path(a.path) for r in reopened.runs for a in r.artifacts]
    assert recorded and all(dest in p.parents for p in recorded)
    assert all(p.exists() for p in recorded)


def test_save_as_does_not_rebase_a_sibling_with_a_longer_name(tmp_path, home):
    """`…/untitled-1` is a prefix of `…/untitled-10`; only the former is rewritten."""
    project = Project.create_scratch()
    sibling = str(project.root) + "0/inputs/other.pdb"
    project.structure_path = Path(sibling)
    project.save()
    project.save_as(tmp_path / "saved")
    assert str(Project.open(tmp_path / "saved").structure_path) == sibling


def test_empty_stale_scratch_projects_are_pruned(home):
    stale = Project.create_scratch()
    fresh = Project.create_scratch()
    kept_structure = Project.create_scratch()
    kept_structure.structure_path = Path("/somewhere/1crn.pdb")
    kept_structure.save()
    for p in (stale, kept_structure):
        old = time.time() - 3 * 86400
        os.utime(p.root / MANIFEST_NAME, (old, old))
        os.utime(p.root, (old, old))

    Project.create_scratch()   # creating one sweeps the abandoned, empty ones

    assert not stale.root.exists()
    assert fresh.root.exists(), "a recent scratch project may still be in use"
    assert kept_structure.root.exists(), "one with a structure is work, however old"


# ------------------------------------------------------------- over the wire


def _rpc(sidecar, method, **params):
    import asyncio
    from titan.session.protocol import Request
    return asyncio.run(sidecar.handle(Request(id=method, method=method, params=params)))


def test_sidecar_creates_a_scratch_project_and_saves_it(home, tmp_path):
    from titan.session.sidecar import Sidecar

    sidecar = Sidecar(emit=lambda line: None)
    created = _rpc(sidecar, "project.create_scratch")
    assert created.ok and created.result["project"]["temporary"] is True
    assert Path(created.result["project"]["root"]).parent == home / "scratch"

    saved = _rpc(sidecar, "project.save_as", root=str(tmp_path / "keep"))
    assert saved.ok
    view = saved.result["project"]
    assert view["temporary"] is False and view["root"] == str(tmp_path / "keep") and view["name"] == "keep"
    assert _rpc(sidecar, "project.view").result["project"]["root"] == str(tmp_path / "keep")


def test_sidecar_refuses_to_save_over_an_existing_folder(home, tmp_path):
    from titan.session.sidecar import Sidecar

    sidecar = Sidecar(emit=lambda line: None)
    _rpc(sidecar, "project.create_scratch")
    (tmp_path / "busy").mkdir()
    (tmp_path / "busy" / "f").write_text("x")
    refused = _rpc(sidecar, "project.save_as", root=str(tmp_path / "busy"))
    assert not refused.ok
    assert _rpc(sidecar, "project.view").result["project"]["temporary"] is True


def test_sidecar_refuses_to_save_while_a_run_is_in_progress(home, tmp_path):
    from titan.session.sidecar import Sidecar

    sidecar = Sidecar(emit=lambda line: None)
    _rpc(sidecar, "project.create_scratch")
    sidecar.project.start_run("inspect")            # state: running
    refused = _rpc(sidecar, "project.save_as", root=str(tmp_path / "later"))
    assert not refused.ok and "run" in str(refused.error).lower()
    assert not (tmp_path / "later").exists()


# --------------------------------------------------- going back to the start screen


def test_discard_deletes_a_scratch_project_and_only_a_scratch_project(home, tmp_path):
    scratch = Project.create_scratch()
    root = scratch.root
    (root / "inputs" / "x.pdb").write_text("ATOM")
    scratch.discard()
    assert not root.exists()

    permanent = Project.create(tmp_path / "mine.titan", "mine")
    with pytest.raises(ValueError, match="temporary"):
        permanent.discard()
    assert (tmp_path / "mine.titan").is_dir(), "a saved project must never be deleted by a discard"


def test_discard_refuses_a_temporary_flag_that_points_outside_the_scratch_folder(home, tmp_path):
    """The flag lives in a file the user could have edited or moved; the location is checked too."""
    elsewhere = Project.create(tmp_path / "precious.titan", "precious")
    elsewhere.temporary = True
    with pytest.raises(ValueError, match="scratch"):
        elsewhere.discard()
    assert (tmp_path / "precious.titan").is_dir()


def test_sidecar_closes_a_project_back_to_the_start_screen(home, tmp_path):
    from titan.session.sidecar import Sidecar

    sidecar = Sidecar(emit=lambda line: None)
    created = _rpc(sidecar, "project.create_scratch")
    root = Path(created.result["project"]["root"])
    sidecar._workspace_service = object()          # a structure was open
    sidecar._trajectory = object()

    closed = _rpc(sidecar, "project.close")
    assert closed.ok and closed.result == {"closed": True, "discarded": False}
    assert sidecar.project is None and sidecar._workspace_service is None and sidecar._trajectory is None
    assert root.is_dir(), "closing without discard keeps the folder"
    assert not _rpc(sidecar, "project.view").ok, "there is no open project any more"


def test_sidecar_close_can_discard_a_scratch_project(home):
    from titan.session.sidecar import Sidecar

    sidecar = Sidecar(emit=lambda line: None)
    root = Path(_rpc(sidecar, "project.create_scratch").result["project"]["root"])
    closed = _rpc(sidecar, "project.close", discard=True)
    assert closed.ok and closed.result["discarded"] is True
    assert not root.exists() and sidecar.project is None


def test_sidecar_close_with_discard_refuses_a_saved_project_and_leaves_it_open(home, tmp_path):
    from titan.session.sidecar import Sidecar

    sidecar = Sidecar(emit=lambda line: None)
    _rpc(sidecar, "project.create_scratch")
    _rpc(sidecar, "project.save_as", root=str(tmp_path / "keep"))
    refused = _rpc(sidecar, "project.close", discard=True)
    assert not refused.ok
    assert sidecar.project is not None and (tmp_path / "keep").is_dir()


def test_sidecar_refuses_to_close_while_a_run_is_in_progress(home):
    from titan.session.sidecar import Sidecar

    sidecar = Sidecar(emit=lambda line: None)
    _rpc(sidecar, "project.create_scratch")
    sidecar.project.start_run("inspect")
    refused = _rpc(sidecar, "project.close")
    assert not refused.ok and "run" in str(refused.error).lower()
    assert sidecar.project is not None


def test_closing_with_no_project_open_is_not_an_error(home):
    from titan.session.sidecar import Sidecar

    sidecar = Sidecar(emit=lambda line: None)
    assert _rpc(sidecar, "project.close").ok
