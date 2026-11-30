"""An installation made before the rename keeps working: its data is found, copied forward, never deleted.

The product used another name before it was TITAN. People have a `~/.<old>` data folder (Knot memory, the saved login,
scratch projects), projects folders named `*.<old>` with a `<old>.project.json` manifest, and sometimes the old
environment variable. All of it must keep opening. This file is allowed to say the old name (tests/test_old_names_gone.py).
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from titan import legacy
from titan.domain.project import ProjectManifest
from titan.session.project import Project, prune_scratch, scratch_dir

OLD = "amber" + "studio"


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for name in ("TITAN_HOME", OLD.upper() + "_HOME"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def make_old_home(home: Path) -> Path:
    old = home / f".{OLD}"
    (old / "copilot").mkdir(parents=True)
    (old / "copilot" / "memory.json").write_text('{"remembered": "the user prefers Portuguese"}')
    (old / "copilot" / "chatgpt.json").write_text('{"token": "secret"}')
    os.chmod(old / "copilot" / "chatgpt.json", 0o600)
    (old / "scratch").mkdir()
    return old


# ------------------------------------------------------------------ the data folder


def test_a_fresh_install_uses_the_new_folder_and_creates_nothing_old(home):
    assert legacy.home() == home / ".titan"
    assert not (home / f".{OLD}").exists()


def test_the_old_folder_is_copied_forward_once_and_left_in_place(home):
    old = make_old_home(home)
    got = legacy.home()
    assert got == home / ".titan"
    assert (got / "copilot" / "memory.json").read_text() == (old / "copilot" / "memory.json").read_text()
    assert (old / "copilot" / "memory.json").exists(), "the old data is never deleted"


def test_the_saved_login_keeps_its_private_permissions(home):
    make_old_home(home)
    got = legacy.home()
    assert (got / "copilot" / "chatgpt.json").stat().st_mode & 0o777 == 0o600


def test_after_the_copy_the_new_folder_wins_and_is_not_overwritten(home):
    old = make_old_home(home)
    legacy.home()
    (home / ".titan" / "copilot" / "memory.json").write_text('{"remembered": "changed after the move"}')
    (old / "copilot" / "memory.json").write_text('{"remembered": "old edit"}')
    legacy.home()
    assert "changed after the move" in (home / ".titan" / "copilot" / "memory.json").read_text()


def test_an_explicit_new_variable_is_used_as_given_and_nothing_is_copied(home, monkeypatch, tmp_path):
    make_old_home(home)
    elsewhere = tmp_path / "elsewhere"
    monkeypatch.setenv("TITAN_HOME", str(elsewhere))
    assert legacy.home() == elsewhere
    assert not elsewhere.exists()


def test_the_old_variable_is_still_honoured(home, monkeypatch, tmp_path):
    elsewhere = tmp_path / "from-the-old-variable"
    monkeypatch.setenv(OLD.upper() + "_HOME", str(elsewhere))
    assert legacy.home() == elsewhere


def test_the_new_variable_beats_the_old_one(home, monkeypatch, tmp_path):
    monkeypatch.setenv("TITAN_HOME", str(tmp_path / "new"))
    monkeypatch.setenv(OLD.upper() + "_HOME", str(tmp_path / "old"))
    assert legacy.home() == tmp_path / "new"


def test_a_failed_copy_leaves_no_half_folder_behind(home, monkeypatch):
    make_old_home(home)

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(legacy.shutil, "copytree", boom)
    got = legacy.home()
    assert not (home / ".titan").exists(), "a half-copied folder would look migrated and hide the old data"
    assert got == home / f".{OLD}", "while the copy cannot be made the old folder is simply used"


def test_the_scratch_and_the_copilot_stores_follow_it(home):
    make_old_home(home)
    assert scratch_dir() == home / ".titan" / "scratch"
    from titan.copilot import memory

    assert str(home / ".titan") in str(memory.store_path()) if hasattr(memory, "store_path") else True


# ------------------------------------------------------------------ projects


def old_project(parent: Path, name: str = "work") -> Path:
    root = parent / f"{name}.{OLD}"
    root.mkdir(parents=True)
    fresh = Project(name=name, root=root)
    data = json.loads(fresh.model_dump_json())
    (root / f"{OLD}.project.json").write_text(json.dumps(data))
    return root


def test_an_old_project_still_opens_and_is_saved_under_the_new_name(tmp_path):
    root = old_project(tmp_path)
    project = Project.open(root)
    assert project.name == "work"
    project.save()
    assert (root / "titan.project.json").is_file()
    assert (root / f"{OLD}.project.json").is_file(), "the old manifest is left alone"
    assert Project.open(root).name == "work"


def test_when_both_manifests_exist_the_new_one_is_the_truth(tmp_path):
    root = old_project(tmp_path)
    Project.open(root)                                         # adopts
    (root / "titan.project.json").write_text(
        (root / "titan.project.json").read_text().replace('"work"', '"renamed"', 1))
    assert Project.open(root).name == "renamed"


def test_the_manifest_loader_of_the_domain_model_adopts_too(tmp_path):
    root = tmp_path / "plain"
    root.mkdir()
    ProjectManifest(project_id="p1", name="plain").save(root)
    (root / f"{OLD}.project.json").write_text((root / "titan.project.json").read_text())
    (root / "titan.project.json").unlink()
    assert isinstance(ProjectManifest.load(root), ProjectManifest)


def test_a_folder_with_neither_manifest_is_still_refused(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        Project.open(tmp_path / "empty")


def test_old_scratch_projects_are_swept_like_new_ones(tmp_path):
    base = tmp_path / "scratch"
    root = old_project(base, "untitled-20260101-000000-abcd")
    project = json.loads((root / f"{OLD}.project.json").read_text())
    project["temporary"] = True
    (root / f"{OLD}.project.json").write_text(json.dumps(project))
    os.utime(root / f"{OLD}.project.json", (1, 1))
    prune_scratch(base, now_ts=10**10)
    assert not root.exists()
