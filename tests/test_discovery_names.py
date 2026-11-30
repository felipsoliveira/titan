"""The installations that are really on a machine are found by the names their own installers give them.

The product no longer carries the toolkit's name anywhere, but the toolkit does: a source build lives in a folder
called `<name><major>` (`amber25`), with a `<name>.sh` inside; a conda package is `ambertools-<version>`; system
copies sit in `/opt/<name>`. Renaming those in our code would make discovery blind to the user's own installs, and a
test that renames the fake folders in step would never notice. These tests use the real names.
"""
from __future__ import annotations

import json
from pathlib import Path

from titan.environment.discovery import _detect_version, candidate_roots

KIT = "am" + "ber"            # only this file spells it out; tests/test_old_names_gone.py lets it


def source_tree(parent: Path, name: str) -> Path:
    root = parent / name
    root.mkdir(parents=True)
    (root / f"{KIT}.sh").write_text("# configured on 2025-10-16\n")
    return root


def test_the_major_version_comes_from_a_source_folder_named_the_way_the_installer_names_it(tmp_path):
    kind, version, how = _detect_version(source_tree(tmp_path, f"{KIT}25"))
    assert (kind, version) == ("source", "25")
    assert "directory name" in how


def test_a_source_folder_named_after_the_package_works_too(tmp_path):
    assert _detect_version(source_tree(tmp_path, f"{KIT}tools-24"))[:2] == ("source", "24")


def test_a_folder_with_another_name_still_counts_as_a_source_build_by_its_script(tmp_path):
    kind, version, how = _detect_version(source_tree(tmp_path, "somewhere-else"))
    assert (kind, version) == ("source", None)
    assert "built 2025-10-16" in how


def test_the_conda_package_name_is_read_for_the_version(tmp_path):
    (tmp_path / "conda-meta").mkdir()
    (tmp_path / "conda-meta" / f"{KIT}tools-23.6-py312.json").write_text(json.dumps({"version": "23.6"}))
    assert _detect_version(tmp_path)[:2] == ("conda", "23.6")


def test_the_home_folder_conventions_are_searched(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for parent in ("Documents", f"Documents/{KIT}tools"):
        (tmp_path / parent / f"{KIT}25").mkdir(parents=True)
    found = {p.resolve() for p in candidate_roots({})}
    assert (tmp_path / "Documents" / f"{KIT}25").resolve() in found
    assert (tmp_path / "Documents" / f"{KIT}tools" / f"{KIT}25").resolve() in found


def test_the_toolkit_home_variable_is_honoured(tmp_path):
    marker = tmp_path / "install"
    marker.mkdir()
    assert marker.resolve() in {p.resolve() for p in candidate_roots({"AMBERHOME": str(marker)})}
