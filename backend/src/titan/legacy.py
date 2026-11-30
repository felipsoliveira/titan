"""Finding what an installation made before the rename left behind.

The product used to be called something else. Data written under the old name is *adopted*, never moved or deleted:

* the data folder `~/.<old>` is copied to `~/.titan` the first time it is needed;
* a project folder with only an old `<old>.project.json` gets a `titan.project.json` beside it the first time it
  is opened (the old file stays, so an older build can still open the project);
* the old `<old>_HOME` environment variable is honoured when `TITAN_HOME` is not set.

Caches inside a project (`.<old>/cache`, `/parameters`, `/view`) are not copied: they are rebuilt on demand.

This is the one module (with its test) that may name the old product; tests/test_old_names_gone.py allows it.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

OLD_NAME = "amber" + "studio"
OLD_HOME_VARIABLE = OLD_NAME.upper() + "_HOME"
NEW_MANIFEST = "titan.project.json"
OLD_MANIFEST = f"{OLD_NAME}.project.json"


def home() -> Path:
    """The folder TITAN keeps its own data in: Knot's memory, the saved login, scratch projects.

    An explicit `TITAN_HOME` (or the old variable) is used as given. Otherwise it is `~/.titan`, filled from
    `~/.<old>` the first time, atomically: a half-copied folder would look migrated and hide the old data,
    so the copy is made beside it and renamed into place, and if it cannot be made the old folder is used as is.
    """
    explicit = os.environ.get("TITAN_HOME") or os.environ.get(OLD_HOME_VARIABLE)
    if explicit:
        return Path(explicit)
    new = Path.home() / ".titan"
    old = Path.home() / f".{OLD_NAME}"
    if new.exists() or not old.is_dir():
        return new
    staging = new.with_name(new.name + ".migrating")
    try:
        if staging.exists():
            shutil.rmtree(staging)
        shutil.copytree(old, staging)
        staging.rename(new)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        return old
    return new


def existing_manifest(root: Path) -> Path | None:
    """The manifest of a project folder, new name first, old name as a fallback; nothing is written."""
    root = Path(root)
    for name in (NEW_MANIFEST, OLD_MANIFEST):
        if (root / name).is_file():
            return root / name
    return None


def adopt_manifest(root: Path) -> Path | None:
    """Like `existing_manifest`, but an old-only project gets the new manifest written beside the old one."""
    found = existing_manifest(root)
    if found is None or found.name == NEW_MANIFEST:
        return found
    target = Path(root) / NEW_MANIFEST
    try:
        shutil.copy2(found, target)
    except OSError:
        return found                    # a read-only project still opens, it just is not upgraded
    return target
