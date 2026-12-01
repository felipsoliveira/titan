"""A colleague can install and run TITAN on their own machine.

Three ways this broke before anyone but the author tried it:

* the app named its Python and its backend by absolute path under the author's home directory, so the built app started on
  exactly one computer;
* the launcher installer did the same for the icon generator;
* the dependency list lived in the author's head (`conda create ... pydantic gemmi parmed ...` in a README), so a missing
  library showed up as an ImportError on the first click that needed it.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Where the *code that ships* lives. Tests, docs and benchmark records may mention paths; these must not.
SHIPPED = [
    *sorted((ROOT / "desktop" / "src").rglob("*.ts*")),
    *sorted((ROOT / "desktop" / "src-tauri" / "src").rglob("*.rs")),
    *sorted((ROOT / "backend" / "src").rglob("*.py")),
    ROOT / "tools" / "install_launcher.sh",
    ROOT / "install.sh",
    ROOT / "README.md",
]

#: import name -> the conda-forge / PyPI package that provides it
PROVIDES = {"gemmi": "gemmi", "keyring": "keyring", "numpy": "numpy", "parmed": "parmed", "pydantic": "pydantic",
            "pydantic_core": "pydantic", "rdkit": "rdkit", "scipy": "scipy"}


def test_nothing_that_ships_names_a_users_home_directory():
    offenders = []
    for path in SHIPPED:
        if not path.exists():
            offenders.append(f"{path.relative_to(ROOT)} is missing")
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            # `/home/user/` is the placeholder the docstrings use for "somebody's home"; a real name is the defect
            if re.search(r"/home/(?!user/)[a-z_][a-z0-9_-]*/", line):
                offenders.append(f"{path.relative_to(ROOT)}:{number}: {line.strip()[:110]}")
    assert not offenders, "\n".join(offenders)


def test_the_environment_file_covers_every_library_the_backend_imports():
    text = (ROOT / "environment.yml").read_text(encoding="utf-8")
    listed = {re.split(r"[<>=!~ ]", line.strip()[2:].strip(), maxsplit=1)[0].lower()
              for line in text.splitlines() if line.strip().startswith("- ") and not line.strip().endswith(":")}
    imported = set()
    for path in (ROOT / "backend" / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported.add(node.module.split(".")[0])
    third_party = {m for m in imported if m not in sys.stdlib_module_names and m != "titan"}
    unknown = third_party - set(PROVIDES)
    assert not unknown, f"the backend imports {sorted(unknown)}: add them to PROVIDES here and to environment.yml"
    missing = sorted({PROVIDES[m] for m in third_party} - listed)
    assert not missing, f"environment.yml does not list {missing}"
    assert "python=3.12" in text.replace(" ", "")


def test_the_installer_exists_checks_before_it_changes_anything_and_is_executable():
    script = ROOT / "install.sh"
    text = script.read_text(encoding="utf-8")
    assert script.stat().st_mode & 0o111, "install.sh is not executable"
    assert text.startswith("#!/usr/bin/env bash")
    assert "--check" in text and "environment.yml" in text and "install_launcher.sh" in text
    # what a missing prerequisite must say, because the person reading it has not seen this project
    for needle in ("conda", "node", "cargo", "webkit2gtk-4.1"):
        assert needle in text, needle


def test_the_app_asks_the_shell_where_its_backend_is_instead_of_knowing():
    app = (ROOT / "desktop" / "src" / "App.tsx").read_text(encoding="utf-8")
    rust = (ROOT / "desktop" / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "backend_config" in rust and "TITAN_PYTHON" in rust and "TITAN_BACKEND_SRC" in rust
    assert "backendConfig" in app
