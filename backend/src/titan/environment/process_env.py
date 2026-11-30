"""Isolation of the subprocess environment.

TITAN never inherits the user's shell environment when it runs MD toolkit
tools. This is not paranoia — it is the single most common source of silent
corruption on real workstations, where several MD toolkit installations coexist:

    AMBERHOME     -> /home/user/miniforge3            (MD toolkit 23.6)
    PATH          -> miniforge3/bin before toolkit-25/bin
    PYTHONPATH    -> /home/user/.../toolkit-25/lib/python3.12/site-packages
    LD_LIBRARY_PATH -> both, in that order

The result is `tleap` from one install, `parmed` from another, and shared
libraries from a third. Instead of guessing, we build the environment for each
invocation from an explicit allowlist plus the chosen installation's own paths.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Variables that are never inherited: they redirect interpreters, linkers and
#: MD toolkit data lookups to whatever the user last sourced in ~/.bashrc.
POISONED_VARS: tuple[str, ...] = (
    "AMBERHOME",
    "AMBER_PREFIX",
    "PYTHONPATH",
    "PYTHONHOME",
    "PYTHONSTARTUP",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "DYLD_LIBRARY_PATH",
    "DYLD_INSERT_LIBRARIES",
    "PERL5LIB",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
)

#: The only variables copied from the parent process, when present.
INHERITED_VARS: tuple[str, ...] = (
    "HOME",
    "USER",
    "LOGNAME",
    "LANG",
    "LC_ALL",
    "TZ",
    "TMPDIR",
)

#: Baseline system path; the installation's own bin/ is prepended.
SYSTEM_PATH: tuple[str, ...] = ("/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin")


def build_tool_env(
    toolkit_root: Path | None = None,
    *,
    extra: dict[str, str] | None = None,
    parent: dict[str, str] | None = None,
) -> dict[str, str]:
    """Return a minimal, deterministic environment for an MD toolkit subprocess.

    `toolkit_root` is the AMBERHOME of the installation actually selected by the
    user. When it is None the caller is running a non-MD toolkit tool and only the
    baseline environment is produced.
    """
    source = os.environ if parent is None else parent
    env: dict[str, str] = {name: source[name] for name in INHERITED_VARS if name in source}

    # Deterministic, quiet, non-interactive output from CLI tools.
    env.setdefault("HOME", str(Path.home()))
    env["TERM"] = "dumb"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONNOUSERSITE"] = "1"

    path_entries: list[str] = []
    if toolkit_root is not None:
        root = Path(toolkit_root)
        env["AMBERHOME"] = str(root)
        path_entries.append(str(root / "bin"))
        lib = root / "lib"
        if lib.is_dir():
            env["LD_LIBRARY_PATH"] = str(lib)
    path_entries.extend(SYSTEM_PATH)
    env["PATH"] = os.pathsep.join(path_entries)

    if extra:
        env.update(extra)
    return env


def describe_inherited_pollution(parent: dict[str, str] | None = None) -> dict[str, str]:
    """Report which poisoned variables are set in the parent process.

    Used by the UI to explain *why* a user's manual terminal run may disagree
    with what TITAN produces.
    """
    source = os.environ if parent is None else parent
    return {name: source[name] for name in POISONED_VARS if source.get(name)}
