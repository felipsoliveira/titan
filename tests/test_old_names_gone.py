"""No mention of "amber" in what the repository tracks, except the technical names the code cannot do without.

TITAN began under another name and sat on top of the AMBER molecular-dynamics tools. The product is TITAN and the
public repository must say so everywhere; this test is what keeps it so. It reads every tracked text file, takes
away the allowlisted names below, and fails on any "amber" that is left, in a file *name* or in its contents.

What stays, and why. Each is a name that something outside this repository defines, so changing it would break the
call rather than rebrand it:

* `antechamber`, `pdb4amber`             — executables the toolkit ships (antechamber merely contains the letters)
* `parmed.amber`                          — a module of the third-party ParmEd package
* `SaveAmberParm`, `LoadAmberParams`     — commands of the `tleap` language
* `AMBERHOME`                             — the variable `tleap` reads to find its own libraries
* `ambertools`                            — the conda package name in an environment file
* `lambert`                               — Lambert shading, a different word altogether

The one file allowed to name the old product is `titan/legacy.py` (and its test): it is how an installation that
predates the rename still finds its data. Nothing else may.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: technical names defined outside this repository (case-insensitive prefix match is NOT used: exact tokens)
ALLOWED_CI = re.compile(
    r"antechamber|pdb4amber|parmed\.amber(?: import AmberMask)?|SaveAmberParm|LoadAmberParams|LoadAmberPrep|AMBERHOME|AMBER_PREFIX"
    r"|amber\.sh|lambert|(?-i:(?<![A-Za-z])ambertools(?![A-Za-z]))",   # last: the conda package name, lower case only
    re.IGNORECASE,
)

#: files that may name the old product, because their job is to find what the old product left behind
LEGACY_FILES = {
    "tests/test_discovery_names.py",
    "backend/src/titan/legacy.py",
    "tests/test_legacy_migration.py",
    "tests/test_old_names_gone.py",
}

#: not source: generated, vendored or binary
SKIP_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico", ".icns", ".woff", ".woff2", ".ttf", ".pdf",
                 ".gz", ".zip", ".mp4", ".webm", ".cif", ".pdb", ".npz", ".npy", ".bin", ".blend"}


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [p for p in out.decode().split("\0") if p]


#: names an outside tool defines that only ONE file needs, allowed in that file and nowhere else
ALLOWED_IN = {
    # how the real toolkit's install folders are named (`amber25`, `/opt/amber`), so they can be found
    "backend/src/titan/environment/discovery.py": re.compile(r"amber(?:\*|\d{2}|<major>)|/amber\b|\(\?:amber\|"),
    # antechamber's `-at` option: "amber" is the name of its classic atom-type set
    "backend/src/titan/domain/parameters.py": re.compile(r'"amber"'),
}


def hits(text: str, path: str = "") -> list[str]:
    scrubbed = ALLOWED_CI.sub("", text)
    if path in ALLOWED_IN:
        scrubbed = ALLOWED_IN[path].sub("", scrubbed)
    return re.findall(r"(?i)[\w./-]*amber[\w./-]*", scrubbed)


def test_no_tracked_path_says_amber():
    bad = [p for p in tracked() if p not in LEGACY_FILES and hits(p)]
    assert not bad, f"{len(bad)} tracked paths still say amber:\n" + "\n".join(bad[:30])


def test_no_tracked_file_says_amber():
    offenders: dict[str, list[str]] = {}
    for path in tracked():
        if path in LEGACY_FILES or Path(path).suffix.lower() in SKIP_SUFFIXES:
            continue
        file = ROOT / path
        if not file.is_file():
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        found = hits(text, path)
        if found:
            offenders[path] = found
    total = sum(len(v) for v in offenders.values())
    sample = "\n".join(f"  {p}: {sorted(set(v))[:4]}" for p, v in list(offenders.items())[:25])
    assert not offenders, f"{total} mentions of amber in {len(offenders)} files, e.g.\n{sample}"
