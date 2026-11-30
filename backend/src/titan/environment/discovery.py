"""Discovery and capability probing of MD toolkit installations.

Design rule: **capabilities over versions**. The MD toolkit does not expose a
reliable version string — on this very workstation the conda MD toolkit 23.6
ships an `antechamber` that announces itself as "22.0", and the source-built
toolkit-25 prints no version at all. Hardcoding a version table would therefore be
wrong on day one.

Instead we read what the installation actually provides: the `leaprc` catalog,
the solvent boxes in `solvents.lib`, the ion parameter sets in `dat/leap/parm`,
and which executables exist. The GUI offers exactly those options, so the app
stays correct across MD toolkit releases it has never seen.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic

InstallKind = Literal["conda", "source", "unknown"]

#: Tools without which the pipeline cannot run at all.
REQUIRED_TOOLS: tuple[str, ...] = ("tleap", "antechamber", "parmchk2", "pdb4amber")

#: Tools that unlock optional modules; absence is reported, not fatal.
OPTIONAL_TOOLS: tuple[str, ...] = (
    "sqm",
    "propka3",
    "pdb4amber",
    "cpptraj",
    "ambpdb",
    "ambmask",
    "reduce",
    "packmol-memgen",
    "MMPBSA.py",
)

#: MD engines. `pmemd` and its CUDA builds are licensed separately from
#: MD toolkit and are never bundled — we only detect what the user installed.
ENGINES: tuple[str, ...] = (
    "sander",
    "sander.MPI",
    "pmemd",
    "pmemd.MPI",
    "pmemd.cuda",
    "pmemd.cuda.MPI",
)

_LEAPRC_CATEGORIES: tuple[tuple[str, str], ...] = (
    ("protein.", "protein"),
    ("DNA.", "dna"),
    ("RNA.", "rna"),
    ("water.", "water"),
    ("GLYCAM", "carbohydrate"),
    ("lipid", "lipid"),
    ("gaff", "small_molecule"),
    ("phos", "modification"),
    ("mimetic.", "modification"),
    ("fluorine.", "modification"),
)


class ForceFieldEntry(BaseModel):
    """One `leaprc` file exposed by an installation."""

    leaprc: str = Field(description="Name as passed to `source`, e.g. 'leaprc.protein.ff19SB'")
    label: str = Field(description="Short name for the UI, e.g. 'ff19SB'")
    category: str = Field(description="protein | water | dna | rna | small_molecule | ...")
    deprecated: bool = False


class Capabilities(BaseModel):
    """Everything an installation can actually do, read from its data files."""

    force_fields: list[ForceFieldEntry] = Field(default_factory=list)
    solvent_boxes: list[str] = Field(default_factory=list)
    ion_parameter_sets: list[str] = Field(default_factory=list)

    def by_category(self, category: str) -> list[ForceFieldEntry]:
        return [f for f in self.force_fields if f.category == category]

    def has_leaprc(self, leaprc: str) -> bool:
        return any(f.leaprc == leaprc for f in self.force_fields)

    def has_solvent_box(self, box: str) -> bool:
        return box.upper() in {b.upper() for b in self.solvent_boxes}


class ToolkitInstallation(BaseModel):
    """A validated MD toolkit root directory."""

    id: str = Field(description="Stable short hash of the resolved root path")
    root: Path
    kind: InstallKind
    version: str | None = None
    version_source: str = Field(
        default="unknown", description="How the version was determined, for provenance"
    )
    tools: dict[str, Path] = Field(default_factory=dict)
    engines: dict[str, Path] = Field(default_factory=dict)
    capabilities: Capabilities = Field(default_factory=Capabilities)
    issues: list[Diagnostic] = Field(default_factory=list)

    @property
    def usable(self) -> bool:
        return all(tool in self.tools for tool in REQUIRED_TOOLS)

    @property
    def has_md_engine(self) -> bool:
        return bool(self.engines)

    @property
    def display_name(self) -> str:
        version = self.version or "unknown version"
        return f"MD toolkit {version} ({self.kind}) — {self.root}"

    def tool(self, name: str) -> Path:
        """Resolve an executable by name.

        `tools` and `engines` are kept apart for reporting — an installation
        without `pmemd` can still prepare systems — but both are executables and
        both are run the same way. Looking only in `tools` made every MD engine
        unreachable to the runner.
        """
        found = self.tools.get(name) or self.engines.get(name)
        if found is not None:
            return found
        available = sorted({*self.tools, *self.engines})
        raise LookupError(
            f"{name!r} is not available in {self.display_name}. "
            f"Available: {', '.join(available)}"
        )


def _install_id(root: Path) -> str:
    return hashlib.sha256(str(root.resolve()).encode()).hexdigest()[:12]


def _label_for(leaprc: str) -> str:
    label = leaprc.removeprefix("leaprc.")
    for prefix in ("protein.", "water.", "DNA.", "RNA."):
        label = label.removeprefix(prefix)
    return label


def _category_for(leaprc: str) -> str:
    stem = leaprc.removeprefix("leaprc.")
    for marker, category in _LEAPRC_CATEGORIES:
        if stem.startswith(marker):
            return category
    return "other"


def read_capabilities(root: Path) -> Capabilities:
    """Read the force field, solvent and ion catalogs from an installation."""
    caps = Capabilities()
    leap = root / "dat" / "leap"

    cmd_dir = leap / "cmd"
    if cmd_dir.is_dir():
        for path in sorted(cmd_dir.glob("leaprc.*")):
            if path.is_file():
                caps.force_fields.append(
                    ForceFieldEntry(
                        leaprc=path.name,
                        label=_label_for(path.name),
                        category=_category_for(path.name),
                    )
                )
        old_dir = cmd_dir / "oldff"
        if old_dir.is_dir():
            for path in sorted(old_dir.glob("leaprc.*")):
                if path.is_file():
                    caps.force_fields.append(
                        ForceFieldEntry(
                            leaprc=f"oldff/{path.name}",
                            label=_label_for(path.name),
                            category=_category_for(path.name),
                            deprecated=True,
                        )
                    )

    solvents = leap / "lib" / "solvents.lib"
    if solvents.is_file():
        text = solvents.read_text(errors="replace")
        caps.solvent_boxes = sorted(set(re.findall(r'"([A-Z0-9]+BOX)"', text)))

    parm_dir = leap / "parm"
    if parm_dir.is_dir():
        caps.ion_parameter_sets = sorted(
            p.name for p in parm_dir.glob("frcmod.ion*") if p.is_file()
        )

    return caps


def _detect_version(root: Path) -> tuple[InstallKind, str | None, str]:
    """Determine install kind and version, preferring package metadata."""
    conda_meta = root / "conda-meta"
    if conda_meta.is_dir():
        for meta in sorted(conda_meta.glob("ambertools-*.json")):
            try:
                data = json.loads(meta.read_text())
            except (OSError, ValueError):
                continue
            version = data.get("version")
            if version:
                return "conda", str(version), f"conda-meta/{meta.name}"
        # A conda prefix without an ambertools package: MD toolkit was built
        # into the prefix by hand. Fall through to the source heuristics.

    toolkit_sh = root / "amber.sh"
    if toolkit_sh.is_file():
        text = toolkit_sh.read_text(errors="replace")
        match = re.search(r"configured on (\d{4}-\d{2}-\d{2})", text)
        configured = match.group(1) if match else None
        # Source trees are conventionally named amber<major> / ambertools<major>.
        name_match = re.search(r"(?:amber|ambertools)[_-]?(\d{2})", root.name, re.IGNORECASE)
        if name_match:
            return "source", name_match.group(1), f"directory name (built {configured or '?'})"
        if configured:
            return "source", None, f"amber.sh built {configured}"
        return "source", None, "amber.sh present"

    return "unknown", None, "no metadata found"


def probe(root: Path | str) -> ToolkitInstallation | None:
    """Validate and describe a candidate MD toolkit root, or return None."""
    root = Path(root).expanduser()
    try:
        root = root.resolve(strict=True)
    except (OSError, RuntimeError):
        return None

    bin_dir = root / "bin"
    if not (bin_dir / "tleap").is_file():
        return None

    kind, version, version_source = _detect_version(root)
    issues: list[Diagnostic] = []

    tools: dict[str, Path] = {}
    for name in (*REQUIRED_TOOLS, *OPTIONAL_TOOLS):
        candidate = bin_dir / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            tools[name] = candidate

    for name in REQUIRED_TOOLS:
        if name not in tools:
            issues.append(
                Diagnostic(
                    code="ENV.MISSING_TOOL",
                    severity="error",
                    title=f"{name} not found",
                    detail=f"{root / 'bin' / name} is missing or not executable.",
                    source="environment.discovery",
                    location=str(root),
                    hint="This installation cannot run the full preparation pipeline.",
                )
            )

    engines: dict[str, Path] = {}
    for name in ENGINES:
        candidate = bin_dir / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            engines[name] = candidate

    if not engines:
        issues.append(
            Diagnostic(
                code="ENV.NO_MD_ENGINE",
                severity="info",
                title="No MD engine detected",
                detail=(
                    "System preparation (topology and coordinates) works, but no "
                    "sander/pmemd binary was found to run the simulation."
                ),
                source="environment.discovery",
                location=str(root),
                hint="pmemd ships with the licensed MD toolkit distribution, separate from MD toolkit.",
            )
        )

    capabilities = read_capabilities(root)
    if not capabilities.force_fields:
        issues.append(
            Diagnostic(
                code="ENV.NO_FORCE_FIELDS",
                severity="error",
                title="No leaprc files found",
                detail=f"{root / 'dat' / 'leap' / 'cmd'} is empty or unreadable.",
                source="environment.discovery",
                location=str(root),
                hint="The installation looks incomplete; AMBERHOME may point at the wrong prefix.",
            )
        )

    return ToolkitInstallation(
        id=_install_id(root),
        root=root,
        kind=kind,
        version=version,
        version_source=version_source,
        tools=tools,
        engines=engines,
        capabilities=capabilities,
        issues=issues,
    )


def candidate_roots(parent: dict[str, str] | None = None) -> list[Path]:
    """Collect plausible MD toolkit roots without executing anything."""
    source = os.environ if parent is None else parent
    candidates: list[Path] = []

    def add(path: Path | str | None) -> None:
        if path is None:
            return
        p = Path(path).expanduser()
        if p not in candidates:
            candidates.append(p)

    add(source.get("AMBERHOME"))
    add(source.get("AMBER_PREFIX"))

    # Any tleap reachable through PATH implies its prefix is a root.
    for entry in source.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        tleap = Path(entry) / "tleap"
        if tleap.is_file():
            add(Path(entry).parent)

    # A tleap resolvable by the current shell, in case PATH scanning missed it.
    which = shutil.which("tleap", path=source.get("PATH"))
    if which:
        add(Path(which).parent.parent)

    home = Path(source.get("HOME", str(Path.home())))
    for pattern in (
        "miniforge3",
        "miniconda3",
        "anaconda3",
        "mambaforge",
        "amber*",
        "Documents/ambertools/amber*",
        "Documents/amber*",
    ):
        candidates.extend(p for p in sorted(home.glob(pattern)) if p.is_dir())

    # Conda environments frequently hold their own MD toolkit.
    for base in ("miniforge3", "miniconda3", "anaconda3", "mambaforge"):
        envs = home / base / "envs"
        if envs.is_dir():
            candidates.extend(p for p in sorted(envs.iterdir()) if p.is_dir())

    for path in ("/opt/amber", "/usr/local/amber", "/opt/ambertools"):
        add(path)

    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            continue
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def discover(parent: dict[str, str] | None = None) -> list[ToolkitInstallation]:
    """Find every usable MD toolkit installation, best first.

    Ranking prefers complete installations, then those with an MD engine, then
    higher versions. The user always sees the full list and can override — we
    rank, we do not decide.
    """
    found: dict[str, ToolkitInstallation] = {}
    for root in candidate_roots(parent):
        installation = probe(root)
        if installation is not None:
            found.setdefault(installation.id, installation)

    def rank(inst: ToolkitInstallation) -> tuple[int, int, float]:
        try:
            numeric = float(re.sub(r"[^0-9.]", "", inst.version or "") or 0)
        except ValueError:
            numeric = 0.0
        return (int(inst.usable), int(inst.has_md_engine), numeric)

    return sorted(found.values(), key=rank, reverse=True)
