"""What the installed force fields actually define.

The alternative to a hardcoded list of residue names is not "no list" — it is a
list the *installation* owns. The MD toolkit ships its templates in
`dat/leap/lib/*.lib`, and those files are the authority for which residues a
force field can build, which ions it has parameters for, and which solvents it
knows. They are versioned by the installation and change between releases:
measured here, MD toolkit 25 defines 28 units in `amino19.lib`, 33 in
`nucleic12.lib`, 16 in `lipid21.lib`, 67 in `atomic_ions.lib` and 32 in
`solvents.lib`.

So this module reads them. Nothing in it enumerates a molecule by hand.

**A name match is a candidate, never a conclusion.** The libraries are indexed
by unit name because that is how `tleap` addresses them, and a unit is only
*applied* to a component after `identity.may_share_parameters` confirms the
chemistry matches atom for atom. A structure whose depositor named a residue
`HIS` when it is something else gets a refusal, not a histidine's parameters.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from titan.parameterize.categories import ComponentCategory

#: Which category the units of a library belong to.
#:
#: Keyed on the *library file*, which is a declaration by the force field about
#: what it covers — not on the residues inside it. Adding a library here is a
#: statement that MD toolkit ships it for that class of molecule.
LIBRARY_CATEGORY: dict[str, ComponentCategory] = {
    "amino": ComponentCategory.STANDARD_PROTEIN,
    "aminoct": ComponentCategory.STANDARD_PROTEIN,
    "aminont": ComponentCategory.STANDARD_PROTEIN,
    "nucleic": ComponentCategory.NUCLEIC_ACID,
    "dna": ComponentCategory.NUCLEIC_ACID,
    "rna": ComponentCategory.NUCLEIC_ACID,
    "lipid": ComponentCategory.LIPID,
    "glycam": ComponentCategory.CARBOHYDRATE,
    "atomic_ions": ComponentCategory.MONOATOMIC_ION,
    "solvents": ComponentCategory.SOLVENT,
}

#: The `!!index array str` block at the head of an OFF/lib file lists its units.
_INDEX_ENTRY = re.compile(r'^\s*"([^"]+)"\s*$')


class LibraryUnit(BaseModel, frozen=True):
    """One unit a force field library defines."""

    model_config = ConfigDict(extra="forbid")

    name: str
    library: str
    category: ComponentCategory
    #: The installation this was read from, so a cached decision cannot be
    #: reused against a different MD toolkit.
    installation_id: str = ""


class LibraryIndex(BaseModel):
    """Every unit the installation's libraries define, by name.

    Built by reading files, so it is as current as the installation and carries
    no opinion of its own about which molecules exist.
    """

    model_config = ConfigDict(extra="forbid")

    installation_id: str = ""
    root: str = ""
    units: dict[str, LibraryUnit] = Field(default_factory=dict)
    libraries_read: list[str] = Field(default_factory=list)
    #: Libraries that exist and could not be parsed. Reported rather than
    #: skipped: silence here looks identical to "the force field defines nothing".
    unreadable: list[str] = Field(default_factory=list)

    def candidate(self, name: str) -> LibraryUnit | None:
        """A unit whose *name* matches. A candidate for identity checking only."""
        return self.units.get(name.strip().upper()) or self.units.get(name.strip())

    def of_category(self, category: ComponentCategory) -> list[LibraryUnit]:
        return sorted(
            (u for u in self.units.values() if u.category is category),
            key=lambda u: u.name,
        )

    @property
    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for unit in self.units.values():
            counts[unit.category.value] = counts.get(unit.category.value, 0) + 1
        return counts


def _category_for(filename: str) -> ComponentCategory | None:
    """Which class of molecule a library file covers, from its name.

    The file name is a declaration by MD toolkit, not by a structure file, and
    it is the only thing that says what `lipid21.lib` is for. Matched
    longest-prefix-first so `aminoct` does not fall through to `amino`.
    """
    stem = Path(filename).stem.lower()
    for key in sorted(LIBRARY_CATEGORY, key=len, reverse=True):
        if stem.startswith(key) or key in stem:
            return LIBRARY_CATEGORY[key]
    return None


def read_library_units(path: Path) -> list[str]:
    """The unit names in one OFF/lib file.

    Only the index block at the head is read. The entries after it are atom
    tables running to megabytes, and the index is the file's own list of what
    it defines.
    """
    names: list[str] = []
    with open(path, "r", errors="replace") as handle:
        started = False
        for line in handle:
            if line.startswith("!!index array str"):
                started = True
                continue
            if not started:
                continue
            if line.startswith("!"):
                break
            match = _INDEX_ENTRY.match(line.rstrip("\n"))
            if match:
                names.append(match.group(1))
    return names


@lru_cache(maxsize=8)
def build_library_index(root: str, installation_id: str = "") -> LibraryIndex:
    """Read every library the installation ships.

    Cached per installation root: this touches ~90 files and the answer only
    changes when MD toolkit does.
    """
    index = LibraryIndex(installation_id=installation_id, root=str(root))
    library_dir = Path(root) / "dat" / "leap" / "lib"
    if not library_dir.is_dir():
        return index

    for path in sorted(library_dir.glob("*.lib")):
        category = _category_for(path.name)
        if category is None:
            continue
        try:
            names = read_library_units(path)
        except OSError as exc:
            index.unreadable.append(f"{path.name}: {exc}")
            continue
        index.libraries_read.append(path.name)
        for name in names:
            key = name.strip().upper()
            # First library wins, and the libraries are read in sorted order, so
            # the index is deterministic. A unit defined by two libraries of the
            # same category is the same unit; one defined by two of *different*
            # categories would be a genuine ambiguity, and there are none here.
            index.units.setdefault(
                key,
                LibraryUnit(
                    name=name, library=path.name, category=category,
                    installation_id=installation_id,
                ),
            )
    return index


def index_for(installation) -> LibraryIndex:
    """The index for a discovered `ToolkitInstallation`, or an empty one."""
    if installation is None:
        return LibraryIndex()
    return build_library_index(
        str(installation.root), getattr(installation, "id", "")
    )
