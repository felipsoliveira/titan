"""Ions and simple cofactors — a route that never touches antechamber.

Mg²⁺ is not a small molecule. Running it through the GAFF pipeline is not merely
wasteful, it is wrong: AM1-BCC has nothing to fit, and the result would discard
the carefully derived Li/Merz parameters that already exist for exactly this ion
in exactly the water model being used.

So ions get their own resolver. It answers three questions:

1. Is this residue an ion the installation already knows? (read from
   `atomic_ions.lib`, which states element and formal charge authoritatively)
2. Is it already covered by the water model's leaprc, or does it need an extra
   frcmod?
3. Which tuning of the Li/Merz set is being used, and was that a choice or a
   default?

The last one matters. `leaprc.water.tip3p` silently loads the 12-6 "normal
usage" set. A user who wants the ion-oxygen-distance set for a catalytic metal
must load it explicitly — and TITAN records that they did.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic

IonTuning = Literal["126", "1264", "hfe", "iod"]

_TUNING_DESCRIPTIONS: dict[IonTuning, str] = {
    "126": "12-6 Lennard-Jones, balanced for general use",
    "1264": "12-6-4, adds charge-induced dipole; better free energies, more expensive",
    "hfe": "12-6 tuned to reproduce hydration free energies",
    "iod": "12-6 tuned to reproduce ion-oxygen distances; favoured for coordination geometry",
}

#: Water models whose ion sets use the combined `ionslm_<tuning>_<water>` naming.
_COMBINED_FAMILY = ("opc", "opc3", "fb3", "fb4")

_ATOM_ENTRY = re.compile(r'^!entry\.(?P<name>\S+)\.unit\.atoms table')
_ATOM_ROW = re.compile(
    r'^\s*"(?P<name>[^"]+)"\s+"(?P<type>[^"]+)"\s+\S+\s+\S+\s+\S+\s+\S+\s+'
    r'(?P<element>-?\d+)\s+(?P<charge>-?[\d.]+)'
)

_ELEMENT_SYMBOLS = {
    1: "H", 3: "Li", 4: "Be", 9: "F", 11: "Na", 12: "Mg", 13: "Al", 17: "Cl",
    19: "K", 20: "Ca", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe", 27: "Co",
    28: "Ni", 29: "Cu", 30: "Zn", 35: "Br", 37: "Rb", 38: "Sr", 39: "Y",
    46: "Pd", 47: "Ag", 48: "Cd", 49: "In", 50: "Sn", 53: "I", 55: "Cs",
    56: "Ba", 57: "La", 58: "Ce", 59: "Pr", 60: "Nd", 62: "Sm", 63: "Eu",
    64: "Gd", 65: "Tb", 66: "Dy", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu",
    72: "Hf", 78: "Pt", 80: "Hg", 81: "Tl", 82: "Pb", 88: "Ra", 90: "Th",
    92: "U", 94: "Pu", 40: "Zr", 2: "He",
}


class IonSpecies(BaseModel):
    """One ion the installation's library defines."""

    residue_name: str = Field(description="Unit name in atomic_ions.lib, e.g. 'MG'")
    atom_type: str = Field(description="Force field type, e.g. 'Mg2+'")
    atomic_number: int
    formal_charge: int

    @property
    def element(self) -> str:
        return _ELEMENT_SYMBOLS.get(self.atomic_number, f"Z{self.atomic_number}")

    @property
    def valence_class(self) -> Literal["monovalent", "divalent", "higher"]:
        magnitude = abs(self.formal_charge)
        if magnitude <= 1:
            return "monovalent"
        if magnitude == 2:
            return "divalent"
        return "higher"

    @property
    def label(self) -> str:
        sign = "+" if self.formal_charge > 0 else ""
        return f"{self.element}{sign}{self.formal_charge}"


class IonResolution(BaseModel):
    """What to do about the ions found in a structure."""

    recognised: list[IonSpecies] = Field(default_factory=list)
    unrecognised: list[str] = Field(default_factory=list)
    tuning: IonTuning = "126"
    extra_frcmod: list[str] = Field(default_factory=list)
    covered_by_water_leaprc: bool = True
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def residue_names(self) -> set[str]:
        return {ion.residue_name for ion in self.recognised}


def read_ion_catalog(toolkit_root: Path) -> dict[str, IonSpecies]:
    """Read the ion definitions an installation actually ships."""
    library = Path(toolkit_root) / "dat" / "leap" / "lib" / "atomic_ions.lib"
    if not library.is_file():
        return {}

    catalog: dict[str, IonSpecies] = {}
    pending: str | None = None
    for line in library.read_text(errors="replace").splitlines():
        entry = _ATOM_ENTRY.match(line)
        if entry:
            pending = entry.group("name")
            continue
        if pending is None:
            continue
        if line.startswith("!"):
            pending = None
            continue
        row = _ATOM_ROW.match(line)
        if row:
            try:
                catalog[pending] = IonSpecies(
                    residue_name=pending,
                    atom_type=row.group("type"),
                    atomic_number=int(row.group("element")),
                    formal_charge=round(float(row.group("charge"))),
                )
            except ValueError:
                pass
        pending = None
    return catalog


def ion_frcmod_candidates(water_key: str, tuning: IonTuning) -> list[str]:
    """Names the requested tuning could have, for this water model.

    Two naming families coexist in MD toolkit: the older split sets
    (`ions1lm_*` monovalent, `ions234lm_*` multivalent) for TIP3P, SPC/E and
    TIP4P-Ew, and a single combined set (`ionslm_*`) for OPC, OPC3 and the
    ForceBalance waters. Rather than encode which is which, both are offered and
    filtered against the installation's catalog.
    """
    water = water_key.lower()
    if water in _COMBINED_FAMILY:
        return [f"frcmod.ionslm_{tuning}_{water}"]
    return [
        f"frcmod.ions234lm_{tuning}_{water}",
        f"frcmod.ions1lm_{tuning}_{water}",
    ]


class IonParameterResolver:
    """Selects ion parameters for a structure, given an installation."""

    def __init__(self, toolkit_root: Path, capabilities, water_key: str) -> None:
        self.toolkit_root = Path(toolkit_root)
        self.capabilities = capabilities
        self.water_key = water_key
        self.catalog = read_ion_catalog(self.toolkit_root)

    def is_ion(self, residue_name: str) -> bool:
        return residue_name in self.catalog or residue_name.upper() in self.catalog

    def species(self, residue_name: str) -> IonSpecies | None:
        return self.catalog.get(residue_name) or self.catalog.get(residue_name.upper())

    def resolve(
        self,
        residue_names: list[str],
        *,
        tuning: IonTuning = "126",
        tuning_was_chosen: bool = False,
    ) -> IonResolution:
        resolution = IonResolution(tuning=tuning)
        available = set(getattr(self.capabilities, "ion_parameter_sets", []) or [])

        for name in dict.fromkeys(residue_names):
            species = self.species(name)
            if species is None:
                resolution.unrecognised.append(name)
            else:
                resolution.recognised.append(species)

        if resolution.unrecognised:
            resolution.diagnostics.append(
                Diagnostic(
                    code="ION.UNRECOGNISED",
                    severity="error",
                    title=f"{len(resolution.unrecognised)} residues are not ions this "
                    "installation defines",
                    detail=(
                        "Treated as ions by the caller, but absent from atomic_ions.lib: "
                        + ", ".join(resolution.unrecognised)
                    ),
                    source="ligands.ions",
                    hint="If they are ligands or cofactors, route them to parameterisation.",
                )
            )

        if not resolution.recognised:
            return resolution

        if tuning != "126" or tuning_was_chosen:
            candidates = ion_frcmod_candidates(self.water_key, tuning)
            found = [name for name in candidates if name in available]
            if found:
                resolution.extra_frcmod = found
                resolution.covered_by_water_leaprc = False
                resolution.diagnostics.append(
                    Diagnostic(
                        code="ION.TUNING_SELECTED",
                        severity="info",
                        title=f"Using the {tuning} ion set for {self.water_key}",
                        detail=(
                            f"{_TUNING_DESCRIPTIONS[tuning]}. Loaded after the water model's "
                            f"leaprc, so it overrides the default: {', '.join(found)}."
                        ),
                        source="ligands.ions",
                    )
                )
            else:
                resolution.diagnostics.append(
                    Diagnostic(
                        code="ION.TUNING_UNAVAILABLE",
                        severity="error",
                        title=f"No {tuning} ion set exists for the {self.water_key} water model",
                        detail=(
                            "Looked for: "
                            + ", ".join(candidates)
                            + ". Ion parameters are fitted per water model and cannot be "
                            "transferred between them."
                        ),
                        source="ligands.ions",
                        hint=(
                            "Choose a different tuning, or a water model the set was "
                            "derived for."
                        ),
                    )
                )

        multivalent = [i for i in resolution.recognised if i.valence_class != "monovalent"]
        if multivalent:
            resolution.diagnostics.append(
                Diagnostic(
                    code="ION.NONBONDED_MODEL",
                    severity="info" if tuning_was_chosen else "warning",
                    title=(
                        f"{len(multivalent)} multivalent ions use a non-bonded model: "
                        + ", ".join(sorted({i.label for i in multivalent}))
                    ),
                    detail=(
                        "Li/Merz non-bonded parameters reproduce bulk properties well, but "
                        "do not enforce coordination geometry. A catalytic metal held by "
                        "specific protein contacts may drift or exchange ligands.\n\n"
                        f"Current tuning: {tuning} — {_TUNING_DESCRIPTIONS[tuning]}."
                    ),
                    source="ligands.ions",
                    hint=(
                        "For a structural or catalytic metal centre, consider the iod "
                        "tuning, the 12-6-4 model, or a bonded model built with MCPB.py."
                    ),
                )
            )

        return resolution


def classify_residues(
    residue_names: list[str], resolver: IonParameterResolver
) -> tuple[list[str], list[str]]:
    """Split residue names into (ions, non-ions).

    The guard that keeps Mg²⁺ out of antechamber: routing asks this first, and
    anything the ion catalog claims never reaches the small-molecule path.
    """
    ions: list[str] = []
    others: list[str] = []
    for name in residue_names:
        (ions if resolver.is_ion(name) else others).append(name)
    return ions, others
