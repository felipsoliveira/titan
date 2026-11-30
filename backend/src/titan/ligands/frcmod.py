"""Reading frcmod files and, above all, reading what parmchk2 admitted.

parmchk2 always produces a file. Whether that file is trustworthy is written in
its own comments:

* `ATTN, need revision` — parmchk2 could not find or estimate the parameter and
  inserted a placeholder. Simulating with it is not a judgement call, it is an
  error, and TITAN blocks the build.
* `penalty score=  5.5` — the parameter was borrowed from a chemically similar
  but non-identical environment. Low penalties are routine; high ones deserve
  the user's attention.
* `Calculated with empirical approach` — estimated from a general rule rather
  than fitted data.
* `Using the default value` — a generic fallback, common for impropers.

tleap accepts all four without comment. That is precisely why they have to be
surfaced here.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic

Section = Literal["MASS", "BOND", "ANGLE", "DIHE", "IMPROPER", "NONBON", "LJEDIT", "HEADER"]

_SECTIONS: tuple[str, ...] = ("MASS", "BOND", "ANGLE", "DIHE", "IMPROPER", "NONBON", "LJEDIT")

_ATTN = re.compile(r"ATTN,?\s*need\s+revision", re.IGNORECASE)
_PENALTY = re.compile(r"penalty score\s*=\s*(?P<score>[\d.]+)", re.IGNORECASE)
_EMPIRICAL = re.compile(r"Calculated with empirical approach", re.IGNORECASE)
_DEFAULT_VALUE = re.compile(r"Using the default value", re.IGNORECASE)

#: parmchk2 penalties above this are worth a warning. The scale is unitless and
#: heuristic; 10 is the value the MD toolkit's own documentation treats as noteworthy.
PENALTY_WARNING_THRESHOLD = 10.0


class FrcmodEntry(BaseModel):
    """One parameter line, with the provenance parmchk2 recorded for it."""

    section: Section
    types: str = Field(description="The atom type combination, e.g. 'c1-os-p5'")
    line: str
    needs_revision: bool = False
    penalty: float | None = None
    empirical: bool = False
    default_value: bool = False

    @property
    def trustworthy(self) -> bool:
        return not self.needs_revision


class FrcmodFile(BaseModel):
    """A parsed frcmod, summarised by how much of it parmchk2 had to invent."""

    path: Path | None = None
    remark: str = ""
    entries: list[FrcmodEntry] = Field(default_factory=list)

    def of(self, section: Section) -> list[FrcmodEntry]:
        return [e for e in self.entries if e.section == section]

    @property
    def needs_revision(self) -> list[FrcmodEntry]:
        return [e for e in self.entries if e.needs_revision]

    @property
    def empirical(self) -> list[FrcmodEntry]:
        return [e for e in self.entries if e.empirical]

    @property
    def defaulted(self) -> list[FrcmodEntry]:
        return [e for e in self.entries if e.default_value]

    @property
    def high_penalty(self) -> list[FrcmodEntry]:
        return [
            e for e in self.entries if e.penalty and e.penalty >= PENALTY_WARNING_THRESHOLD
        ]

    @property
    def max_penalty(self) -> float | None:
        scores = [e.penalty for e in self.entries if e.penalty is not None]
        return max(scores) if scores else None

    @property
    def complete(self) -> bool:
        """No placeholder parameters: the file can be simulated with."""
        return not self.needs_revision


class FrcmodParseError(ValueError):
    pass


def read_frcmod(path: Path | str) -> FrcmodFile:
    path = Path(path)
    try:
        text = path.read_text(errors="replace")
    except OSError as exc:
        raise FrcmodParseError(f"cannot read {path}: {exc}") from exc
    parsed = parse_frcmod(text)
    parsed.path = path
    return parsed


def parse_frcmod(text: str) -> FrcmodFile:
    result = FrcmodFile()
    section: Section | None = None
    first_line = True

    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()

        if first_line:
            first_line = False
            if stripped.upper() not in _SECTIONS:
                result.remark = stripped
                continue

        if stripped.upper() in _SECTIONS:
            section = stripped.upper()  # type: ignore[assignment]
            continue
        if not stripped or section is None:
            continue

        result.entries.append(
            FrcmodEntry(
                section=section,
                types=stripped.split()[0] if stripped.split() else "",
                line=line,
                needs_revision=bool(_ATTN.search(line)),
                penalty=_penalty_of(line),
                empirical=bool(_EMPIRICAL.search(line)),
                default_value=bool(_DEFAULT_VALUE.search(line)),
            )
        )

    return result


def _penalty_of(line: str) -> float | None:
    match = _PENALTY.search(line)
    if match is None:
        return None
    try:
        return float(match.group("score"))
    except ValueError:
        return None


def check_frcmod(frcmod: FrcmodFile, *, label: str = "ligand") -> list[Diagnostic]:
    """Turn frcmod provenance into diagnostics."""
    diagnostics: list[Diagnostic] = []
    location = str(frcmod.path) if frcmod.path else label

    if attn := frcmod.needs_revision:
        diagnostics.append(
            Diagnostic(
                code="FRCMOD.NEEDS_REVISION",
                severity="error",
                title=f"{len(attn)} parameters are placeholders that parmchk2 could not fill",
                detail=(
                    "Lines marked 'ATTN, need revision' contain invented values. tleap will "
                    "accept them and the simulation will run, producing physically "
                    "meaningless results for those terms.\n\n"
                    + "\n".join(e.line.strip() for e in attn[:10])
                ),
                source="parmchk2",
                location=location,
                hint=(
                    "Supply the missing terms from a curated source, or reconsider the atom "
                    "typing that produced them."
                ),
                raw="\n".join(e.line for e in attn),
            )
        )

    if high := frcmod.high_penalty:
        diagnostics.append(
            Diagnostic(
                code="FRCMOD.HIGH_PENALTY",
                severity="warning",
                title=f"{len(high)} parameters were borrowed with a high penalty score",
                detail=(
                    "parmchk2 substituted parameters from a chemically different "
                    "environment.\n\n" + "\n".join(e.line.strip() for e in high[:10])
                ),
                source="parmchk2",
                location=location,
                hint=f"Scores at or above {PENALTY_WARNING_THRESHOLD:g} are worth reviewing.",
                raw="\n".join(e.line for e in high),
            )
        )

    if empirical := frcmod.empirical:
        diagnostics.append(
            Diagnostic(
                code="FRCMOD.EMPIRICAL",
                severity="info",
                title=f"{len(empirical)} parameters were estimated empirically",
                detail=(
                    "Derived from a general rule rather than fitted data. Normal for GAFF, "
                    "but relevant if these terms drive the behaviour you are studying.\n\n"
                    + "\n".join(e.line.strip() for e in empirical[:10])
                ),
                source="parmchk2",
                location=location,
            )
        )

    if not frcmod.entries:
        diagnostics.append(
            Diagnostic(
                code="FRCMOD.EMPTY",
                severity="info",
                title="The frcmod defines no parameters",
                detail=(
                    "Every parameter the molecule needs was already present in the base "
                    "force field. That is a good sign, not an error."
                ),
                source="parmchk2",
                location=location,
            )
        )

    return diagnostics
