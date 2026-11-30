"""Non-bonded overlaps, and who is allowed to move to fix them.

A freshly built system has atoms placed on top of each other; minimisation is
what resolves them. That is normal and is not, by itself, worth saying.

What is worth saying is *which side can move*. A positional restraint fixes one
half of the system, and a clash between a restrained atom and a free one can
only be resolved by the free one travelling the whole distance. When the free
one is a catalytic metal, "minimisation resolved it" can mean the metal left its
site. When **both** atoms are restrained, minimisation cannot resolve it at all:
the force stays, and the run starts from a state no gradient step can improve.

So this module finds the overlaps and crosses them with the restraint:

    overlap pairs  x  restraint selection  ->  who may move

It does not decide what to do about them. Adding a distance restraint between a
metal and its ligand is a bonded-model decision — MCPB, coordination geometry,
experimental distances — and is not something to infer from one short contact.
This reports; the chemistry stays with the person.

Two things make the search correct rather than merely fast:

  * **Bonded pairs are excluded.** Every covalent bond is 1.0-1.6 A. Without
    excluding 1-2 and 1-3 neighbours, a clean structure reports ~275,000
    "overlaps" and the real ones are invisible in the noise.
  * **The search is periodic.** An atom at one face and its partner at the
    opposite face are neighbours. A KD-tree on raw coordinates does not know
    that, so the boundary region is replicated as a thin ghost shell before the
    tree is built.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Literal

import numpy as np
from pydantic import BaseModel, Field

if TYPE_CHECKING:  # pragma: no cover - types only
    from titan.trajectory.imaging import UnitCell

#: The widest separation any pair can be flagged at. A search bound, not the
#: test: the actual test is element-aware and always stricter than this.
OVERLAP_RADIUS_ANGSTROM = 2.6

#: van der Waals radii, in A. Bondi, with the usual 1.1 for hydrogen.
VDW_RADII: dict[str, float] = {
    "H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80,
    "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98, "MG": 1.73, "NA": 2.27,
    "K": 2.75, "CA": 2.31, "ZN": 1.39, "MN": 1.73, "FE": 1.70, "CU": 1.40,
}
DEFAULT_VDW_RADIUS = 1.7

#: A contact counts as an overlap below this fraction of the summed vdW radii.
#:
#: A flat cutoff cannot work. At 1.8 A it flags every hydrogen bond — H...O in
#: water is 1.8-2.0 A — and on solvated PfPK2 that produced 22,512 "overlaps"
#: between waters, which is a description of the hydrogen-bond network rather
#: than a finding. Scaling by radius separates them:
#:
#:     H + O = 2.62 A;  0.6 x 2.62 = 1.57 A   -> an H-bond at 1.9 A passes
#:     C + C = 3.40 A;  0.6 x 3.40 = 2.04 A   -> two carbons at 2.0 A do not
#:
#: 0.6 is chosen to sit below every hydrogen bond and above every real clash.
CLASH_FRACTION = 0.6

#: How far along the bond graph two atoms may be and still be exempt.
#:
#: 1-2 is the bond itself and 1-3 is the angle; both are geometrically fixed at
#: distances that would otherwise read as overlaps. 1-4 is a torsion and *can*
#: be a genuine clash — an eclipsed conformation is a real strain — so it is not
#: excluded.
BONDED_EXCLUSION_DEPTH = 2

#: Which side of an overlap is free to move.
ResolutionFreedom = Literal["both_mobile", "one_restrained", "both_restrained"]


class Overlap(BaseModel, frozen=True):
    """Two non-bonded atoms closer than they can chemically be."""

    first_topology_atom_index: int
    second_topology_atom_index: int
    distance_angstrom: float
    #: What the pair's own threshold was, so the number can be judged. Two
    #: carbons at 2.0 A and an H...O at 2.0 A are not the same contact.
    threshold_angstrom: float = 0.0

    first_label: str = ""
    second_label: str = ""
    first_category: str = ""
    second_category: str = ""

    #: Filled in by `classify_overlaps`. Before that, nothing is claimed.
    first_restrained: bool | None = None
    second_restrained: bool | None = None
    freedom: ResolutionFreedom | None = None
    across_boundary: bool = False

    @property
    def mobile_labels(self) -> list[str]:
        """The side that has to absorb the correction."""
        labels = []
        if self.first_restrained is False:
            labels.append(self.first_label)
        if self.second_restrained is False:
            labels.append(self.second_label)
        return labels

    def describe(self) -> str:
        text = (
            f"{self.first_label} — {self.second_label}: "
            f"{self.distance_angstrom:.2f} Å"
            + (f" (limit {self.threshold_angstrom:.2f} Å)"
               if self.threshold_angstrom else "")
        )
        if self.freedom == "both_restrained":
            return text + " (both restrained; neither can move)"
        if self.freedom == "one_restrained":
            return text + f" (only {', '.join(self.mobile_labels)} can move)"
        if self.freedom == "both_mobile":
            return text + " (both free to move)"
        return text


class OverlapReport(BaseModel):
    """Every overlap found, and how the restraint constrains its resolution."""

    cutoff_angstrom: float = OVERLAP_RADIUS_ANGSTROM
    overlaps: list[Overlap] = Field(default_factory=list)
    atoms_searched: int = 0
    periodic: bool = False
    #: Present so an empty list can be read correctly. No search is different
    #: from a search that found nothing.
    searched: bool = False
    #: Whether the restraint cross-reference has been applied.
    classified: bool = False

    def by_freedom(self, freedom: ResolutionFreedom) -> list[Overlap]:
        return [o for o in self.overlaps if o.freedom == freedom]

    @property
    def blocking(self) -> list[Overlap]:
        """Both sides restrained: minimisation has no move available."""
        return self.by_freedom("both_restrained")

    def describe(self) -> str:
        if not self.searched:
            return "overlaps were not searched for"
        if not self.overlaps:
            return f"no non-bonded contact under {self.cutoff_angstrom:g} Å"
        lines = [f"{len(self.overlaps)} overlaps under {self.cutoff_angstrom:g} Å"]
        lines += [f"  {o.describe()}" for o in self.overlaps[:10]]
        return "\n".join(lines)


def _radius(atom) -> float:
    symbol = (atom.element_name or "").upper().strip()
    return VDW_RADII.get(symbol, DEFAULT_VDW_RADIUS)


def _atom_label(atom) -> str:
    return f"{atom.name.strip()} of {atom.residue.name.strip()} {atom.residue.idx + 1}"


def _bonded_within(structure, depth: int) -> set[tuple[int, int]]:
    """Pairs within `depth` bonds of each other, as sorted index tuples.

    Breadth-first over the bond graph. The alternative — trusting ParmEd's
    `dihedrals`/`angles` lists — misses pairs in a topology built without them,
    and a missing exclusion turns a bond into a reported clash.
    """
    adjacency: dict[int, set[int]] = {}
    for bond in structure.bonds:
        a, b = bond.atom1.idx, bond.atom2.idx
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)

    excluded: set[tuple[int, int]] = set()
    for start, neighbours in adjacency.items():
        frontier = {start}
        seen = {start}
        for _ in range(depth):
            frontier = {
                other
                for node in frontier
                for other in adjacency.get(node, ())
                if other not in seen
            }
            seen |= frontier
            for other in frontier:
                excluded.add((start, other) if start < other else (other, start))
    return excluded


def _ghosted(xyz: np.ndarray, cell: "UnitCell | None", cutoff: float):
    """Coordinates plus a thin shell of periodic replicas near the boundary.

    A KD-tree does not know the box wraps. Replicating only the atoms within
    `cutoff` of a face is enough and is cheap: at 1.8 A in a 158 A cell that is
    a few percent of the system, against 27x for replicating everything.

    Returns the padded coordinates and, for each row, which original atom it is.
    """
    if cell is None:
        return xyz, np.arange(len(xyz)), np.zeros(len(xyz), dtype=bool)

    vectors = np.asarray(cell.vectors, dtype="f8")
    inverse = np.linalg.inv(vectors)
    fractional = xyz @ inverse

    # How far, in fractional units, `cutoff` reaches along each axis. Uses the
    # perpendicular width, which is what matters in a non-orthogonal cell.
    volume = abs(np.linalg.det(vectors))
    widths = np.array(
        [
            volume / np.linalg.norm(np.cross(vectors[(i + 1) % 3], vectors[(i + 2) % 3]))
            for i in range(3)
        ]
    )
    margin = cutoff / widths

    positions = [xyz]
    origin = [np.arange(len(xyz))]
    ghost = [np.zeros(len(xyz), dtype=bool)]

    for shift in np.ndindex(3, 3, 3):
        offset = np.array(shift, dtype="f8") - 1.0
        if not offset.any():
            continue
        # Only atoms that the shift brings *into* range of the primary cell.
        near = np.ones(len(xyz), dtype=bool)
        for axis in range(3):
            # Shifting *up* by one cell is only useful for atoms near the *low*
            # face: those are the ones the shift brings into range of the high
            # face. Written the other way round — which is the intuitive way —
            # every replica lands further away and no boundary pair is ever
            # found, silently.
            if offset[axis] > 0:
                near &= fractional[:, axis] < margin[axis]
            elif offset[axis] < 0:
                near &= fractional[:, axis] > 1.0 - margin[axis]
        if not near.any():
            continue
        positions.append(xyz[near] + offset @ vectors)
        origin.append(np.flatnonzero(near))
        ghost.append(np.ones(int(near.sum()), dtype=bool))

    return (
        np.concatenate(positions),
        np.concatenate(origin),
        np.concatenate(ghost),
    )


def find_overlaps(
    structure,
    coordinates,
    *,
    cell: "UnitCell | None" = None,
    cutoff: float = OVERLAP_RADIUS_ANGSTROM,
    exclusion_depth: int = BONDED_EXCLUSION_DEPTH,
    categories: dict[int, str] | None = None,
    limit: int = 500,
) -> OverlapReport:
    """Every non-bonded pair closer than `cutoff`, across the whole system."""
    from scipy.spatial import cKDTree

    xyz = np.asarray(coordinates, dtype="f8").reshape(-1, 3)
    if len(xyz) != len(structure.atoms):
        raise ValueError(
            f"coordinates describe {len(xyz):,} atoms and the topology has "
            f"{len(structure.atoms):,}. They are not the same system."
        )

    report = OverlapReport(
        cutoff_angstrom=cutoff,
        atoms_searched=len(xyz),
        periodic=cell is not None,
        searched=True,
    )

    padded, origin, ghost = _ghosted(xyz, cell, cutoff)
    tree = cKDTree(padded)
    pairs = tree.query_pairs(cutoff, output_type="ndarray")
    if not len(pairs):
        return report

    # Map back to real atoms and drop pairs that are the same atom seen twice
    # (an atom and its own replica) or that appear only between two ghosts.
    left, right = origin[pairs[:, 0]], origin[pairs[:, 1]]
    both_ghost = ghost[pairs[:, 0]] & ghost[pairs[:, 1]]
    keep = (left != right) & ~both_ghost
    left, right = left[keep], right[keep]
    wrapped = (ghost[pairs[:, 0]] | ghost[pairs[:, 1]])[keep]
    distances = np.linalg.norm(padded[pairs[keep, 0]] - padded[pairs[keep, 1]], axis=1)

    excluded = _bonded_within(structure, exclusion_depth)

    seen: dict[tuple[int, int], int] = {}
    found: list[Overlap] = []
    order = np.argsort(distances)
    for position in order:
        a, b = int(left[position]), int(right[position])
        key = (a, b) if a < b else (b, a)
        if key in excluded or key in seen:
            continue
        seen[key] = 1
        first, second = structure.atoms[key[0]], structure.atoms[key[1]]
        threshold = CLASH_FRACTION * (_radius(first) + _radius(second))
        if distances[position] >= threshold:
            continue
        found.append(
            Overlap(
                first_topology_atom_index=key[0],
                second_topology_atom_index=key[1],
                distance_angstrom=float(distances[position]),
                threshold_angstrom=float(threshold),
                first_label=_atom_label(first),
                second_label=_atom_label(second),
                first_category=(categories or {}).get(key[0], ""),
                second_category=(categories or {}).get(key[1], ""),
                across_boundary=bool(wrapped[position]),
            )
        )
        if len(found) >= limit:
            break

    report.overlaps = found
    return report


def classify_overlaps(
    report: OverlapReport, restrained_topology_indices: Iterable[int]
) -> OverlapReport:
    """Cross the overlaps with a restraint selection.

    Returns a new report; the input is unchanged, so one search can be crossed
    with each stage's own restraint rather than re-run per stage.
    """
    restrained = set(int(i) for i in restrained_topology_indices)

    classified = []
    for overlap in report.overlaps:
        first = overlap.first_topology_atom_index in restrained
        second = overlap.second_topology_atom_index in restrained
        if first and second:
            freedom: ResolutionFreedom = "both_restrained"
        elif first or second:
            freedom = "one_restrained"
        else:
            freedom = "both_mobile"
        classified.append(
            overlap.model_copy(
                update={
                    "first_restrained": first,
                    "second_restrained": second,
                    "freedom": freedom,
                }
            )
        )

    return report.model_copy(update={"overlaps": classified, "classified": True})


#: Categories whose displacement changes the chemistry rather than just relaxing
#: it. A water pushed aside is a water; a catalytic metal pushed out of its site
#: is a different active site.
SENSITIVE_CATEGORIES = frozenset({"metal", "ligand", "cofactor"})


def overlap_diagnostics(report: OverlapReport, *, stage_id: str = ""):
    """Findings for a classified overlap report.

    Three severities, and the rule is about who can move rather than how close
    the pair is:

    * **both mobile** — information. Minimisation has both sides available and
      will almost certainly relax it.
    * **one restrained** — warning, and stronger when the free side is a metal,
      ligand or cofactor: that atom must travel the entire distance alone, and
      "the clash resolved" can mean "the metal left the site".
    * **both restrained** — blocking. No gradient step can shorten the gap while
      both ends are held. The run starts at a geometry it cannot leave.
    """
    from titan.diagnostics import Diagnostic

    if not report.searched or not report.classified:
        return []

    where = f" in {stage_id}" if stage_id else ""
    findings = []

    frozen = report.by_freedom("both_restrained")
    if frozen:
        lines = [f"  {o.describe()}" for o in frozen[:8]]
        if len(frozen) > 8:
            lines.append(f"  +{len(frozen) - 8} more")
        findings.append(
            Diagnostic(
                code="OVERLAP.RESTRAINED_ON_BOTH_SIDES",
                severity="error",
                title=(
                    f"{len(frozen):,} overlapping "
                    f"{'pair is' if len(frozen) == 1 else 'pairs are'} "
                    f"restrained on both sides{where}"
                ),
                detail=(
                    "Both atoms are held by the positional restraint, so "
                    "minimisation cannot move either of them apart. The force "
                    "stays for the whole stage and the geometry does not "
                    "improve:\n\n" + "\n".join(lines)
                ),
                source="structure.overlaps",
                hint=(
                    "Relax these atoms first with a weaker or narrower restraint, "
                    "or fix the geometry before minimising. Increasing the number "
                    "of cycles will not help."
                ),
            )
        )

    half = report.by_freedom("one_restrained")
    if half:
        sensitive = [
            o for o in half
            if (o.first_category in SENSITIVE_CATEGORIES and o.first_restrained is False)
            or (o.second_category in SENSITIVE_CATEGORIES and o.second_restrained is False)
        ]
        subject = sensitive or half
        lines = [f"  {o.describe()}" for o in subject[:8]]
        if len(subject) > 8:
            lines.append(f"  +{len(subject) - 8} more")
        findings.append(
            Diagnostic(
                code="OVERLAP.ONE_SIDE_RESTRAINED",
                severity="warning",
                title=(
                    f"{len(subject):,} overlapping "
                    f"{'pair has' if len(subject) == 1 else 'pairs have'} "
                    "only one side free to move" + where
                    + (" (a metal, ligand or cofactor)" if sensitive else "")
                ),
                detail=(
                    "The restrained atom is held, so the free one must absorb the "
                    "whole correction. Where that atom is a metal or a cofactor, "
                    "resolving the clash can move it out of its site rather than "
                    "relieve the strain in place:\n\n" + "\n".join(lines)
                ),
                source="structure.overlaps",
                hint=(
                    "Check where these atoms end up after minimising. If a metal "
                    "leaves its coordination, restrain both sides during an "
                    "initial relaxation instead of one."
                ),
            )
        )

    free = report.by_freedom("both_mobile")
    if free:
        findings.append(
            Diagnostic(
                code="OVERLAP.BOTH_SIDES_FREE",
                severity="info",
                title=(
                    f"{len(free):,} overlapping "
                    f"{'pair is' if len(free) == 1 else 'pairs are'} "
                    f"free on both sides{where}"
                ),
                detail=(
                    "Neither atom is restrained, so minimisation can separate "
                    "them. Reported for completeness; this is what a freshly "
                    "built system looks like and what minimising is for.\n\n"
                    f"Closest: {free[0].describe()}"
                ),
                source="structure.overlaps",
            )
        )

    return findings
