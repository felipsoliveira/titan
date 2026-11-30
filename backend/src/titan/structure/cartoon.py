"""Cutting a secondary-structure assignment into runs a ribbon can be swept.

**Why this is not in the renderer.** A renderer given only a letter per residue
has to rebuild the runs by comparing neighbours, and it has no way to know that
two adjacent letters belong to different chains, sit either side of a missing
loop, or are 12 Å apart. It would sweep a ribbon through the gap. The breaks are
structural facts and belong with the structure.

**Why this is not in `workspace/geometry.py`, where it was written.** Two routes
build a structure for the viewer — the geometry payload and the scene — and only
the first carried an assignment, so opening any scene turned the cartoon back
into a featureless tube. The rule cannot live in one of the two routes if both
have to obey it; see `docs/adr/0024-scene-and-topology-indices.md` for the same
lesson learned about the atom index.
"""

from __future__ import annotations

import math
from typing import Protocol, runtime_checkable

#: A cartoon segment must not be swept across a gap in the molecule. Beyond
#: this the consecutive alpha carbons are not consecutive in space, whatever
#: the numbering says — the same criterion the trace uses to break a tube.
MAX_CA_STEP = 4.5

Point = tuple[float, float, float]


@runtime_checkable
class CartoonResidue(Protocol):
    """What a residue must expose to be cut into ribbon runs.

    Deliberately structural rather than a base class: the two callers are a
    packed geometry entry and a scene view, and neither should have to inherit
    from the other to be drawn the same way.
    """

    id: str
    chain: str
    model: int
    resseq: int
    #: helix | sheet | loop, or "" for a residue no ribbon is swept through.
    cartoon: str
    cartoon_segment: int
    cartoon_fragment: int
    cartoon_edge: str


def ca_step(ca: dict[str, Point], previous: CartoonResidue, entry: CartoonResidue) -> float:
    a, b = ca.get(previous.id), ca.get(entry.id)
    if a is None or b is None:
        # Unknown is not "close enough". A residue with no alpha carbon cannot
        # be swept through, and treating the distance as zero would do exactly
        # that.
        return float("inf")
    return math.dist(a, b)


def segment_cartoon(
    residues: list[CartoonResidue],
    incomplete_backbone: set[str] | frozenset[str],
    ca_by_residue: dict[str, Point],
) -> list[str]:
    """Cut the assignment into runs a ribbon can be swept along, in place.

    A run ends at any of: a change of class, a change of chain, a numbering
    gap, an alpha-carbon step too long to be a peptide bond, a residue whose
    backbone is incomplete, or the end of the polymer. Every one of those is a
    place where a continuous ribbon would be a lie about the molecule.

    Returns the numbering gaps the geometry did *not* corroborate, for whoever
    wants to report them; the ribbon runs straight through those.
    """
    segment = -1
    fragment = -1
    run: list[CartoonResidue] = []
    numbering_gaps: list[str] = []

    def close() -> None:
        for position, entry in enumerate(run):
            if len(run) == 1:
                entry.cartoon_edge = "single"
            elif position == 0:
                entry.cartoon_edge = "start"
            elif position == len(run) - 1:
                entry.cartoon_edge = "end"
            else:
                entry.cartoon_edge = "middle"
        run.clear()

    previous: CartoonResidue | None = None
    for entry in residues:
        drawable = bool(entry.cartoon) and entry.id not in incomplete_backbone

        # A *structural* break: the molecule itself is discontinuous here, and
        # no ribbon may be swept across it.
        # **A numbering gap is not, on its own, a break.** `resSeq` is an
        # annotation, and a perfectly continuous chain can be numbered 10 → 20
        # for historical reasons, renumbered in part, or carry insertion codes.
        # Cutting the ribbon on the number alone drew a hole through a molecule
        # that has none. What decides is the *structure*: a different chain or
        # model, a backbone that is not there, or alpha carbons too far apart to
        # be joined by a peptide bond.
        #
        # The gap is still worth saying out loud, so it is returned — but it
        # only cuts when the geometry agrees.
        structural = (
            previous is None
            or not drawable
            or entry.chain != previous.chain
            or entry.model != previous.model
            or ca_step(ca_by_residue, previous, entry) > MAX_CA_STEP
        )
        # A *class* break: the same chain continues, but the cross-section the
        # ribbon sweeps has to change.
        classy = structural or entry.cartoon != previous.cartoon

        if classy:
            close()
            if not drawable:
                entry.cartoon_segment = -1
                entry.cartoon_fragment = -1
                entry.cartoon_edge = ""
                previous = None
                continue
            segment += 1
        if structural:
            fragment += 1

        if (
            previous is not None
            and not structural
            and entry.resseq != previous.resseq + 1
            and entry.chain == previous.chain
        ):
            numbering_gaps.append(
                f"{previous.id} → {entry.id}: numbering jumps "
                f"{previous.resseq} → {entry.resseq} but the backbone is "
                f"continuous ({ca_step(ca_by_residue, previous, entry):.2f} Å "
                f"between alpha carbons); the ribbon is not cut"
            )

        entry.cartoon_segment = segment
        entry.cartoon_fragment = fragment
        run.append(entry)
        previous = entry

    close()
    return numbering_gaps
