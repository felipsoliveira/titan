"""What is near one atom, in a periodic box.

"Show me everything within 6 A" is a question about the **system**, not about
the picture. At trace detail the scene holds a fraction of the atoms, and a
neighbour list built from what happens to be drawn would answer a different
question — quietly, and with a smaller number.

So the search runs against the full topology and the full frame, and the result
reports both counts:

    selected by topology   the science
    drawn in scene         what the current level of detail can show
    omitted by detail      the difference, stated rather than lost

`drawn + omitted == selected` always. A neighbour that is not drawn is still a
neighbour; the panel says so instead of pretending it is not there.

**Every hit carries its replica.** A distance alone cannot say where to draw the
neighbour. In a periodic box a contact at 3 A can be stored 150 A away, and
drawing it at its stored position while labelling it 3 A produces a picture that
contradicts its own annotation. `lattice_shift` says which replica was chosen
and `displacement_imaged` says where it sits relative to the centre, so the
viewer can place it in the same image the measurement used:

    neighbour_aligned = target_aligned + R @ displacement_imaged

Nothing here modifies the scene's coordinates. The local environment is a
question asked of a frame, not an edit applied to one.

**Identity is `topology_atom_index`.** No neighbour is identified by chain,
residue name or PDB number — four K+ that share `A/704` in the input are four
distinct topology indices, and every other identifier merges some of them.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.structure.lineage import LineageIndex
from titan.trajectory.imaging import _NEIGHBOURS, TIE_TOLERANCE, UnitCell
from titan.trajectory.measurement import format_length, parse_length
from titan.trajectory.spaces import CoordinateSpace

#: Refusing to run an unbounded search. A 20 A shell of the PfPK2 system is
#: already tens of thousands of atoms, and the panel is a list a human reads.
MAX_RADIUS_ANGSTROM = 25.0

#: How the central atom is treated. Explicit, because "within 6 A of X"
#: reasonably means either.
CentrePolicy = Literal["exclude_centre", "include_centre"]


class NeighborHit(BaseModel, frozen=True):
    """One atom inside the shell, and the replica of it that was used."""

    topology_atom_index: int
    topology_residue_index: int | None = None
    distance_angstrom: float
    displacement_imaged: tuple[float, float, float]
    lattice_shift: tuple[int, int, int] = (0, 0, 0)
    scene_atom_index: int | None = None

    #: For the panel only. Never used to identify anything.
    atom_name: str = ""
    residue_name: str = ""
    residue_label: str = ""
    category: str = ""

    @property
    def drawn(self) -> bool:
        return self.scene_atom_index is not None

    @property
    def wrapped(self) -> bool:
        return any(self.lattice_shift)

    def aligned_displacement(self, rotation=None) -> tuple[float, float, float]:
        """Where to draw this neighbour relative to the centre.

        The rotation of the *displacement*, not of the stored position: the
        alignment translation cancels in a difference, so applying it here would
        move the neighbour off the centre by the whole translation.
        """
        vector = np.asarray(self.displacement_imaged, dtype="f8")
        if rotation is not None:
            vector = np.asarray(rotation, dtype="f8") @ vector
        return (float(vector[0]), float(vector[1]), float(vector[2]))


class LocalEnvironment(BaseModel):
    """The shell around one atom, at one frame."""

    centre_topology_atom_index: int
    centre_label: str = ""
    centre_scene_atom_index: int | None = None

    radius_angstrom: float = 0.0
    radius_text: str = ""
    centre_policy: CentrePolicy = "exclude_centre"

    frame_index: int = 0
    source_frame_index: int = 0
    time: str | None = None

    displayed_space: CoordinateSpace = "raw"
    periodicity: str = "none"
    imaged: bool = False

    hits: list[NeighborHit] = Field(default_factory=list)
    diagnostics: list[Diagnostic] = Field(default_factory=list)

    @property
    def selected_count(self) -> int:
        """The scientific answer: neighbours in the topology."""
        return len(self.hits)

    @property
    def drawn_count(self) -> int:
        return sum(1 for hit in self.hits if hit.drawn)

    @property
    def omitted_count(self) -> int:
        return self.selected_count - self.drawn_count

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]

    @property
    def wrapped_count(self) -> int:
        return sum(1 for hit in self.hits if hit.wrapped)

    def counts(self) -> dict[str, int]:
        return {
            "selected_by_topology": self.selected_count,
            "drawn_in_scene": self.drawn_count,
            "omitted_by_detail_level": self.omitted_count,
        }

    def describe(self) -> str:
        return (
            f"{self.selected_count} within {format_length(self.radius_angstrom)} · "
            f"{self.drawn_count} drawn · {self.omitted_count} omitted"
        )

    def scene_atom_indices(self) -> list[int]:
        return [h.scene_atom_index for h in self.hits if h.scene_atom_index is not None]


def _category_of(residue_name: str) -> str:
    """A label for the panel. Not an identity, and never used as one."""
    from titan.protocol.selection import _ION_NAMES, _POLYMER
    from titan.structure.snapshot import WATERS

    name = (residue_name or "").strip()
    if name in WATERS:
        return "water"
    if name in _ION_NAMES:
        return "ion"
    if name in _POLYMER:
        return "polymer"
    return "ligand"


def find_local_environment(
    coordinates,
    centre_topology_atom_index: int,
    *,
    radius: str | float,
    cell: UnitCell | None,
    lineage: LineageIndex | None = None,
    centre_policy: CentrePolicy = "exclude_centre",
    frame_index: int = 0,
    source_frame_index: int = 0,
    time: str | None = None,
    displayed_space: CoordinateSpace = "raw",
    periodicity: str = "none",
) -> LocalEnvironment:
    """Every atom within `radius` of one atom, searched against the full frame.

    `coordinates` is the whole frame in topology order — not the drawn subset.
    `radius` must carry a unit.

    The search is exact for both box shapes. It walks the 27 candidate replicas
    one at a time, keeping a running minimum, rather than materialising a
    `(27, N, 3)` array: N is the whole topology, and for PfPK2's 275,126 atoms
    the wide form is 178 MB per query.
    """
    environment = LocalEnvironment(
        centre_topology_atom_index=centre_topology_atom_index,
        centre_policy=centre_policy,
        frame_index=frame_index,
        source_frame_index=source_frame_index,
        time=time,
        displayed_space=displayed_space,
        periodicity=periodicity,
        imaged=cell is not None,
    )

    try:
        radius_angstrom = (
            parse_length(radius) if isinstance(radius, str) else float(radius)
        )
    except Exception as exc:
        environment.diagnostics.append(
            Diagnostic(
                code="ENVIRONMENT.BAD_RADIUS",
                severity="error",
                title="The radius could not be read",
                detail=str(exc),
                source="trajectory.environment",
                hint='Write it with a unit, for example "6 Å".',
            )
        )
        return environment

    environment.radius_angstrom = radius_angstrom
    environment.radius_text = format_length(radius_angstrom)

    if radius_angstrom <= 0:
        environment.diagnostics.append(
            Diagnostic(
                code="ENVIRONMENT.BAD_RADIUS",
                severity="error",
                title=f"A radius of {format_length(radius_angstrom)} selects nothing",
                detail="",
                source="trajectory.environment",
            )
        )
        return environment

    if radius_angstrom > MAX_RADIUS_ANGSTROM:
        environment.diagnostics.append(
            Diagnostic(
                code="ENVIRONMENT.RADIUS_TOO_LARGE",
                severity="error",
                title=f"{format_length(radius_angstrom)} is beyond the local-environment limit",
                detail=(
                    f"The limit is {MAX_RADIUS_ANGSTROM:g} Å. A shell this large is "
                    "tens of thousands of atoms in a solvated system, which is a "
                    "selection rather than a neighbourhood, and the panel is a list "
                    "a human reads."
                ),
                source="trajectory.environment",
            )
        )
        return environment

    points = np.asarray(coordinates, dtype="f8")
    count = points.shape[0]
    if not 0 <= centre_topology_atom_index < count:
        environment.diagnostics.append(
            Diagnostic(
                code="ENVIRONMENT.CENTRE_OUT_OF_RANGE",
                severity="critical",
                title=f"Atom {centre_topology_atom_index} is not in this frame",
                detail=(
                    f"The frame carries {count:,} atoms. The lineage and the "
                    "trajectory describe different systems."
                ),
                source="trajectory.environment",
            )
        )
        return environment

    centre = points[centre_topology_atom_index]
    if lineage is not None:
        atom = lineage.atom_by_topology_index(centre_topology_atom_index)
        if atom is not None:
            environment.centre_label = atom.label
            environment.centre_scene_atom_index = atom.scene_atom_index

    displacement, shift = _nearest_replicas(points - centre, cell)

    square = (displacement * displacement).sum(axis=1)
    inside = np.nonzero(square <= radius_angstrom * radius_angstrom)[0]
    if centre_policy == "exclude_centre":
        inside = inside[inside != centre_topology_atom_index]

    distances = np.sqrt(square[inside])
    # Deterministic order: nearest first, and the topology index breaks equal
    # distances so the list cannot reshuffle between identical queries.
    order = np.lexsort((inside, distances))

    hits: list[NeighborHit] = []
    for position in order:
        index = int(inside[position])
        atom = lineage.atom_by_topology_index(index) if lineage is not None else None
        residue = atom.residue if atom is not None else None
        hits.append(
            NeighborHit(
                topology_atom_index=index,
                topology_residue_index=(
                    residue.topology_residue_index if residue is not None else None
                ),
                distance_angstrom=float(distances[position]),
                displacement_imaged=tuple(float(v) for v in displacement[index]),
                lattice_shift=tuple(int(round(-v)) for v in shift[index]),
                scene_atom_index=atom.scene_atom_index if atom is not None else None,
                atom_name=atom.atom_name if atom is not None else "",
                residue_name=residue.residue_name if residue is not None else "",
                residue_label=str(residue.original) if residue is not None else "",
                category=_category_of(residue.residue_name if residue else ""),
            )
        )
    environment.hits = hits

    if not hits:
        environment.diagnostics.append(
            Diagnostic(
                code="ENVIRONMENT.EMPTY",
                severity="info",
                title=f"Nothing within {format_length(radius_angstrom)}",
                detail=(
                    "An isolated atom is a real result. It is reported rather than "
                    "shown as an empty panel, so it cannot be mistaken for a "
                    "search that failed to run."
                ),
                source="trajectory.environment",
            )
        )

    if cell is None:
        environment.diagnostics.append(
            Diagnostic(
                code="ENVIRONMENT.NO_PERIODIC_CORRECTION",
                severity="info",
                title="No box, so neighbours were found without periodic images",
                detail=(
                    "An atom across a periodic boundary would be missed. For a "
                    "non-periodic simulation there is nothing to miss."
                ),
                source="trajectory.environment",
            )
        )
    elif environment.wrapped_count:
        environment.diagnostics.append(
            Diagnostic(
                code="ENVIRONMENT.NEIGHBOURS_ACROSS_BOUNDARY",
                severity="info",
                title=(
                    f"{environment.wrapped_count} of {environment.selected_count} "
                    "neighbours come from a periodic replica"
                ),
                detail=(
                    "They are stored elsewhere in the box and are drawn at the "
                    "replica the measurement used. Drawing them where the file "
                    "puts them would contradict the distance beside them."
                ),
                source="trajectory.environment",
            )
        )

    if lineage is not None and environment.omitted_count:
        environment.diagnostics.append(
            Diagnostic(
                code="ENVIRONMENT.NEIGHBOURS_NOT_DRAWN",
                severity="info",
                title=(
                    f"{environment.omitted_count} of {environment.selected_count} "
                    "neighbours are not drawn at this level of detail"
                ),
                detail=(
                    "They are in the list and in the counts. Absence from the "
                    "picture is not absence from the system, and the panel "
                    "reports the two separately."
                ),
                source="trajectory.environment",
                hint="Switch to full detail to see all of them.",
            )
        )

    return environment


def environment_payload(shells: list[LocalEnvironment]) -> dict:
    """One shell per frame, as the viewer consumes it.

    Precomputed per frame rather than requested on demand, for the same reason
    the frames are: the slider seeks, and frame 900 must not depend on having
    drawn 899. Each entry is self-contained.
    """
    return {
        "schema_version": 1,
        "frames": [
            {
                "frame_index": shell.frame_index,
                "source_frame_index": shell.source_frame_index,
                "time": shell.time,
                "centre_topology_atom_index": shell.centre_topology_atom_index,
                "centre_scene_atom_index": shell.centre_scene_atom_index,
                "centre_label": shell.centre_label,
                "radius_angstrom": shell.radius_angstrom,
                "radius_text": shell.radius_text,
                "centre_policy": shell.centre_policy,
                "displayed_space": shell.displayed_space,
                "periodicity": shell.periodicity,
                "counts": shell.counts(),
                "hits": [
                    {
                        "topology_atom_index": hit.topology_atom_index,
                        "topology_residue_index": hit.topology_residue_index,
                        "scene_atom_index": hit.scene_atom_index,
                        "distance_angstrom": hit.distance_angstrom,
                        "displacement_imaged": list(hit.displacement_imaged),
                        "lattice_shift": list(hit.lattice_shift),
                        "atom_name": hit.atom_name,
                        "residue_name": hit.residue_name,
                        "residue_label": hit.residue_label,
                        "category": hit.category,
                    }
                    for hit in shell.hits
                ],
            }
            for shell in shells
        ],
    }


def _nearest_replicas(displacement, cell: UnitCell | None):
    """Minimum-image every row, returning the vectors and the lattice shifts."""
    d = np.asarray(displacement, dtype="f8")
    if cell is None:
        return d, np.zeros_like(d)

    vectors = cell.vectors
    inverse = np.linalg.inv(vectors)
    base = np.round(d @ inverse)
    wrapped = d - base @ vectors

    best_vector = wrapped
    best_square = (wrapped * wrapped).sum(axis=1)
    best_offset = np.zeros_like(base)

    if not cell.is_orthorhombic:
        for offset in _NEIGHBOURS[1:]:
            candidate = wrapped - offset @ vectors
            square = (candidate * candidate).sum(axis=1)
            better = square < best_square - TIE_TOLERANCE
            if not better.any():
                continue
            best_vector = np.where(better[:, None], candidate, best_vector)
            best_square = np.where(better, square, best_square)
            best_offset = np.where(better[:, None], offset, best_offset)

    return best_vector, base + best_offset
