"""Analyses: derived results, never modifications.

Every function here takes a structure and returns a *new object* describing
something about it. Nothing writes to the snapshot, nothing changes a
coordinate, a bond order or a protonation state. That is the Inspect contract
and it is the reason these live in their own module rather than inside the
detectors: a detector's job is to propose a change, and an analysis's job is to
answer a question.

**Every result declares its method and its parameters.** An `AnalysisResult`
that says "14 hydrogen bonds" and nothing else is unusable — the number depends
entirely on the donor–acceptor cutoff and the angle criterion, and two tools
reporting different numbers for the same structure are usually both right about
different definitions. So `method` names the criterion and `parameters` carries
every threshold, and the interface shows them beside the count.

**The limits are stated.** Hydrogen bonds are found geometrically from
heavy-atom donor/acceptor pairs, because most deposited structures have no
hydrogens; when hydrogens *are* present the H···A distance and the D–H···A
angle are used instead and the method says which was used. Neither is an
energetic calculation and neither claims to be.

**No residue names decide anything.** Donors and acceptors are elements —
nitrogen, oxygen, sulfur — and the polymer/non-polymer distinction comes from
the snapshot's classification. This works on a protein, a nucleic acid, a
glycan, a lipid and a cofactor nobody here has seen, which is the requirement.
"""

from __future__ import annotations

import math
from typing import Literal, Sequence

from pydantic import BaseModel, Field

from titan.workspace.bonding import NON_BONDING_ELEMENTS, SpatialGrid
from titan.workspace.geometry import FLAG_HYDROGEN, GeometryPayload
from titan.workspace.selection import PayloadIndex, _view, view_f32

AnalysisKind = Literal[
    "bonded_neighbors",
    "atoms_within",
    "residues_within",
    "hydrogen_bonds",
    "clashes",
    "contacts",
    "salt_bridges",
    "disulfides",
    "metal_coordination",
    "covalent_links",
    "alternate_locations",
    "missing_atoms",
    "unusual_valence",
    "occupancy_outliers",
    "bfactor_outliers",
    "chain_breaks",
    "local_environment",
]

#: Elements that donate or accept a hydrogen bond, as heavy atoms.
#:
#: Element-keyed, so this is true of a backbone amide, a ribose hydroxyl, a
#: sugar, a phosphate and a ligand's carboxylate alike. Selenium is included
#: because selenomethionine is a routine substitution and its Se behaves as a
#: weak acceptor; carbon is not, because a C–H···O interaction is real but is
#: not what anyone means by "show H-bonds".
POLAR_ELEMENTS: frozenset[str] = frozenset({"N", "O", "S", "SE"})

#: Formally charged groups are found by element and local connectivity, not by
#: residue name — an aspartate carboxylate and a ligand's carboxylate are the
#: same chemistry and a name-keyed rule would find only one of them.
ANION_ELEMENTS: frozenset[str] = frozenset({"O", "S"})
CATION_ELEMENTS: frozenset[str] = frozenset({"N"})


class AnalysisParameters(BaseModel):
    """Thresholds, carried with the result so a number is interpretable."""

    #: Heavy-atom donor–acceptor separation for a hydrogen bond, ångström.
    #: 3.5 Å is the conventional cutoff and is generous; it will include weak
    #: and long interactions, which is the right default for a viewer whose
    #: job is to show what is there rather than to count what is strong.
    hbond_distance: float = 3.5
    #: D–H···A angle, degrees, minimum. Only applied when hydrogens exist.
    hbond_angle: float = 120.0
    #: Fraction of the summed van der Waals radii below which a contact is a
    #: clash. 0.75 is what most validation tools call a severe overlap.
    clash_overlap: float = 0.75
    #: A clash this severe is almost always two atoms modelled on top of each
    #: other rather than a strained contact.
    severe_overlap: float = 0.55
    contact_distance: float = 4.5
    salt_bridge_distance: float = 4.0
    disulfide_distance: float = 2.5
    #: Metal–ligand separations. The upper bound is generous because ionic
    #: radii vary by more than a factor of two across the transition series and
    #: the alkaline earths; the analysis reports the distance so the user can
    #: judge, rather than applying a per-element table this module would have
    #: to keep correct.
    coordination_min: float = 1.5
    coordination_max: float = 3.2
    environment_radius: float = 5.0
    #: Standard deviations from the mean before a B-factor or occupancy is
    #: called an outlier.
    outlier_sigma: float = 3.0


class AnalysisHit(BaseModel):
    """One finding of an analysis, bound to geometry."""

    atom_indices: list[int] = Field(default_factory=list)
    residue_ids: list[str] = Field(default_factory=list)
    value: float | None = None
    unit: str = ""
    label: str = ""
    severity: str = "info"
    detail: str = ""


class AnalysisResult(BaseModel):
    """What an analysis found, how, and under what parameters."""

    kind: AnalysisKind
    method: str = Field(description="The criterion, in words a reader can check")
    parameters: dict[str, float] = Field(default_factory=dict)
    hits: list[AnalysisHit] = Field(default_factory=list)
    #: Atoms and residues the analysis is about, for the renderer to light up.
    atom_indices: list[int] = Field(default_factory=list)
    residue_ids: list[str] = Field(default_factory=list)
    #: Line segments for the overlay: pairs of scene atom indices.
    segments: list[tuple[int, int]] = Field(default_factory=list)
    summary: str = ""
    #: What this analysis is known not to catch. Shown, not buried.
    limitations: list[str] = Field(default_factory=list)
    truncated: bool = False

    @property
    def count(self) -> int:
        return len(self.hits)


#: Above this many hits, the list is truncated and says so. A solvated system
#: has hundreds of thousands of water–water contacts and a viewer that tries to
#: draw them all stops being a viewer.
HIT_LIMIT = 4000


class Workspace:
    """A payload plus the derived indexes every analysis needs.

    Built once per structure. The grid and the element/flag views are shared by
    every analysis below, so running six of them costs one grid rather than six.
    """

    def __init__(self, payload: GeometryPayload) -> None:
        self.payload = payload
        self.index = PayloadIndex(payload)
        self.positions = view_f32(payload.position)
        self.radii = view_f32(payload.radius)
        self.occupancy = view_f32(payload.occupancy)
        self.bfactor = view_f32(payload.bfactor)
        self.flags = _view(payload.flags, payload.atom_count, "u8")
        self.element_ids = _view(payload.element, payload.atom_count, "u8")
        self.elements = [
            payload.elements[i] if i < len(payload.elements) else "C"
            for i in self.element_ids
        ]
        self.xs = self.positions[0::3]
        self.ys = self.positions[1::3]
        self.zs = self.positions[2::3]
        self._grid: SpatialGrid | None = None

    @property
    def grid(self) -> SpatialGrid:
        if self._grid is None:
            # A 5 Å cell rather than the bonding module's 3 Å: these analyses
            # ask about neighbourhoods, and a cell smaller than the query
            # radius means visiting more cells than there are atoms in them.
            self._grid = SpatialGrid(self.xs, self.ys, self.zs, cell=5.0)
        return self._grid

    def residue_of(self, atom: int) -> str:
        entry = self.payload.residues[self.index.residue_index_of_atom[atom]]
        return entry.id

    def residue_entry(self, atom: int):
        return self.payload.residues[self.index.residue_index_of_atom[atom]]

    def is_hydrogen(self, atom: int) -> bool:
        return bool(self.flags[atom] & FLAG_HYDROGEN)

    def point(self, atom: int):
        return (self.xs[atom], self.ys[atom], self.zs[atom])

    def separation(self, a: int, b: int) -> float:
        dx = self.xs[a] - self.xs[b]
        dy = self.ys[a] - self.ys[b]
        dz = self.zs[a] - self.zs[b]
        return math.sqrt(dx * dx + dy * dy + dz * dz)


def _finish(result: AnalysisResult) -> AnalysisResult:
    atoms: list[int] = []
    residues: list[str] = []
    for hit in result.hits:
        atoms.extend(hit.atom_indices)
        residues.extend(hit.residue_ids)
    result.atom_indices = sorted(set(atoms))
    result.residue_ids = list(dict.fromkeys(residues))
    if len(result.hits) >= HIT_LIMIT:
        result.truncated = True
    return result


# ------------------------------------------------------------ neighbourhood


def atoms_within(
    workspace: Workspace, centre: int, radius: float
) -> AnalysisResult:
    """Every atom within `radius` of one atom."""
    result = AnalysisResult(
        kind="atoms_within",
        method="Euclidean separation from the centre atom, all atoms included",
        parameters={"radius": radius},
    )
    x, y, z = workspace.point(centre)
    for atom in workspace.grid.within(x, y, z, radius):
        if atom == centre:
            continue
        result.hits.append(
            AnalysisHit(
                atom_indices=[centre, atom],
                residue_ids=[workspace.residue_of(atom)],
                value=round(workspace.separation(centre, atom), 3),
                unit="Å",
                label=f"{workspace.index.atom_name(atom)} of {workspace.residue_of(atom)}",
            )
        )
        result.segments.append((centre, atom))
    result.hits.sort(key=lambda hit: hit.value or 0.0)
    result.summary = f"{len(result.hits)} atoms within {radius:g} Å"
    return _finish(result)


def residues_within(
    workspace: Workspace, centre_atoms: Sequence[int], radius: float
) -> AnalysisResult:
    """Every residue with at least one atom within `radius` of a selection.

    Residue-level, which is what "show me the environment" usually means: the
    answer is a list of residues, each reported at its closest approach.
    """
    result = AnalysisResult(
        kind="residues_within",
        method=(
            "a residue is included when any of its atoms is within the radius "
            "of any atom of the selection; the reported distance is the closest "
            "such approach"
        ),
        parameters={"radius": radius},
    )
    inside = set(centre_atoms)
    closest: dict[str, tuple[float, int, int]] = {}
    for centre in centre_atoms:
        x, y, z = workspace.point(centre)
        for atom in workspace.grid.within(x, y, z, radius):
            if atom in inside:
                continue
            residue = workspace.residue_of(atom)
            separation = workspace.separation(centre, atom)
            previous = closest.get(residue)
            if previous is None or separation < previous[0]:
                closest[residue] = (separation, centre, atom)

    for residue, (separation, centre, atom) in sorted(
        closest.items(), key=lambda item: item[1][0]
    ):
        entry = workspace.residue_entry(atom)
        result.hits.append(
            AnalysisHit(
                atom_indices=[centre, atom],
                residue_ids=[residue],
                value=round(separation, 3), unit="Å",
                label=f"{entry.name} {residue}",
                detail=f"closest approach {separation:.2f} Å",
            )
        )
        result.segments.append((centre, atom))
    result.summary = f"{len(result.hits)} residues within {radius:g} Å"
    return _finish(result)


def bonded_neighbors(workspace: Workspace, atom: int) -> AnalysisResult:
    """The atoms directly bonded to one atom, with the bond source."""
    result = AnalysisResult(
        kind="bonded_neighbors",
        method="covalent connectivity from the geometry pass",
        parameters={},
        limitations=[
            "bond orders are not known from geometry; every bond is reported "
            "as connectivity only",
            "metals and monatomic ions are never bonded by distance — use the "
            "coordination analysis for those",
        ],
    )
    for partner in workspace.index.partners().get(atom, ()):
        result.hits.append(
            AnalysisHit(
                atom_indices=[atom, partner],
                residue_ids=[workspace.residue_of(partner)],
                value=round(workspace.separation(atom, partner), 3), unit="Å",
                label=(
                    f"{workspace.index.atom_name(partner)} "
                    f"({workspace.elements[partner]})"
                ),
            )
        )
        result.segments.append((atom, partner))
    result.summary = f"{len(result.hits)} bonded neighbours"
    return _finish(result)


def local_environment(
    workspace: Workspace, centre: int, radius: float
) -> AnalysisResult:
    """Everything around one atom, classified by what it is.

    The counts are by role — polymer, ligand, ion, water — because "23 atoms
    nearby" tells a user nothing and "4 protein residues, 1 metal, 9 waters"
    tells them what site they are looking at.
    """
    result = AnalysisResult(
        kind="local_environment",
        method="every atom within the radius, grouped by the role of its residue",
        parameters={"radius": radius},
    )
    x, y, z = workspace.point(centre)
    counts: dict[str, int] = {}
    for atom in workspace.grid.within(x, y, z, radius):
        if atom == centre:
            continue
        entry = workspace.residue_entry(atom)
        counts[entry.role] = counts.get(entry.role, 0) + 1
        result.hits.append(
            AnalysisHit(
                atom_indices=[centre, atom],
                residue_ids=[entry.id],
                value=round(workspace.separation(centre, atom), 3), unit="Å",
                label=f"{workspace.index.atom_name(atom)} of {entry.label}",
                detail=entry.role,
            )
        )
        result.segments.append((centre, atom))
    result.hits.sort(key=lambda hit: hit.value or 0.0)
    result.summary = ", ".join(
        f"{count} {role.replace('_', ' ')}" for role, count in sorted(counts.items())
    ) or "nothing within the radius"
    return _finish(result)


# ------------------------------------------------------- hydrogen bonding


def _within_three_bonds(partners: dict[int, list[int]], atom: int) -> set[int]:
    """Every atom reachable from `atom` in three bonds or fewer.

    Cheap because chemistry bounds it: an atom has at most about four
    neighbours, so this visits a few dozen atoms regardless of system size. Not
    cached — the caller asks once per donor and the set is thrown away, which
    costs less than keeping 275,000 of them alive.
    """
    first = set(partners.get(atom, ()))
    second: set[int] = set()
    for near in first:
        second.update(partners.get(near, ()))
    third: set[int] = set()
    for near in second:
        third.update(partners.get(near, ()))
    reachable = first | second | third
    reachable.discard(atom)
    return reachable


def hydrogen_bonds(
    workspace: Workspace, parameters: AnalysisParameters | None = None,
    *, subset: Sequence[int] | None = None,
) -> AnalysisResult:
    """Hydrogen bonds, by whichever criterion the structure supports.

    With hydrogens present the H···acceptor distance and the D–H···A angle are
    used. Without them — which is most deposited structures — only the
    heavy-atom donor–acceptor separation is available, and the method string
    says so. Presenting the weaker criterion as though it were the stronger one
    is how a viewer ends up drawing a hydrogen bond between two carbonyls.
    """
    parameters = parameters or AnalysisParameters()
    has_hydrogens = any(workspace.is_hydrogen(atom) for atom in range(workspace.payload.atom_count))

    result = AnalysisResult(
        kind="hydrogen_bonds",
        method=(
            f"H···acceptor within {parameters.hbond_distance - 1.0:g} Å and "
            f"D–H···A above {parameters.hbond_angle:g}°"
            if has_hydrogens else
            f"heavy-atom donor–acceptor pairs of N, O, S or Se within "
            f"{parameters.hbond_distance:g} Å; no hydrogens are present, so the "
            f"angular criterion could not be applied"
        ),
        parameters={
            "distance": parameters.hbond_distance,
            "angle": parameters.hbond_angle if has_hydrogens else 0.0,
        },
        limitations=(
            []
            if has_hydrogens else
            ["without hydrogens, donor and acceptor cannot be distinguished; "
             "every polar pair in range is reported"]
        ) + [
            "this is a geometric criterion, not an energetic one",
            "pairs three bonds apart or fewer are excluded as intramolecular "
            "geometry rather than interactions",
        ],
    )

    partners = workspace.index.partners()
    candidates = (
        list(subset) if subset is not None
        else [
            atom for atom in range(workspace.payload.atom_count)
            if workspace.elements[atom] in POLAR_ELEMENTS
        ]
    )
    seen: set[tuple[int, int]] = set()

    for donor in candidates:
        if workspace.elements[donor] not in POLAR_ELEMENTS:
            continue
        x, y, z = workspace.point(donor)
        for acceptor in workspace.grid.within(x, y, z, parameters.hbond_distance):
            if acceptor == donor:
                continue
            if workspace.elements[acceptor] not in POLAR_ELEMENTS:
                continue
            key = (min(donor, acceptor), max(donor, acceptor))
            if key in seen:
                continue
            # Atoms three bonds apart or fewer are not hydrogen bonded to each
            # other, whatever the distance says. The measured case: a residue's
            # own backbone N and carbonyl O are 1-4 through N–CA–C=O and sit
            # 2.82 Å apart, so a distance-only criterion reported one per
            # residue — 2,000 of them on a 16,000-atom protein, every one
            # false. A 1-3 filter alone did not catch it because they share no
            # neighbour; the path length is what matters.
            if acceptor in _within_three_bonds(partners, donor):
                continue
            separation = workspace.separation(donor, acceptor)
            if separation > parameters.hbond_distance:
                continue

            geometry_ok = True
            angle_value = None
            if has_hydrogens:
                geometry_ok = False
                for hydrogen in partners.get(donor, ()):
                    if not workspace.is_hydrogen(hydrogen):
                        continue
                    ha = workspace.separation(hydrogen, acceptor)
                    if ha > parameters.hbond_distance - 1.0:
                        continue
                    from titan.workspace.measure import angle as angle_of
                    angle_value = angle_of(
                        workspace.point(donor), workspace.point(hydrogen),
                        workspace.point(acceptor),
                    )
                    if angle_value >= parameters.hbond_angle:
                        geometry_ok = True
                        break
            if not geometry_ok:
                continue

            seen.add(key)
            detail = f"{separation:.2f} Å"
            if angle_value is not None:
                detail += f", D–H···A {angle_value:.0f}°"
            result.hits.append(
                AnalysisHit(
                    atom_indices=[donor, acceptor],
                    residue_ids=[workspace.residue_of(donor), workspace.residue_of(acceptor)],
                    value=round(separation, 3), unit="Å",
                    label=(
                        f"{workspace.index.atom_name(donor)} {workspace.residue_of(donor)}"
                        f" ··· {workspace.index.atom_name(acceptor)} "
                        f"{workspace.residue_of(acceptor)}"
                    ),
                    detail=detail,
                )
            )
            result.segments.append((donor, acceptor))
            if len(result.hits) >= HIT_LIMIT:
                break
        if len(result.hits) >= HIT_LIMIT:
            break

    result.summary = f"{len(result.hits)} hydrogen bonds"
    return _finish(result)


# --------------------------------------------------------------- clashes


def clashes(
    workspace: Workspace, parameters: AnalysisParameters | None = None
) -> AnalysisResult:
    """Atom pairs closer than their van der Waals radii allow.

    Bonded pairs and 1-3 pairs are excluded, because a covalent bond is by
    definition shorter than the radius sum and reporting every one of them as a
    clash makes the analysis useless.
    """
    parameters = parameters or AnalysisParameters()
    result = AnalysisResult(
        kind="clashes",
        method=(
            f"non-bonded pairs closer than {parameters.clash_overlap:g} × the sum "
            f"of their van der Waals radii; bonded and 1-3 pairs excluded"
        ),
        parameters={
            "overlap": parameters.clash_overlap,
            "severe": parameters.severe_overlap,
        },
        limitations=[
            "alternate locations of the same residue overlap by construction "
            "and are excluded; a clash between two altlocs is not a defect",
            "hydrogens placed by a builder clash more often than deposited "
            "heavy atoms and are judged by the same radii",
            "metals and monatomic ions are excluded: a coordinated K–O contact "
            "at 2.7 Å is well inside the van der Waals sum and is coordination, "
            "not a clash — see the coordination analysis",
        ],
    )
    partners = workspace.index.partners()
    seen: set[tuple[int, int]] = set()
    altloc_ids = workspace.index.altloc_index_of_atom

    for atom in range(workspace.payload.atom_count):
        # A metal sits inside every donor's van der Waals radius by definition;
        # that is what coordination is. Judging it against a radius sum reported
        # all 68 "clashes" of one 16,000-atom structure as ion–carboxylate
        # contacts at ordinary coordination distances, and buried whatever real
        # overlaps existed underneath them.
        if workspace.elements[atom] in NON_BONDING_ELEMENTS:
            continue
        x, y, z = workspace.point(atom)
        limit = workspace.radii[atom] + 2.0
        for other in workspace.grid.within(x, y, z, limit):
            if other <= atom:
                continue
            if workspace.elements[other] in NON_BONDING_ELEMENTS:
                continue
            key = (atom, other)
            if key in seen:
                continue
            if other in partners.get(atom, ()):
                continue
            if set(partners.get(atom, ())) & set(partners.get(other, ())):
                continue
            # Two alternate locations of one residue are the same atoms in two
            # positions and must overlap.
            if (
                workspace.index.residue_index_of_atom[atom]
                == workspace.index.residue_index_of_atom[other]
                and altloc_ids[atom] != altloc_ids[other]
            ):
                continue

            separation = workspace.separation(atom, other)
            allowed = workspace.radii[atom] + workspace.radii[other]
            if separation >= allowed * parameters.clash_overlap:
                continue

            ratio = separation / allowed if allowed else 1.0
            seen.add(key)
            result.hits.append(
                AnalysisHit(
                    atom_indices=[atom, other],
                    residue_ids=[workspace.residue_of(atom), workspace.residue_of(other)],
                    value=round(separation, 3), unit="Å",
                    severity="error" if ratio < parameters.severe_overlap else "warning",
                    label=(
                        f"{workspace.index.atom_name(atom)} {workspace.residue_of(atom)}"
                        f" / {workspace.index.atom_name(other)} {workspace.residue_of(other)}"
                    ),
                    detail=(
                        f"{separation:.2f} Å against a {allowed:.2f} Å radius sum "
                        f"({ratio * 100:.0f}%)"
                    ),
                )
            )
            result.segments.append((atom, other))
            if len(result.hits) >= HIT_LIMIT:
                break
        if len(result.hits) >= HIT_LIMIT:
            break

    severe = sum(1 for hit in result.hits if hit.severity == "error")
    result.summary = (
        f"{len(result.hits)} clashes, {severe} severe"
        if result.hits else "no clashes"
    )
    return _finish(result)


def contacts(
    workspace: Workspace, subset: Sequence[int], parameters: AnalysisParameters | None = None
) -> AnalysisResult:
    """Non-bonded contacts between a selection and everything else."""
    parameters = parameters or AnalysisParameters()
    result = AnalysisResult(
        kind="contacts",
        method=(
            f"atoms of the selection within {parameters.contact_distance:g} Å of "
            "an atom outside it, excluding bonded pairs"
        ),
        parameters={"distance": parameters.contact_distance},
    )
    inside = set(subset)
    partners = workspace.index.partners()
    for atom in subset:
        x, y, z = workspace.point(atom)
        for other in workspace.grid.within(x, y, z, parameters.contact_distance):
            if other in inside or other in partners.get(atom, ()):
                continue
            result.hits.append(
                AnalysisHit(
                    atom_indices=[atom, other],
                    residue_ids=[workspace.residue_of(other)],
                    value=round(workspace.separation(atom, other), 3), unit="Å",
                    label=f"{workspace.index.atom_name(other)} of {workspace.residue_of(other)}",
                )
            )
            result.segments.append((atom, other))
            if len(result.hits) >= HIT_LIMIT:
                break
    result.hits.sort(key=lambda hit: hit.value or 0.0)
    result.summary = f"{len(result.hits)} contacts"
    return _finish(result)


# ---------------------------------------------------------- ionic and metal


def _ionisable_groups(workspace: Workspace) -> tuple[set[int], set[int]]:
    """Atoms belonging to a plausibly anionic or cationic group.

    **Found from connectivity, not from names, and the distinction matters.**
    The first version of this analysis asked for "any nitrogen within 4 Å of
    any oxygen in another residue" and returned 7,671 hits on a 16,000-atom
    protein — because that criterion is satisfied by every backbone amide
    nitrogen and its neighbour's carbonyl oxygen, which is a hydrogen bond and
    the entire secondary structure. A result that reports the whole protein is
    not a result.

    The criteria below are ordinary chemistry, expressed in bonds:

    *Anionic*: an oxygen or sulfur bonded to exactly one heavy atom, where that
    heavy atom carries at least two such terminal chalcogens. That is a
    carboxylate, a phosphate, a sulfate and a thiocarboxylate — and it is *not*
    an amide carbonyl, whose carbon has one oxygen and one nitrogen.

    *Cationic*: a nitrogen bonded to exactly one heavy atom, that atom being
    carbon (a primary amine, which is ammonium at any ordinary pH); or a
    nitrogen bonded to a carbon that carries two or more nitrogens, which is an
    amidinium or guanidinium.

    None of this names a residue, so it finds a lysine, an arginine, a ligand's
    amine, a nucleotide's phosphate and a sugar's carboxylate identically.
    """
    partners = workspace.index.partners()
    elements = workspace.elements

    def heavy(atom: int) -> list[int]:
        return [p for p in partners.get(atom, ()) if not workspace.is_hydrogen(p)]

    anionic: set[int] = set()
    cationic: set[int] = set()

    for atom in range(workspace.payload.atom_count):
        symbol = elements[atom]
        neighbours = heavy(atom)

        if symbol in ANION_ELEMENTS and len(neighbours) == 1:
            centre = neighbours[0]
            if elements[centre] in ("C", "P", "S", "N"):
                terminal = sum(
                    1 for sibling in heavy(centre)
                    if elements[sibling] in ANION_ELEMENTS and len(heavy(sibling)) == 1
                )
                if terminal >= 2:
                    anionic.add(atom)

        elif symbol in CATION_ELEMENTS:
            if len(neighbours) == 1 and elements[neighbours[0]] == "C":
                cationic.add(atom)
            else:
                for centre in neighbours:
                    if elements[centre] != "C":
                        continue
                    if sum(1 for s in heavy(centre) if elements[s] == "N") >= 2:
                        cationic.add(atom)
                        break

    return anionic, cationic


def salt_bridges(
    workspace: Workspace, parameters: AnalysisParameters | None = None
) -> AnalysisResult:
    """Candidate salt bridges between plausibly charged groups.

    Called *candidates* on purpose. Whether a group is actually charged depends
    on its protonation state, which Inspect has not decided, so this reports
    ion pairs by geometry and connectivity and leaves the charge assignment to
    the protonation review. A tool that asserts a salt bridge without a pKa is
    asserting a protonation state it did not compute.
    """
    parameters = parameters or AnalysisParameters()
    result = AnalysisResult(
        kind="salt_bridges",
        method=(
            "carboxylate/phosphate-type oxygens paired with primary-amine or "
            "guanidinium-type nitrogens in another residue, within "
            f"{parameters.salt_bridge_distance:g} Å; groups identified by local "
            "connectivity, not by residue name"
        ),
        parameters={"distance": parameters.salt_bridge_distance},
        limitations=[
            "these are candidates: whether either group is actually charged "
            "depends on a protonation state Inspect has not decided",
            "histidine and other ring nitrogens are not counted as cationic, "
            "because their charge state is exactly what the protonation review "
            "exists to determine",
        ],
    )
    anionic, cationic = _ionisable_groups(workspace)
    seen: set[tuple[int, int]] = set()

    for atom in sorted(cationic):
        x, y, z = workspace.point(atom)
        for other in workspace.grid.within(x, y, z, parameters.salt_bridge_distance):
            if other not in anionic:
                continue
            if (
                workspace.index.residue_index_of_atom[atom]
                == workspace.index.residue_index_of_atom[other]
            ):
                continue
            key = (min(atom, other), max(atom, other))
            if key in seen:
                continue
            seen.add(key)
            result.hits.append(
                AnalysisHit(
                    atom_indices=[atom, other],
                    residue_ids=[workspace.residue_of(atom), workspace.residue_of(other)],
                    value=round(workspace.separation(atom, other), 3), unit="Å",
                    label=(
                        f"{workspace.index.atom_name(atom)} {workspace.residue_of(atom)}"
                        f" ··· {workspace.index.atom_name(other)} {workspace.residue_of(other)}"
                    ),
                )
            )
            result.segments.append((atom, other))
    result.hits.sort(key=lambda hit: hit.value or 0.0)
    result.summary = f"{len(result.hits)} salt-bridge candidates"
    return _finish(result)


def metal_coordination(
    workspace: Workspace, parameters: AnalysisParameters | None = None
) -> AnalysisResult:
    """What surrounds each metal, at coordination distance.

    This is the analysis that exists *because* bonding refuses to draw metal
    bonds. A zinc 2.1 Å from four sulfurs is a coordination site, and saying so
    — with the distances, the coordination number and the donor atoms — is a
    stronger and more honest statement than drawing four sticks.
    """
    parameters = parameters or AnalysisParameters()
    result = AnalysisResult(
        kind="metal_coordination",
        method=(
            f"donor atoms of N, O, S or Se between {parameters.coordination_min:g} "
            f"and {parameters.coordination_max:g} Å of a metal centre"
        ),
        parameters={
            "minimum": parameters.coordination_min,
            "maximum": parameters.coordination_max,
        },
        limitations=[
            "the distance window is one range for every metal; ionic radii vary "
            "across the series, so the distances are reported for judgement "
            "rather than a coordination number being asserted",
            "coordination geometry is not classified — the donor set and the "
            "distances are given, not a label such as tetrahedral",
        ],
    )
    for atom in range(workspace.payload.atom_count):
        if workspace.elements[atom] not in NON_BONDING_ELEMENTS:
            continue
        # Noble gases are in the non-bonding set but are not metals.
        if workspace.elements[atom] in ("HE", "NE", "AR", "KR", "XE", "RN"):
            continue
        x, y, z = workspace.point(atom)
        donors: list[tuple[int, float]] = []
        for other in workspace.grid.within(x, y, z, parameters.coordination_max):
            if other == atom or workspace.elements[other] not in POLAR_ELEMENTS:
                continue
            separation = workspace.separation(atom, other)
            if separation < parameters.coordination_min:
                continue
            donors.append((other, separation))
        donors.sort(key=lambda pair: pair[1])
        entry = workspace.residue_entry(atom)
        result.hits.append(
            AnalysisHit(
                atom_indices=[atom] + [donor for donor, _ in donors],
                residue_ids=[entry.id] + [workspace.residue_of(d) for d, _ in donors],
                value=float(len(donors)), unit="donors",
                label=f"{entry.name} {entry.id}",
                severity="info" if donors else "warning",
                detail=(
                    ", ".join(
                        f"{workspace.index.atom_name(d)} {workspace.residue_of(d)} "
                        f"{separation:.2f} Å"
                        for d, separation in donors
                    )
                    or "no donor atom within the coordination window"
                ),
            )
        )
        for donor, _ in donors:
            result.segments.append((atom, donor))
    result.summary = f"{len(result.hits)} metal centres"
    return _finish(result)


def disulfides(
    workspace: Workspace, parameters: AnalysisParameters | None = None
) -> AnalysisResult:
    """Sulfur–sulfur pairs at bonding distance, in different residues."""
    parameters = parameters or AnalysisParameters()
    result = AnalysisResult(
        kind="disulfides",
        method=(
            f"sulfur pairs in different residues within "
            f"{parameters.disulfide_distance:g} Å"
        ),
        parameters={"distance": parameters.disulfide_distance},
    )
    seen: set[tuple[int, int]] = set()
    for atom in range(workspace.payload.atom_count):
        if workspace.elements[atom] != "S":
            continue
        x, y, z = workspace.point(atom)
        for other in workspace.grid.within(x, y, z, parameters.disulfide_distance):
            if other == atom or workspace.elements[other] != "S":
                continue
            if (
                workspace.index.residue_index_of_atom[atom]
                == workspace.index.residue_index_of_atom[other]
            ):
                continue
            key = (min(atom, other), max(atom, other))
            if key in seen:
                continue
            seen.add(key)
            result.hits.append(
                AnalysisHit(
                    atom_indices=[atom, other],
                    residue_ids=[workspace.residue_of(atom), workspace.residue_of(other)],
                    value=round(workspace.separation(atom, other), 3), unit="Å",
                    label=f"{workspace.residue_of(atom)} – {workspace.residue_of(other)}",
                )
            )
            result.segments.append((atom, other))
    result.summary = f"{len(result.hits)} disulfide bridges"
    return _finish(result)


def covalent_links(workspace: Workspace) -> AnalysisResult:
    """Bonds that cross a residue boundary and are not the polymer backbone.

    What finds a covalently modified residue, a glycosylation, a covalent
    inhibitor or a cross-link — without knowing the name of any of them.
    """
    result = AnalysisResult(
        kind="covalent_links",
        method=(
            "covalent bonds whose two atoms belong to different residues, "
            "excluding consecutive polymer residues of the same chain"
        ),
        parameters={},
    )
    residue_of_atom = workspace.index.residue_index_of_atom
    seen: set[tuple[int, int]] = set()
    pairs = _view(workspace.payload.bond_index, 0, "u32")
    for position in range(0, len(pairs), 2):
        i, j = pairs[position], pairs[position + 1]
        ri, rj = residue_of_atom[i], residue_of_atom[j]
        if ri == rj:
            continue
        left, right = workspace.payload.residues[ri], workspace.payload.residues[rj]
        # The polymer's own backbone. Consecutive in sequence, same chain, both
        # polymer — that is the chain, not a link.
        if (
            left.is_polymer and right.is_polymer
            and left.chain_index == right.chain_index
            and abs(left.sequence_index - right.sequence_index) == 1
        ):
            continue
        key = (min(ri, rj), max(ri, rj))
        if key in seen:
            continue
        seen.add(key)
        result.hits.append(
            AnalysisHit(
                atom_indices=[i, j],
                residue_ids=[left.id, right.id],
                value=round(workspace.separation(i, j), 3), unit="Å",
                label=f"{left.label} – {right.label}",
                detail=(
                    f"{workspace.index.atom_name(i)}–{workspace.index.atom_name(j)}"
                ),
            )
        )
        result.segments.append((i, j))
    result.summary = f"{len(result.hits)} covalent links between residues"
    return _finish(result)


# -------------------------------------------------------------- integrity


def alternate_locations(workspace: Workspace) -> AnalysisResult:
    result = AnalysisResult(
        kind="alternate_locations",
        method="residues with more than one altloc code among their atoms",
        parameters={},
    )
    altloc_ids = workspace.index.altloc_index_of_atom
    for position, entry in enumerate(workspace.payload.residues):
        codes = {
            altloc_ids[atom] for atom in range(entry.atom_start, entry.atom_end)
        }
        codes.discard(0)
        if len(codes) >= 1 and (len(codes) > 1 or 0 not in {
            altloc_ids[atom] for atom in range(entry.atom_start, entry.atom_end)
        }):
            labels = sorted(
                workspace.payload.altlocs[code] for code in codes
                if code < len(workspace.payload.altlocs)
            )
            result.hits.append(
                AnalysisHit(
                    atom_indices=list(range(entry.atom_start, entry.atom_end)),
                    residue_ids=[entry.id],
                    value=float(len(codes)), unit="locations",
                    severity="warning",
                    label=entry.label,
                    detail="alternate locations " + ", ".join(labels),
                )
            )
    result.summary = f"{len(result.hits)} residues with alternate locations"
    return _finish(result)


def occupancy_outliers(
    workspace: Workspace, parameters: AnalysisParameters | None = None
) -> AnalysisResult:
    parameters = parameters or AnalysisParameters()
    return _outliers(
        workspace, workspace.occupancy, "occupancy_outliers", "occupancy",
        parameters.outlier_sigma,
        extra="atoms with occupancy below 1.0 are also reported, because a "
              "partial occupancy is a modelling statement whether or not it is "
              "statistically unusual",
        absolute=lambda value: value < 1.0,
    )


def bfactor_outliers(
    workspace: Workspace, parameters: AnalysisParameters | None = None
) -> AnalysisResult:
    parameters = parameters or AnalysisParameters()
    return _outliers(
        workspace, workspace.bfactor, "bfactor_outliers", "B-factor",
        parameters.outlier_sigma,
    )


def _outliers(
    workspace: Workspace, values, kind: str, name: str, sigma: float,
    *, extra: str = "", absolute=None,
) -> AnalysisResult:
    result = AnalysisResult(
        kind=kind,  # type: ignore[arg-type]
        method=f"{name} more than {sigma:g} standard deviations from the mean",
        parameters={"sigma": sigma},
        limitations=[extra] if extra else [],
    )
    if not values:
        result.summary = f"no {name} values in this structure"
        return result
    count = len(values)
    mean = sum(values) / count
    variance = sum((value - mean) ** 2 for value in values) / count
    deviation = math.sqrt(variance)
    if deviation <= 0:
        result.summary = f"every {name} is {mean:g}"
        return result

    for atom in range(min(count, workspace.payload.atom_count)):
        value = values[atom]
        z = abs(value - mean) / deviation
        flagged = z > sigma or (absolute is not None and absolute(value))
        if not flagged:
            continue
        result.hits.append(
            AnalysisHit(
                atom_indices=[atom],
                residue_ids=[workspace.residue_of(atom)],
                value=round(value, 3), unit="",
                severity="warning",
                label=f"{workspace.index.atom_name(atom)} of {workspace.residue_of(atom)}",
                detail=f"{name} {value:.2f}, {z:.1f}σ from a mean of {mean:.2f}",
            )
        )
        if len(result.hits) >= HIT_LIMIT:
            break
    result.summary = f"{len(result.hits)} {name} outliers (mean {mean:.2f}, σ {deviation:.2f})"
    return _finish(result)


def chain_breaks(workspace: Workspace) -> AnalysisResult:
    """Where a polymer chain is discontinuous.

    Read from the same trace breaks the renderer refuses to draw across, so the
    list and the picture cannot disagree.
    """
    result = AnalysisResult(
        kind="chain_breaks",
        method=(
            "positions where the polymer trace is discontinuous, by the same "
            "criterion the renderer uses to refuse to draw across a gap"
        ),
        parameters={},
    )
    payload = workspace.payload
    trace_residues = _view(payload.trace_residue_index, 0, "u32")
    offsets = payload.trace_offsets or [0]
    for position in payload.trace_breaks:
        if position + 1 >= len(trace_residues):
            continue
        before = payload.residues[trace_residues[position]]
        after = payload.residues[trace_residues[position + 1]]
        result.hits.append(
            AnalysisHit(
                atom_indices=[before.atom_start, after.atom_start],
                residue_ids=[before.id, after.id],
                value=float(after.resseq - before.resseq - 1), unit="residues",
                severity="warning",
                label=f"chain {before.chain} between {before.label} and {after.label}",
                detail=(
                    f"{after.resseq - before.resseq - 1} residues unaccounted for "
                    f"between {before.resseq} and {after.resseq}"
                ),
            )
        )
        result.segments.append((before.atom_start, after.atom_start))
    result.summary = f"{len(result.hits)} chain breaks"
    return _finish(result)


def unusual_valence(workspace: Workspace) -> AnalysisResult:
    """Atoms with more or fewer bonds than their element normally forms.

    Element-keyed and deliberately coarse: this catches an atom bonded to six
    neighbours where it should have four, which is usually two records at the
    same coordinates or a badly placed hydrogen. It is not a chemistry checker
    and says so.
    """
    #: Usual heavy-atom connectivity by element. A range, not a number, because
    #: an oxygen is 1 in a carbonyl and 2 in an ether and both are ordinary.
    expected = {
        "C": (1, 4), "N": (1, 4), "O": (1, 2), "S": (1, 6), "P": (1, 6),
        "SE": (1, 2), "F": (1, 1), "CL": (1, 1), "BR": (1, 1), "I": (1, 1),
        "H": (1, 1), "D": (1, 1), "B": (1, 4), "SI": (1, 4),
    }
    result = AnalysisResult(
        kind="unusual_valence",
        method=(
            "atoms whose number of covalent bonds falls outside the usual range "
            "for their element; monatomic residues are exempt"
        ),
        parameters={},
        limitations=[
            "this counts bonds, it does not check bond orders, formal charges "
            "or hybridisation — a correct valence here is not a correct molecule",
            "bonds come from distance geometry, so an atom pair modelled too "
            "close together produces a spurious bond and therefore a spurious "
            "valence problem",
            "a structure deposited without hydrogens has lower heavy-atom "
            "connectivity throughout; the ranges here are heavy-atom counts and "
            "do not distinguish a missing hydrogen from a missing heavy atom",
        ],
    )
    partners = workspace.index.partners()
    for atom in range(workspace.payload.atom_count):
        symbol = workspace.elements[atom]
        window = expected.get(symbol)
        if window is None:
            continue

        # A residue of one atom is a monatomic species — an ion, or a water
        # oxygen in a structure deposited without hydrogens. Having no bonds is
        # what it is supposed to look like. Without this exemption every water
        # in a hydrogen-free structure was reported as a valence defect, which
        # on one 16,000-atom fixture was 976 findings, none of them real.
        entry = workspace.residue_entry(atom)
        if entry.atom_end - entry.atom_start == 1:
            continue

        degree = len(partners.get(atom, ()))
        if window[0] <= degree <= window[1]:
            continue
        result.hits.append(
            AnalysisHit(
                atom_indices=[atom],
                residue_ids=[workspace.residue_of(atom)],
                value=float(degree), unit="bonds",
                severity="warning",
                label=f"{workspace.index.atom_name(atom)} of {workspace.residue_of(atom)}",
                detail=(
                    f"{symbol} with {degree} bonds; {window[0]}–{window[1]} is usual"
                ),
            )
        )
        if len(result.hits) >= HIT_LIMIT:
            break
    result.summary = f"{len(result.hits)} atoms with unusual connectivity"
    return _finish(result)


#: Every analysis that can run with no argument beyond the workspace, for the
#: interface to offer as a menu. Kept as a mapping rather than discovered by
#: introspection so adding one is a deliberate act with a name the UI can show.
WHOLE_STRUCTURE_ANALYSES: dict[str, str] = {
    "hydrogen_bonds": "Hydrogen bonds",
    "clashes": "Severe clashes",
    "salt_bridges": "Salt-bridge candidates",
    "disulfides": "Disulfide bridges",
    "metal_coordination": "Metal coordination",
    "covalent_links": "Covalent links",
    "alternate_locations": "Alternate locations",
    "unusual_valence": "Unusual valence",
    "occupancy_outliers": "Occupancy outliers",
    "bfactor_outliers": "B-factor outliers",
    "chain_breaks": "Chain breaks",
}


def run_whole_structure(
    workspace: Workspace, kind: str, parameters: AnalysisParameters | None = None
) -> AnalysisResult:
    """Dispatch a whole-structure analysis by name."""
    parameters = parameters or AnalysisParameters()
    table = {
        "hydrogen_bonds": lambda: hydrogen_bonds(workspace, parameters),
        "clashes": lambda: clashes(workspace, parameters),
        "salt_bridges": lambda: salt_bridges(workspace, parameters),
        "disulfides": lambda: disulfides(workspace, parameters),
        "metal_coordination": lambda: metal_coordination(workspace, parameters),
        "covalent_links": lambda: covalent_links(workspace),
        "alternate_locations": lambda: alternate_locations(workspace),
        "unusual_valence": lambda: unusual_valence(workspace),
        "occupancy_outliers": lambda: occupancy_outliers(workspace, parameters),
        "bfactor_outliers": lambda: bfactor_outliers(workspace, parameters),
        "chain_breaks": lambda: chain_breaks(workspace),
    }
    if kind not in table:
        raise ValueError(
            f"{kind!r} is not a whole-structure analysis. "
            f"Available: {', '.join(sorted(table))}"
        )
    return table[kind]()
