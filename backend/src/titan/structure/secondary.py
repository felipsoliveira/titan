"""Secondary structure, computed from coordinates.

**A PDB that carries no HELIX or SHEET records is not a protein without
secondary structure.** Most files this program is given have none — the
fixtures here have none, and gemmi reads zero helices and zero sheets from
them — and treating that absence as an answer is why the polymer was drawn as
an honest tube and labelled as one. The records, when present, are the
depositor's annotation; the fold is in the coordinates either way.

So this computes it, by the method that is the reference for the question:
**DSSP** (Kabsch & Sander 1983). A backbone hydrogen bond is decided by an
electrostatic energy,

    E = 0.084 · 332 · (1/r_ON + 1/r_CH − 1/r_OH − 1/r_CN)   kcal/mol

with partial charges of −0.42 e on the carbonyl oxygen and +0.20 e on the amide
hydrogen, and a bond declared when **E < −0.5 kcal/mol**. Helices are
repetitive n-turns — n+4 for α, n+3 for 3₁₀, n+5 for π — and strands are
ladders of parallel or antiparallel bridges.

**Why DSSP and not something cheaper.** Backbone φ/ψ heuristics need no
hydrogen bonds and are fast, but they misplace the ends of every element, which
is exactly where a cartoon is looked at. STRIDE agrees marginally better with
crystallographers' own annotations but adds a propensity table fitted to a
dataset, and this program would then be shipping that dataset's opinion. P-SEA
works from Cα alone and is for coarse models. DSSP needs only N, CA, C and O,
introduces no dependency, and its output is defensible: "this is the
Kabsch–Sander criterion" is a claim that can be checked, and "we guessed from
dihedrals" is not.

**The amide hydrogen is placed, not invented.** Crystal structures rarely carry
it. DSSP's own construction is used: 1 Å from N, antiparallel to the preceding
residue's C=O. A structure that already has backbone H atoms could use them;
this does not yet, and says so in the provenance.

**Cost.** The naive form compares every residue with every other, which is the
shape that froze this application once before at 17k atoms. Partners are found
through a uniform grid keyed on the carbonyl oxygen, so the work is linear in
residues rather than quadratic — see `_HBondIndex`.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Iterable, Literal, Sequence

from pydantic import BaseModel, Field

#: The eight DSSP states, plus the blank. Kept whole rather than reduced at the
#: point of assignment: the renderer wants three shapes, but a panel that says
#: "3₁₀ helix" is telling the user something a ribbon cannot.
DsspState = Literal["H", "G", "I", "E", "B", "T", "S", "-"]

#: What a cartoon actually draws. The reduction is one place, and it is here so
#: the renderer never invents its own.
CartoonShape = Literal["helix", "sheet", "loop"]

_SHAPE_OF: dict[str, CartoonShape] = {
    "H": "helix", "G": "helix", "I": "helix",
    "E": "sheet", "B": "sheet",
    "T": "loop", "S": "loop", "-": "loop",
}

#: Kabsch & Sander's constant: 0.084 · 332, from the partial charges −0.42 e
#: and +0.20 e on the carbonyl oxygen and the amide hydrogen.
_COUPLING = 0.084 * 332.0

#: A bond below this energy is a bond. The paper's threshold, unmodified.
_HBOND_ENERGY = -0.5

#: Beyond this the energy cannot reach the threshold, so the grid need look no
#: further. Derived from the formula rather than chosen: at 5.2 Å the closest
#: term is already too small.
_MAX_PARTNER_DISTANCE = 5.5

#: Below this two backbone atoms are not two atoms. DSSP guards the same way;
#: without it a duplicated residue divides by zero and reports a bond of
#: negative infinity to itself.
_MIN_SEPARATION = 0.5

ALGORITHM = "dssp"
ALGORITHM_VERSION = 1
ALGORITHM_REFERENCE = (
    "Kabsch W, Sander C (1983) Dictionary of protein secondary structure. "
    "Biopolymers 22:2577-2637"
)


class SecondaryStructure(BaseModel):
    """The assignment for one chain's worth of residues, and how it was made."""

    #: One state per residue, in the order they were given.
    states: list[str] = Field(default_factory=list)
    #: The same, reduced to what a cartoon draws.
    shapes: list[str] = Field(default_factory=list)
    #: Residue ids, so a consumer joins on identity rather than on position.
    residue_ids: list[str] = Field(default_factory=list)

    #: `deposited` when read from HELIX/SHEET records, `computed` when derived
    #: from coordinates. Only `computed` exists today; the field is here so a
    #: consumer never has to infer which it got.
    source: Literal["deposited", "computed"] = "computed"
    algorithm: str = ALGORITHM
    algorithm_version: int = ALGORITHM_VERSION
    reference: str = ALGORITHM_REFERENCE
    #: True when the amide hydrogens were constructed rather than read.
    hydrogens_constructed: bool = True

    #: What it was computed *from*, so a cached result can be invalidated on
    #: the thing that would change it rather than on a file name.
    topology_hash: str = ""
    coordinate_hash: str = ""
    #: The frame, or "reference" for a static structure. During playback the
    #: assignment is held from the reference frame — see `parameters`.
    reference_frame: str = "reference"
    #: Every number that changes the answer, recorded rather than implied.
    parameters: dict[str, float] = Field(default_factory=dict)

    #: Residues that could not be assigned because the backbone was incomplete.
    incomplete_backbone: list[str] = Field(default_factory=list)
    #: Counts by shape, for a diagnostic that does not have to walk the list.
    summary: dict[str, int] = Field(default_factory=dict)

    @property
    def identity(self) -> str:
        """One string that changes whenever the answer would."""
        return (
            f"{self.algorithm}/{self.algorithm_version}/"
            f"{self.topology_hash[:16]}/{self.coordinate_hash[:16]}"
        )

    def shape_of(self, residue_id: str) -> CartoonShape:
        try:
            return _SHAPE_OF.get(self.states[self.residue_ids.index(residue_id)], "loop")
        except ValueError:
            return "loop"


@dataclass
class BackboneResidue:
    """One residue's backbone, as the assignment needs it.

    Deliberately not the project's `Residue`: this runs over whatever a caller
    can supply — a snapshot, a topology, a trajectory frame — and asking every
    one of those to become a `Residue` first would be the expensive part.
    """

    residue_id: str
    chain: str
    #: Sequence position within its chain, so a gap is visible as a gap.
    seq: int
    n: tuple[float, float, float] | None = None
    ca: tuple[float, float, float] | None = None
    c: tuple[float, float, float] | None = None
    o: tuple[float, float, float] | None = None
    #: Constructed in `_place_amide_hydrogens`, never read from the file yet.
    h: tuple[float, float, float] | None = field(default=None)

    @property
    def complete(self) -> bool:
        return None not in (self.n, self.ca, self.c, self.o)


#: The four backbone atoms, by the names every PDB and every MD toolkit topology
#: uses for them. Nothing else in this module reads an atom name.
_BACKBONE = {"N": "n", "CA": "ca", "C": "c", "O": "o"}


def backbone_from_snapshot(snapshot, *, chain: str | None = None) -> list[BackboneResidue]:
    """Pull the backbone out of a `Snapshot`, in file order.

    Only polymer residues are offered: a ligand has no backbone and a water
    that happens to carry an atom called `O` must not become an acceptor for
    the protein's helices.

    Residues are named by the **canonical key** — the same `uid_key` the scene
    and the geometry payload use — because the assignment is joined back onto
    those residues by id. `str(uid)` is a different, shorter spelling (`A/1`
    against `1/A/1#1`), and using it here produced an assignment that matched
    nothing and silently left every residue unassigned.
    """
    from titan.presentation.scene import uid_key

    out: list[BackboneResidue] = []
    for residue in snapshot.residues:
        if residue.residue_class not in ("amino_acid", "protein"):
            continue
        if chain is not None and residue.uid.chain != chain:
            continue

        entry = BackboneResidue(
            residue_id=uid_key(residue.uid),
            chain=residue.uid.chain,
            seq=residue.uid.resseq,
        )
        for atom in residue.atoms:
            slot = _BACKBONE.get(atom.name.strip())
            # The first altloc wins, consistently: mixing A and B backbones
            # would produce a fold that exists in neither.
            if slot and getattr(entry, slot) is None:
                setattr(entry, slot, (atom.x, atom.y, atom.z))
        out.append(entry)
    return out


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    return math.dist(a, b)


def _place_amide_hydrogens(residues: list[BackboneResidue]) -> None:
    """DSSP's construction: 1 Å from N, opposite the preceding C=O.

    The first residue of every chain has no preceding carbonyl and therefore no
    amide hydrogen — it cannot donate, which is correct and not a gap to fill.
    """
    for index, residue in enumerate(residues):
        if residue.n is None:
            continue
        previous = residues[index - 1] if index > 0 else None
        if (
            previous is None
            or previous.chain != residue.chain
            or previous.seq + 1 != residue.seq
            or previous.c is None
            or previous.o is None
        ):
            continue

        cx, cy, cz = previous.c
        ox, oy, oz = previous.o
        dx, dy, dz = cx - ox, cy - oy, cz - oz
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length < _MIN_SEPARATION:
            continue
        nx, ny, nz = residue.n
        residue.h = (nx + dx / length, ny + dy / length, nz + dz / length)


class _HBondIndex:
    """Which residues are close enough to be hydrogen-bond partners.

    A uniform grid over the carbonyl oxygens, cell size `_MAX_PARTNER_DISTANCE`,
    so a donor consults 27 cells instead of every acceptor in the protein. The
    naive form is quadratic in residues, which is the shape that once turned a
    17,000-atom load into 67 seconds of pure Python.
    """

    def __init__(self, residues: list[BackboneResidue]) -> None:
        self._cell = _MAX_PARTNER_DISTANCE
        self._buckets: dict[tuple[int, int, int], list[int]] = {}
        for index, residue in enumerate(residues):
            if residue.o is None:
                continue
            self._buckets.setdefault(self._key(residue.o), []).append(index)

    def _key(self, point: Sequence[float]) -> tuple[int, int, int]:
        return (
            int(math.floor(point[0] / self._cell)),
            int(math.floor(point[1] / self._cell)),
            int(math.floor(point[2] / self._cell)),
        )

    def near(self, point: Sequence[float]) -> Iterable[int]:
        cx, cy, cz = self._key(point)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    yield from self._buckets.get((cx + dx, cy + dy, cz + dz), ())


def hbond_energy(
    donor: BackboneResidue, acceptor: BackboneResidue
) -> float | None:
    """Kabsch–Sander energy for donor N–H ⋯ O=C acceptor, or None.

    None means the pair cannot be evaluated — a missing atom, or two atoms on
    top of each other — and is not the same as a weak bond.
    """
    if donor.h is None or donor.n is None:
        return None
    if acceptor.o is None or acceptor.c is None:
        return None

    r_on = _distance(acceptor.o, donor.n)
    r_ch = _distance(acceptor.c, donor.h)
    r_oh = _distance(acceptor.o, donor.h)
    r_cn = _distance(acceptor.c, donor.n)
    if min(r_on, r_ch, r_oh, r_cn) < _MIN_SEPARATION:
        return None

    return _COUPLING * (1.0 / r_on + 1.0 / r_ch - 1.0 / r_oh - 1.0 / r_cn)


#: Coordinates are hashed at this precision. Finer than the assignment can
#: distinguish — a hydrogen bond does not change on the fourth decimal — and
#: coarse enough that a round trip through a text format does not invalidate
#: the cache for nothing.
_COORDINATE_PRECISION = 3


def topology_hash(residues: list[BackboneResidue]) -> str:
    """Identity of the *topology*: which residues, in which order, in which chain.

    Not the file. Two files with the same residues give the same hash and share
    a cache entry; renaming a file changes nothing, and inserting a residue
    changes everything, which is the behaviour a cache needs.
    """
    digest = hashlib.sha256()
    for entry in residues:
        digest.update(f"{entry.chain}|{entry.seq}|{entry.residue_id}\n".encode())
    return digest.hexdigest()


def coordinate_hash(residues: list[BackboneResidue]) -> str:
    """Identity of the coordinates the assignment would read.

    Only the four backbone atoms, because only they are read. A side chain
    moving does not change the fold's hydrogen bonds and must not invalidate
    the assignment — during a trajectory that would be every frame.
    """
    digest = hashlib.sha256()
    for entry in residues:
        for point in (entry.n, entry.ca, entry.c, entry.o):
            if point is None:
                digest.update(b"-")
                continue
            digest.update(
                ",".join(f"{v:.{_COORDINATE_PRECISION}f}" for v in point).encode()
            )
        digest.update(b"\n")
    return digest.hexdigest()


#: In-process memo, keyed on what would change the answer. Bounded, because a
#: trajectory would otherwise accumulate one entry per frame it touched.
_CACHE: dict[str, SecondaryStructure] = {}
_CACHE_LIMIT = 8


def assign_cached(
    residues: list[BackboneResidue], *, reference_frame: str = "reference"
) -> SecondaryStructure:
    """`assign`, memoised on the topology and the backbone coordinates.

    **The key is content, never a path.** A cache keyed on a file name returns
    the previous answer for a structure that has been minimised, re-imaged or
    had a residue inserted — and a cartoon drawn from a stale assignment is a
    claim about a fold that is no longer there.
    """
    topology = topology_hash(residues)
    coordinates = coordinate_hash(residues)
    key = f"{ALGORITHM}/{ALGORITHM_VERSION}/{topology}/{coordinates}"

    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    result = assign(residues)
    result.topology_hash = topology
    result.coordinate_hash = coordinates
    result.reference_frame = reference_frame

    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.pop(next(iter(_CACHE)))
    _CACHE[key] = result
    return result


def clear_cache() -> None:
    """For tests, and for a session that has changed structure."""
    _CACHE.clear()


def assign(residues: list[BackboneResidue]) -> SecondaryStructure:
    """Assign secondary structure to a list of backbone residues, in order."""
    _place_amide_hydrogens(residues)

    incomplete = [r.residue_id for r in residues if not r.complete]
    index = _HBondIndex(residues)

    # bonded[i] is the set of acceptors residue i donates to.
    bonded: list[set[int]] = [set() for _ in residues]
    for i, donor in enumerate(residues):
        if donor.h is None or donor.n is None:
            continue
        for j in index.near(donor.n):
            if j == i:
                continue
            acceptor = residues[j]
            # Neighbours in sequence cannot form a backbone hydrogen bond; DSSP
            # excludes them, and including them turns every chain into a helix.
            if acceptor.chain == donor.chain and abs(acceptor.seq - donor.seq) < 2:
                continue
            if acceptor.o is None:
                continue
            if _distance(donor.n, acceptor.o) > _MAX_PARTNER_DISTANCE:
                continue
            energy = hbond_energy(donor, acceptor)
            if energy is not None and energy < _HBOND_ENERGY:
                bonded[i].add(j)

    states = _assign_states(residues, bonded)
    shapes = [_SHAPE_OF.get(state, "loop") for state in states]

    summary: dict[str, int] = {"helix": 0, "sheet": 0, "loop": 0}
    for shape in shapes:
        summary[shape] = summary.get(shape, 0) + 1

    return SecondaryStructure(
        states=states,
        shapes=shapes,
        residue_ids=[r.residue_id for r in residues],
        incomplete_backbone=incomplete,
        summary=summary,
        parameters={
            "hbond_energy_threshold": _HBOND_ENERGY,
            "coupling": _COUPLING,
            "max_partner_distance": _MAX_PARTNER_DISTANCE,
        },
    )


def _same_chain_offset(
    residues: list[BackboneResidue], i: int, offset: int
) -> int | None:
    """The index `offset` residues along, if it is contiguous in the same chain.

    Walking by list index alone would step across a chain break or a numbering
    gap and declare a helix that spans two chains.
    """
    j = i + offset
    if j < 0 or j >= len(residues):
        return None
    if residues[j].chain != residues[i].chain:
        return None
    if residues[j].seq != residues[i].seq + offset:
        return None
    return j


def _assign_states(
    residues: list[BackboneResidue], bonded: list[set[int]]
) -> list[str]:
    """Turns and bridges into the eight states, in DSSP's precedence."""
    count = len(residues)
    states: list[str] = ["-"] * count

    # n-turns: residue i has an n-turn when CO(i) accepts from NH(i+n).
    turns: dict[int, list[bool]] = {n: [False] * count for n in (3, 4, 5)}
    for n in (3, 4, 5):
        for i in range(count):
            j = _same_chain_offset(residues, i, n)
            if j is None:
                continue
            if i in bonded[j]:
                turns[n][i] = True

    # Bridges, for the sheets. Two residues form a bridge on the parallel or
    # antiparallel hydrogen-bond pattern; a ladder of them is a strand.
    #
    # **Candidates come from the bond graph, not from every pair.** Every one of
    # the four patterns needs at least one hydrogen bond between {i−1, i, i+1}
    # and {j−1, j, j+1}, so a pair with no bond anywhere in that neighbourhood
    # cannot be a bridge and never needs testing. Scanning all pairs is
    # quadratic, which is the shape that froze this application at 17k atoms —
    # and which `test_the_assignment_is_linear_in_residues` measured here at
    # sixteen times the work for four times the residues.
    bridge = [False] * count
    candidates: set[tuple[int, int]] = set()
    for donor, acceptors in enumerate(bonded):
        for acceptor in acceptors:
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    i, j = donor + di, acceptor + dj
                    if i < 1 or j < 1 or i >= count - 1 or j >= count - 1:
                        continue
                    if abs(i - j) < 3:
                        continue
                    candidates.add((i, j) if i < j else (j, i))

    for i, j in candidates:
        if _is_bridge(residues, bonded, i, j):
            bridge[i] = True
            bridge[j] = True

    # Precedence: helices claim a residue before strands, and the longest helix
    # wins, which is DSSP's order and matters where a 3₁₀ turn caps an α helix.
    for n, code in ((4, "H"), (3, "G"), (5, "I")):
        flags = turns[n]
        for i in range(count - 1):
            if not (flags[i] and flags[i + 1]):
                continue
            for k in range(i + 1, i + n + 1):
                if k < count and states[k] == "-":
                    states[k] = code

    for i in range(count):
        if states[i] == "-" and bridge[i]:
            states[i] = "E"

    # Turns that did not become helices are still turns, and are drawn as loop.
    for n in (3, 4, 5):
        for i in range(count):
            if turns[n][i]:
                for k in range(i + 1, min(i + n, count)):
                    if states[k] == "-":
                        states[k] = "T"

    return states


def _is_bridge(
    residues: list[BackboneResidue], bonded: list[set[int]], i: int, j: int
) -> bool:
    """DSSP's bridge test, both senses.

    Parallel:      CO(i−1)→NH(j) and CO(j)→NH(i+1)
                or CO(j−1)→NH(i) and CO(i)→NH(j+1)
    Antiparallel:  CO(i)→NH(j)   and CO(j)→NH(i)
                or CO(i−1)→NH(j+1) and CO(j−1)→NH(i+1)

    Written in terms of *donors*: `bonded[d]` holds what d donates to, so
    "CO(a) accepts from NH(b)" is `a in bonded[b]`.
    """
    im = _same_chain_offset(residues, i, -1)
    ip = _same_chain_offset(residues, i, +1)
    jm = _same_chain_offset(residues, j, -1)
    jp = _same_chain_offset(residues, j, +1)

    if None not in (im, ip):
        if im in bonded[j] and j in bonded[ip]:      # type: ignore[index]
            return True
    if None not in (jm, jp):
        if jm in bonded[i] and i in bonded[jp]:      # type: ignore[index]
            return True

    if i in bonded[j] and j in bonded[i]:
        return True
    if None not in (im, ip, jm, jp):
        if im in bonded[jp] and jm in bonded[ip]:    # type: ignore[index]
            return True
    return False
