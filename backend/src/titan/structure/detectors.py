"""Detectors: everything the Inspector notices, and nothing it decides.

Each detector returns diagnostics plus *suggested* operations. A suggestion
carries `origin="suggested"` and is inert until something confirms it, so the
Inspector can be run on any structure without the risk of it quietly rewriting
chemistry.

The confidence levels are meant literally. A disulfide backed by an `SSBOND`
record and a 2.05 Å SG–SG distance is high confidence. A histidine tautomer
inferred from the geometry of nearby heavy atoms is moderate at best, and this
module says so rather than presenting it as a pKa prediction.
"""

from __future__ import annotations

import math
from typing import Iterable, Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.structure.identity import ResidueUID
from titan.structure.operations import (
    AnyOperation,
    AssignHistidineState,
    CreateDisulfideBond,
    RenameResidue,
    RenumberResidue,
    SelectAlternateLocation,
    SetTerminus,
)
from titan.structure.snapshot import (
    Atom,
    Residue,
    StructureSnapshot,
    peptide_bonded,
    sulfur_pairs,
)

#: Heavy-atom separation at which an N/O pair can plausibly hydrogen bond.
HBOND_CUTOFF = 3.5

#: A metal this close to a histidine nitrogen is coordinating it.
METAL_COORDINATION_CUTOFF = 2.8

#: SG-SG range for a genuine disulfide. Real bridges cluster near 2.03 A.
DISULFIDE_MIN = 1.6
DISULFIDE_MAX = 2.5

#: Above this pKa at the target pH, a histidine is protonated (HIP).
DEFAULT_PH = 7.0

_METALS = {
    "MG", "ZN", "CA", "MN", "FE", "CU", "NI", "CO", "CD", "HG", "NA", "K",
    "LI", "PT", "PD", "AG", "AL",
}

#: Atom names that can donate a hydrogen bond when protonated.
_DONOR_NAMES = {
    "N", "NE", "NH1", "NH2", "ND1", "ND2", "NE1", "NE2", "NZ", "OG", "OG1",
    "OH", "OW", "O", "SG",
}

#: Atom names that are acceptor-only.
_ACCEPTOR_ONLY = {"O", "OD1", "OD2", "OE1", "OE2", "OXT", "OG", "OG1", "OH"}


class SpatialIndex:
    """A uniform grid over heavy atoms, for neighbour queries."""

    def __init__(self, snapshot: StructureSnapshot, cell: float = 4.0) -> None:
        self.cell = cell
        self._cells: dict[tuple[int, int, int], list[tuple[Residue, Atom]]] = {}
        for residue in snapshot.residues:
            for atom in residue.atoms:
                if atom.is_hydrogen:
                    continue
                self._cells.setdefault(self._key(atom.x, atom.y, atom.z), []).append(
                    (residue, atom)
                )

    def _key(self, x: float, y: float, z: float) -> tuple[int, int, int]:
        c = self.cell
        return (int(math.floor(x / c)), int(math.floor(y / c)), int(math.floor(z / c)))

    def near(
        self, atom: Atom, radius: float
    ) -> list[tuple[Residue, Atom, float]]:
        cx, cy, cz = self._key(atom.x, atom.y, atom.z)
        span = int(math.ceil(radius / self.cell))
        found: list[tuple[Residue, Atom, float]] = []
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                for dz in range(-span, span + 1):
                    for residue, other in self._cells.get((cx + dx, cy + dy, cz + dz), ()):
                        if other is atom:
                            continue
                        distance = atom.distance_to(other)
                        if distance <= radius:
                            found.append((residue, other, distance))
        return sorted(found, key=lambda item: item[2])


class DetectionResult(BaseModel):
    """Diagnostics plus the operations they suggest."""

    diagnostics: list[Diagnostic] = Field(default_factory=list)
    operations: list[AnyOperation] = Field(default_factory=list)

    def extend(self, other: "DetectionResult") -> "DetectionResult":
        self.diagnostics.extend(other.diagnostics)
        self.operations.extend(other.operations)
        return self

    @property
    def blocking(self) -> list[Diagnostic]:
        return [d for d in self.diagnostics if d.blocking]


# --------------------------------------------------------- identity hazards


def detect_identity_hazards(snapshot: StructureSnapshot) -> DetectionResult:
    """Find residues tleap's PDB reader would conflate.

    tleap starts a new residue when `(resName, resSeq, iCode)` changes from the
    previous record — **the chain identifier is not part of that test**. Two
    consecutive residues sharing those three fields therefore merge into one,
    and the surplus atoms are dropped with only a generic warning.

    That is not a hypothesis. In the PfPK2 tetramer the four K⁺ ions are written
    on consecutive lines as `K 704` in chains A, B, C and D, and three of them
    were silently discarded. The eight Mg²⁺ ions share numbers across chains
    too, but their numbering alternates so no two adjacent records collide, and
    all eight survived. The difference is adjacency, nothing else.

    So consecutive collisions are errors — they will happen. Non-adjacent
    collisions are warnings: harmless today, and a merge as soon as anything
    reorders the file.
    """
    result = DetectionResult()
    residues = sorted(snapshot.residues, key=lambda r: r.order)

    merging: list[list[Residue]] = []
    run: list[Residue] = []
    for previous, current in zip(residues, residues[1:]):
        same = (
            previous.name == current.name
            and previous.uid.chainless_key == current.uid.chainless_key
        )
        if same:
            if not run:
                run = [previous]
            run.append(current)
        elif run:
            merging.append(run)
            run = []
    if run:
        merging.append(run)

    for group in merging:
        names = ", ".join(str(r.uid) for r in group)
        result.diagnostics.append(
            Diagnostic(
                code="INSPECT.RESIDUES_WILL_MERGE",
                severity="error",
                title=(
                    f"{len(group)} consecutive {group[0].name} residues share residue "
                    f"number {group[0].uid.resseq}"
                ),
                detail=(
                    "tleap identifies residues by name, number and insertion code, "
                    "ignoring the chain. These are adjacent in the file, so tleap will "
                    f"merge them into one residue and discard {len(group) - 1} of them "
                    "with only a warning.\n\n"
                    f"Affected: {names}"
                ),
                source="inspector.identity",
                location=group[0].name,
                hint="Renumber them so every copy has a distinct residue number.",
            )
        )

    # Latent collisions among non-polymer residues only. In a homomultimer every
    # polymer residue shares its number across chains by design — ALA 140 exists
    # in A, B, C and D — and those never become adjacent because the rest of each
    # chain sits between them. Reporting them would bury the real finding under
    # one warning per residue per chain.
    by_key: dict[tuple, list[Residue]] = {}
    for residue in residues:
        if residue.is_polymer:
            continue
        by_key.setdefault((residue.name, *residue.uid.chainless_key), []).append(residue)

    merged_uids = {r.uid for group in merging for r in group}
    for key, group in sorted(by_key.items(), key=lambda item: str(item[0])):
        if len(group) < 2 or all(r.uid in merged_uids for r in group):
            continue
        result.diagnostics.append(
            Diagnostic(
                code="INSPECT.AMBIGUOUS_RESIDUE_IDENTITY",
                severity="warning",
                title=(
                    f"{len(group)} {group[0].name} residues share residue number "
                    f"{group[0].uid.resseq} in different chains"
                ),
                detail=(
                    "They are not adjacent in the file, so tleap builds them "
                    "separately today. Any step that reorders records — a sort, a "
                    "rewrite, pdb4amber — turns this into a silent merge.\n\n"
                    + ", ".join(str(r.uid) for r in group)
                ),
                source="inspector.identity",
                location=str(key[0]),
                hint="Global renumbering of non-polymer residues removes the ambiguity.",
            )
        )

    result.operations.extend(_propose_renumbering(snapshot))
    return result


def _propose_renumbering(snapshot: StructureSnapshot) -> list[AnyOperation]:
    """Give every non-polymer residue a globally unique number.

    Polymer residues keep their numbering: it is what the user, the literature
    and every downstream mask refer to. Only the heteroatoms are renumbered, and
    the mapping back to the original identity is recorded.
    """
    non_polymer = [r for r in snapshot.non_polymer_residues]
    if not non_polymer:
        return []

    highest = max(
        (r.uid.resseq for r in snapshot.polymer_residues), default=0
    )
    taken = {r.uid.resseq for r in snapshot.polymer_residues}

    operations: list[AnyOperation] = []
    next_number = highest + 1
    for residue in sorted(non_polymer, key=lambda r: r.order):
        while next_number in taken:
            next_number += 1
        if residue.uid.resseq != next_number:
            operations.append(
                RenumberResidue(
                    target=residue.uid,
                    to_resseq=next_number,
                    reason=(
                        f"{residue.name} {residue.uid} renumbered so no two non-polymer "
                        "residues share an identity tleap could merge"
                    ),
                    origin="suggested",
                    confidence="high",
                    evidence={"original_resseq": str(residue.uid.resseq)},
                )
            )
        taken.add(next_number)
        next_number += 1

    return operations


# ---------------------------------------------------------------- altlocs


AltlocPolicy = Literal["highest_occupancy", "first", "manual"]


def detect_altlocs(
    snapshot: StructureSnapshot, *, policy: AltlocPolicy = "highest_occupancy"
) -> DetectionResult:
    """Group alternate conformations and propose one per residue.

    Selection is per residue, never per atom. Picking the highest-occupancy atom
    independently would assemble a conformation that exists in no observation —
    half of conformer A and half of B, with bond lengths belonging to neither.
    """
    result = DetectionResult()

    for residue in snapshot.residues:
        codes = residue.altlocs
        if not codes:
            continue

        occupancies: dict[str, float] = {}
        for code in codes:
            atoms = [a for a in residue.atoms if a.altloc.strip() == code]
            occupancies[code] = (
                sum(a.occupancy for a in atoms) / len(atoms) if atoms else 0.0
            )

        ranked = sorted(occupancies.items(), key=lambda item: (-item[1], item[0]))
        best, best_occupancy = ranked[0]
        runner_up = ranked[1] if len(ranked) > 1 else None
        tied = runner_up is not None and abs(runner_up[1] - best_occupancy) < 0.05

        if tied:
            result.diagnostics.append(
                Diagnostic(
                    code="INSPECT.ALTLOC_TIE",
                    severity="error",
                    title=(
                        f"{residue.label}: alternate locations {best} and "
                        f"{runner_up[0]} have equal occupancy"
                    ),
                    detail=(
                        "Occupancies "
                        + ", ".join(f"{c}={o:.2f}" for c, o in ranked)
                        + ". There is no basis for choosing automatically, and the two "
                        "conformations may represent different functional states."
                    ),
                    source="inspector.altloc",
                    location=str(residue.uid),
                    hint="Choose the conformation explicitly for this residue.",
                )
            )
            continue

        discard = [code for code in codes if code != best]
        result.diagnostics.append(
            Diagnostic(
                code="INSPECT.ALTLOC_PRESENT",
                severity="info",
                title=f"{residue.label}: {len(codes)} alternate conformations",
                detail=(
                    "Occupancies "
                    + ", ".join(f"{c}={o:.2f}" for c, o in ranked)
                    + f". Conformation {best} is proposed; the whole residue is taken "
                    "from it so the geometry stays internally consistent."
                ),
                source="inspector.altloc",
                location=str(residue.uid),
            )
        )
        result.operations.append(
            SelectAlternateLocation(
                target=residue.uid,
                keep=best,
                discard=discard,
                occupancy=round(best_occupancy, 3),
                reason=(
                    f"{residue.label}: keep conformation {best} "
                    f"(occupancy {best_occupancy:.2f})"
                ),
                origin="suggested" if policy == "manual" else "suggested",
                confidence="high" if best_occupancy - (runner_up[1] if runner_up else 0) > 0.2
                else "moderate",
                evidence={"occupancies": ", ".join(f"{c}={o:.2f}" for c, o in ranked)},
            )
        )

    return result


# -------------------------------------------------------------- disulfides


def detect_disulfides(snapshot: StructureSnapshot) -> DetectionResult:
    """Propose CYS -> CYX pairs from records and geometry."""
    result = DetectionResult()
    cysteines = [r for r in snapshot.residues if r.name in ("CYS", "CYX")]
    if not cysteines:
        return result

    declared = _parse_ssbond_records(snapshot)
    pairs = sulfur_pairs(cysteines, cutoff=DISULFIDE_MAX)

    # A cysteine close to two partners cannot be resolved automatically.
    partner_count: dict[ResidueUID, int] = {}
    for residue_a, residue_b, _ in pairs:
        partner_count[residue_a.uid] = partner_count.get(residue_a.uid, 0) + 1
        partner_count[residue_b.uid] = partner_count.get(residue_b.uid, 0) + 1

    claimed: set[ResidueUID] = set()
    for residue_a, residue_b, distance in pairs:
        if distance < DISULFIDE_MIN:
            continue
        if residue_a.uid in claimed or residue_b.uid in claimed:
            continue

        ambiguous = (
            partner_count.get(residue_a.uid, 0) > 1
            or partner_count.get(residue_b.uid, 0) > 1
        )
        if ambiguous:
            result.diagnostics.append(
                Diagnostic(
                    code="INSPECT.DISULFIDE_AMBIGUOUS",
                    severity="error",
                    title=(
                        f"{residue_a.label} is within bonding distance of more than "
                        "one cysteine"
                    ),
                    detail=(
                        "A cysteine can form only one disulfide. Competing partners "
                        "usually mean alternate conformations or a modelling error."
                    ),
                    source="inspector.disulfide",
                    location=str(residue_a.uid),
                    hint="Resolve the alternate conformations, or pick the bridge by hand.",
                )
            )
            continue

        from_record = (
            frozenset((residue_a.uid.pdb_key, residue_b.uid.pdb_key)) in declared
        )
        result.operations.append(
            CreateDisulfideBond(
                residue_a=residue_a.uid,
                residue_b=residue_b.uid,
                distance_angstrom=round(distance, 3),
                detection="ssbond_record" if from_record else "distance",
                reason=(
                    f"SG-SG {distance:.2f} A"
                    + (" and an SSBOND record" if from_record else "")
                ),
                origin="suggested",
                confidence="high" if from_record or distance < 2.2 else "moderate",
                evidence={
                    "sg_sg_distance": f"{distance:.3f}",
                    "ssbond_record": str(from_record),
                },
            )
        )
        claimed.add(residue_a.uid)
        claimed.add(residue_b.uid)

    bridged = len(claimed) // 2
    if bridged:
        result.diagnostics.append(
            Diagnostic(
                code="INSPECT.DISULFIDES_FOUND",
                severity="info",
                title=f"{bridged} disulfide bridges proposed",
                detail=(
                    "Both partners are renamed to CYX and an explicit bond is emitted "
                    "in the tleap script; tleap does not infer disulfides on its own."
                ),
                source="inspector.disulfide",
            )
        )

    free = [r for r in cysteines if r.uid not in claimed]
    if free:
        result.diagnostics.append(
            Diagnostic(
                code="INSPECT.FREE_CYSTEINES",
                severity="info",
                title=f"{len(free)} cysteines remain reduced",
                detail=(
                    "No partner within "
                    f"{DISULFIDE_MAX} A. They stay as CYS with a free thiol."
                ),
                source="inspector.disulfide",
            )
        )

    return result


def _parse_ssbond_records(snapshot: StructureSnapshot) -> set[frozenset]:
    declared: set[frozenset] = set()
    for line in snapshot.ssbond_records:
        try:
            chain_a, seq_a = line[15], int(line[17:21])
            chain_b, seq_b = line[29], int(line[31:35])
        except (ValueError, IndexError):
            continue
        declared.add(
            frozenset(
                {
                    (1, chain_a.strip() or " ", seq_a, ""),
                    (1, chain_b.strip() or " ", seq_b, ""),
                }
            )
        )
    return declared


# -------------------------------------------------------------- histidines


class HistidineEvidence(BaseModel):
    """What is actually known about one histidine."""

    uid: ResidueUID
    current_name: str
    explicit_state: Literal["HID", "HIE", "HIP", None] = None
    nd1_partners: list[str] = Field(default_factory=list)
    ne2_partners: list[str] = Field(default_factory=list)
    metal_contacts: list[str] = Field(default_factory=list)
    predicted_pka: float | None = None
    buried_contacts: int = 0
    network_tautomer: Literal["HID", "HIE", "HIP", None] = Field(
        default=None,
        description="State from an optimised hydrogen-bond network, e.g. reduce",
    )

    @property
    def coordinates_metal(self) -> bool:
        return bool(self.metal_contacts)


def detect_histidines(
    snapshot: StructureSnapshot,
    *,
    index: SpatialIndex | None = None,
    pka_by_residue: dict[tuple[str, int], float] | None = None,
    tautomer_by_residue: dict[tuple[str, int], str] | None = None,
    ph: float = DEFAULT_PH,
) -> DetectionResult:
    """Read the current histidine state, then propose one where it is absent.

    Two separate things, kept separate:

    * **Detection** — if HD1/HE2 hydrogens are present, the state is a fact and
      is reported as such.
    * **Proposal** — otherwise a tautomer is inferred from the heavy-atom
      environment, and, when a pKa prediction is supplied, the charge state
      comes from that instead.

    The division of labour follows the established practice: pKa decides whether
    the residue is charged, geometry decides which nitrogen carries the proton.
    A histidine coordinating a metal is never assigned automatically — the
    coordinating nitrogen must be deprotonated, and which one that is depends on
    the geometry of the site rather than on a general rule.
    """
    result = DetectionResult()
    histidines = [
        r for r in snapshot.residues if r.name in ("HIS", "HID", "HIE", "HIP")
    ]
    if not histidines:
        return result

    index = index or SpatialIndex(snapshot)
    pka_by_residue = pka_by_residue or {}
    tautomer_by_residue = tautomer_by_residue or {}

    for residue in histidines:
        evidence = _histidine_evidence(residue, index, pka_by_residue)
        evidence.network_tautomer = tautomer_by_residue.get(  # type: ignore[assignment]
            (residue.uid.chain, residue.uid.resseq)
        )

        if evidence.explicit_state is not None:
            if residue.name != evidence.explicit_state:
                result.operations.append(
                    AssignHistidineState(
                        target=residue.uid,
                        from_name=residue.name,
                        to_name=evidence.explicit_state,
                        state=evidence.explicit_state,
                        reason=(
                            f"{residue.label} already carries the hydrogens of "
                            f"{evidence.explicit_state}; the name is being made to match"
                        ),
                        origin="suggested",
                        confidence="high",
                        evidence={"source": "explicit hydrogens in the input"},
                    )
                )
            continue

        if evidence.coordinates_metal:
            result.diagnostics.append(
                Diagnostic(
                    code="INSPECT.HISTIDINE_COORDINATES_METAL",
                    severity="error",
                    title=f"{residue.label} coordinates a metal",
                    detail=(
                        "Contacts: "
                        + ", ".join(evidence.metal_contacts)
                        + ".\n\nThe coordinating nitrogen must be deprotonated, so the "
                        "tautomer follows from the geometry of the metal site. A general "
                        "rule would get this wrong as often as right."
                    ),
                    source="inspector.histidine",
                    location=str(residue.uid),
                    hint=(
                        "Assign this histidine explicitly, and consider whether the metal "
                        "site needs a bonded model rather than non-bonded parameters."
                    ),
                )
            )
            continue

        state, confidence, rationale = _propose_histidine_state(evidence, ph)
        result.operations.append(
            AssignHistidineState(
                target=residue.uid,
                from_name=residue.name,
                to_name=state,
                state=state,
                reason=f"{residue.label} -> {state}. {rationale}",
                origin="suggested",
                confidence=confidence,
                evidence={
                    "nd1_environment": ", ".join(evidence.nd1_partners) or "none",
                    "ne2_environment": ", ".join(evidence.ne2_partners) or "none",
                    "predicted_pka": (
                        f"{evidence.predicted_pka:.2f}"
                        if evidence.predicted_pka is not None
                        else "not computed"
                    ),
                    "method": _method_label(evidence),
                },
            )
        )

    low = [
        op
        for op in result.operations
        if isinstance(op, AssignHistidineState) and op.confidence == "low"
    ]
    if low:
        result.diagnostics.append(
            Diagnostic(
                code="INSPECT.HISTIDINE_LOW_CONFIDENCE",
                severity="warning",
                title=f"{len(low)} histidine assignments rest on weak evidence",
                detail=(
                    "Neither nitrogen has a clear hydrogen-bond partner, so the "
                    "conventional neutral tautomer was proposed as a default rather "
                    "than derived.\n\n"
                    + "\n".join(op.reason for op in low[:8])
                ),
                source="inspector.histidine",
                hint=(
                    "Supply a pKa prediction, or assign these explicitly if they are "
                    "near the site you are studying."
                ),
            )
        )

    return result


def _method_label(evidence: HistidineEvidence) -> str:
    """Name the evidence actually used, not the evidence that was available."""
    charge = "pKa prediction" if evidence.predicted_pka is not None else "no pKa"
    tautomer = (
        "optimised hydrogen-bond network"
        if evidence.network_tautomer is not None
        else "heavy-atom geometry"
    )
    return f"charge from {charge}, tautomer from {tautomer}"


def _histidine_evidence(
    residue: Residue,
    index: SpatialIndex,
    pka_by_residue: dict[tuple[str, int], float],
) -> HistidineEvidence:
    evidence = HistidineEvidence(
        uid=residue.uid,
        current_name=residue.name,
        predicted_pka=pka_by_residue.get((residue.uid.chain, residue.uid.resseq)),
    )

    has_hd1 = residue.atom("HD1") is not None
    has_he2 = residue.atom("HE2") is not None
    if has_hd1 and has_he2:
        evidence.explicit_state = "HIP"
    elif has_hd1:
        evidence.explicit_state = "HID"
    elif has_he2:
        evidence.explicit_state = "HIE"

    ring_atoms = {"CG", "ND1", "CD2", "CE1", "NE2"}
    for nitrogen_name, sink in (
        ("ND1", evidence.nd1_partners),
        ("NE2", evidence.ne2_partners),
    ):
        nitrogen = residue.atom(nitrogen_name)
        if nitrogen is None:
            continue
        for other_residue, atom, distance in index.near(nitrogen, HBOND_CUTOFF):
            if other_residue.uid == residue.uid and atom.name in ring_atoms:
                continue
            if atom.element.upper() in _METALS and distance <= METAL_COORDINATION_CUTOFF:
                evidence.metal_contacts.append(
                    f"{other_residue.name} {other_residue.uid} {atom.name} "
                    f"{distance:.2f} A via {nitrogen_name}"
                )
                continue
            if atom.element.upper() in ("N", "O", "S"):
                sink.append(
                    f"{other_residue.name} {other_residue.uid}.{atom.name} "
                    f"{distance:.2f} A"
                )
        evidence.buried_contacts += len(sink)

    return evidence


def _propose_histidine_state(
    evidence: HistidineEvidence, ph: float
) -> tuple[Literal["HID", "HIE", "HIP"], Literal["low", "moderate", "high"], str]:
    """Charge from pKa, tautomer from the hydrogen-bond network.

    The two questions are answered by different evidence, and conflating them is
    how histidines get assigned wrongly. A pKa prediction says whether the ring
    is charged at this pH. A network optimiser says which nitrogen carries the
    proton. Neither can answer the other's question.

    Where they disagree — the network prefers a doubly protonated ring but the
    pKa is far below the pH — the pKa decides, because it is the physically
    decisive quantity for charge. The network's HIP is usually an artefact of a
    crystal contact.
    """
    pka = evidence.predicted_pka
    network = evidence.network_tautomer

    if pka is not None and pka > ph:
        return (
            "HIP",
            "high",
            f"Predicted pKa {pka:.2f} is above pH {ph:g}, so the ring is protonated "
            "on both nitrogens.",
        )

    if network == "HIP" and pka is not None:
        return (
            "HIE",
            "moderate",
            f"The hydrogen-bond network favours a doubly protonated ring, but the "
            f"predicted pKa {pka:.2f} is well below pH {ph:g}, so the residue is "
            "neutral. HIE is taken as the neutral tautomer; the network's preference "
            "is most often a crystal-contact artefact.",
        )

    if network in ("HID", "HIE"):
        pka_note = (
            f" Predicted pKa {pka:.2f} confirms it is neutral at pH {ph:g}."
            if pka is not None
            else ""
        )
        return (
            network,  # type: ignore[return-value]
            "high",
            f"An optimised hydrogen-bond network places the proton on "
            f"{'ND1' if network == 'HID' else 'NE2'}." + pka_note,
        )

    if network == "HIP":
        return (
            "HIP",
            "moderate",
            "The hydrogen-bond network favours a doubly protonated ring and no pKa "
            "prediction is available to check the charge state.",
        )

    nd1 = len(evidence.nd1_partners)
    ne2 = len(evidence.ne2_partners)
    pka_note = (
        f" Predicted pKa {evidence.predicted_pka:.2f} is below pH {ph:g}, so the ring "
        "is neutral."
        if evidence.predicted_pka is not None
        else ""
    )

    if ne2 > nd1:
        return (
            "HIE",
            "moderate",
            f"NE2 has {ne2} potential hydrogen-bond partners against {nd1} at ND1, "
            "so the proton sits on NE2." + pka_note,
        )
    if nd1 > ne2:
        return (
            "HID",
            "moderate",
            f"ND1 has {nd1} potential hydrogen-bond partners against {ne2} at NE2, "
            "so the proton sits on ND1." + pka_note,
        )

    return (
        "HIE",
        "low",
        f"Both nitrogens have {nd1} potential partners, giving no basis to choose. "
        "HIE is the MD toolkit's conventional neutral default." + pka_note,
    )


# --------------------------------------------------- carboxylates and lysine


#: Residues whose protonation state MD toolkit expresses as a separate residue name.
_PKA_VARIANTS: dict[str, tuple[str, str]] = {
    # name: (protonated variant, deprotonated/neutral variant)
    "ASP": ("ASH", "ASP"),
    "GLU": ("GLH", "GLU"),
    "LYS": ("LYS", "LYN"),
    "TYR": ("TYR", "TYM"),
    "CYS": ("CYS", "CYM"),
}

#: Acidic groups are protonated when pKa > pH; basic ones when pKa > pH too,
#: but for a base that is the *default* state, so only the reverse is notable.
_ACIDIC = {"ASP", "GLU", "CYS", "TYR"}
_BASIC = {"LYS"}


def detect_ionisable_residues(
    snapshot: StructureSnapshot,
    *,
    pka_by_residue: dict[tuple[str, int], float] | None = None,
    ph: float = DEFAULT_PH,
) -> DetectionResult:
    """Propose non-default protonation states for ionisable side chains.

    Almost every aspartate is charged and every lysine is protonated; that is
    what the force field assumes and what the default residue names encode. The
    interesting cases are the exceptions — a buried aspartate with a predicted
    pKa of 9 is protonated at physiological pH, and building it charged puts a
    spurious negative charge in the core of the protein.

    Nothing is proposed without a pKa prediction. Geometry alone cannot answer
    this question, and guessing would be worse than leaving the defaults.
    """
    result = DetectionResult()
    if not pka_by_residue:
        return result

    for residue in snapshot.residues:
        variants = _PKA_VARIANTS.get(residue.name)
        if variants is None:
            continue
        pka = pka_by_residue.get((residue.uid.chain, residue.uid.resseq))
        if pka is None:
            continue

        protonated, neutral = variants
        if residue.name in _ACIDIC and pka > ph and residue.name != protonated:
            result.operations.append(
                RenameResidue(
                    target=residue.uid,
                    from_name=residue.name,
                    to_name=protonated,
                    reason=(
                        f"{residue.label}: predicted pKa {pka:.2f} is above pH {ph:g}, "
                        f"so this {residue.name} is protonated and neutral"
                    ),
                    origin="suggested",
                    confidence="high" if pka - ph > 1.0 else "moderate",
                    evidence={"predicted_pka": f"{pka:.2f}", "ph": f"{ph:g}"},
                )
            )
        elif residue.name in _BASIC and pka < ph and residue.name != neutral:
            result.operations.append(
                RenameResidue(
                    target=residue.uid,
                    from_name=residue.name,
                    to_name=neutral,
                    reason=(
                        f"{residue.label}: predicted pKa {pka:.2f} is below pH {ph:g}, "
                        f"so this {residue.name} is deprotonated and neutral"
                    ),
                    origin="suggested",
                    confidence="high" if ph - pka > 1.0 else "moderate",
                    evidence={"predicted_pka": f"{pka:.2f}", "ph": f"{ph:g}"},
                )
            )

    if result.operations:
        by_name: dict[str, int] = {}
        for op in result.operations:
            key = f"{op.from_name} -> {op.to_name}"  # type: ignore[attr-defined]
            by_name[key] = by_name.get(key, 0) + 1
        result.diagnostics.append(
            Diagnostic(
                code="INSPECT.UNUSUAL_PROTONATION",
                severity="warning",
                title=(
                    f"{len(result.operations)} side chains are not in their default "
                    "protonation state: "
                    + ", ".join(f"{k} x{n}" for k, n in sorted(by_name.items()))
                ),
                detail=(
                    "Predicted pKa places these on the other side of the target pH. "
                    "Buried carboxylates are the usual case and they matter: building "
                    "one charged puts an unbalanced charge inside the fold.\n\n"
                    + "\n".join(op.reason for op in result.operations[:10])
                ),
                source="inspector.protonation",
                hint=(
                    "Confirm these against the structural context before accepting; "
                    "pKa prediction is least reliable for buried and interfacial groups."
                ),
            )
        )

    return result


# ------------------------------------------------------- termini and breaks


def detect_termini(snapshot: StructureSnapshot) -> DetectionResult:
    """Distinguish real chain ends from breaks in the model.

    tleap caps whatever it finds at the start and end of a chain. Where a
    structure has an unmodelled loop, that produces charged termini in the
    middle of a folded protein — a defect that never announces itself, because
    the build succeeds.
    """
    result = DetectionResult()

    for chain in snapshot.chains():
        polymer = [r for r in chain.polymer_residues]
        if len(polymer) < 2:
            continue
        polymer.sort(key=lambda r: r.order)

        segments: list[list[Residue]] = [[polymer[0]]]
        for previous, current in zip(polymer, polymer[1:]):
            distance = peptide_bonded(previous, current)
            numbering_gap = current.uid.resseq - previous.uid.resseq
            if distance is None or numbering_gap > 1:
                result.diagnostics.append(
                    Diagnostic(
                        code="INSPECT.CHAIN_BREAK",
                        severity="warning",
                        title=(
                            f"Chain {chain.name} is broken between {previous.label} "
                            f"and {current.label}"
                        ),
                        detail=(
                            (
                                f"Residue numbering jumps by {numbering_gap}"
                                if numbering_gap > 1
                                else "No C-N bond within bonding distance"
                            )
                            + ".\n\ntleap will build charged termini on both sides of "
                            "this gap, in the middle of the fold. That is usually wrong "
                            "for an unmodelled loop and correct for a genuinely "
                            "discontinuous construct."
                        ),
                        source="inspector.termini",
                        location=str(current.uid),
                        hint=(
                            "Model the missing residues, cap the ends deliberately, or "
                            "confirm the break is real."
                        ),
                    )
                )
                segments.append([current])
            else:
                segments[-1].append(current)

        for segment in segments:
            first, last = segment[0], segment[-1]
            is_chain_start = first is polymer[0]
            is_chain_end = last is polymer[-1]

            result.operations.append(
                SetTerminus(
                    target=first.uid,
                    terminus="n_terminus",
                    justification="chain_end" if is_chain_start else "chain_break",
                    reason=(
                        f"{first.label} begins "
                        + ("chain " + chain.name if is_chain_start else "a segment after a break")
                    ),
                    origin="suggested",
                    confidence="high" if is_chain_start else "low",
                )
            )
            result.operations.append(
                SetTerminus(
                    target=last.uid,
                    terminus="c_terminus",
                    justification="chain_end" if is_chain_end else "chain_break",
                    reason=(
                        f"{last.label} ends "
                        + ("chain " + chain.name if is_chain_end else "a segment before a break")
                    ),
                    origin="suggested",
                    confidence="high" if is_chain_end else "low",
                )
            )

        caps = [r for r in chain.residues if r.name in ("ACE", "NME", "NHE", "NH2")]
        if caps:
            result.diagnostics.append(
                Diagnostic(
                    code="INSPECT.CAPS_PRESENT",
                    severity="info",
                    title=f"Chain {chain.name} already carries {len(caps)} capping groups",
                    detail=", ".join(r.label for r in caps),
                    source="inspector.termini",
                )
            )

    return result


# ------------------------------------------------------------ missing atoms


#: Heavy atoms every amino acid must have to be a complete residue.
_BACKBONE = {"N", "CA", "C", "O"}


def detect_incomplete_residues(snapshot: StructureSnapshot) -> DetectionResult:
    """Report residues missing backbone atoms.

    Side-chain completeness needs per-residue templates and is left to tleap,
    which builds what it can from its own library. A missing backbone atom is
    unambiguous and always a defect.
    """
    result = DetectionResult()
    incomplete: list[str] = []

    for residue in snapshot.residues:
        if residue.residue_class != "amino_acid" or residue.name in ("ACE", "NME", "NHE"):
            continue
        present = {a.name for a in residue.heavy_atoms}
        missing = sorted(_BACKBONE - present)
        if missing:
            incomplete.append(f"{residue.label}: missing {', '.join(missing)}")

    if incomplete:
        result.diagnostics.append(
            Diagnostic(
                code="INSPECT.INCOMPLETE_BACKBONE",
                severity="error",
                title=f"{len(incomplete)} residues are missing backbone atoms",
                detail=(
                    "tleap builds missing hydrogens from templates but places missing "
                    "heavy atoms at arbitrary internal coordinates.\n\n"
                    + "\n".join(incomplete[:12])
                ),
                source="inspector.completeness",
                hint="Model the missing atoms, or remove the incomplete residues.",
            )
        )

    return result


def all_detectors(
    snapshot: StructureSnapshot,
    *,
    pka_by_residue: dict[tuple[str, int], float] | None = None,
    tautomer_by_residue: dict[tuple[str, int], str] | None = None,
    ph: float = DEFAULT_PH,
    cancel=None,
) -> DetectionResult:
    """Run every detector over a snapshot.

    `cancel` is checked between detectors. That granularity is deliberate and
    it is the honest one: a detector is a single pass over the residues and on
    a 275k-atom system the slowest of them takes well under a second, so the
    worst-case latency of a Cancel landing here is one detector, not one run.
    Pushing the check inside every inner loop would cost more in the common
    case than it saves in the rare one.

    Typed loosely on purpose: `structure/` must not import from `adapters/`,
    and a `CancelToken` is a `domain/` object with only the two attributes used
    here. Anything with `raise_if_cancelled` works, including the tests' stubs.
    """
    def checkpoint() -> None:
        if cancel is not None:
            cancel.raise_if_cancelled()

    checkpoint()
    index = SpatialIndex(snapshot)
    result = DetectionResult()

    checkpoint()
    result.extend(detect_identity_hazards(snapshot))
    checkpoint()
    result.extend(detect_altlocs(snapshot))
    checkpoint()
    result.extend(detect_incomplete_residues(snapshot))
    checkpoint()
    result.extend(detect_disulfides(snapshot))
    checkpoint()
    result.extend(
        detect_ionisable_residues(snapshot, pka_by_residue=pka_by_residue, ph=ph)
    )
    checkpoint()
    result.extend(
        detect_histidines(
            snapshot,
            index=index,
            pka_by_residue=pka_by_residue,
            tautomer_by_residue=tautomer_by_residue,
            ph=ph,
        )
    )
    checkpoint()
    result.extend(detect_termini(snapshot))
    return result


def iter_operations(result: DetectionResult) -> Iterable[AnyOperation]:
    return iter(result.operations)
