"""The serialisable contract between the backend and the interface.

One rule governs this module: **the canonical identifier is `ResidueUID`, in
full, including `occurrence`.**

The interface must never key a residue on `chain + resseq + resName`. That is
precisely the identity tleap uses, and it is why four distinct K⁺ ions became
one and three were discarded. A viewer that collapses them the same way would
reproduce a chemistry bug as a rendering bug, and the user would click on a
potassium and be shown the wrong one — or shown three where there are four.

So every residue in a scene carries `uid` as structured data *and* `id` as its
canonical string form, and everything else — atoms, diagnostics, proposals,
the original-to-prepared mapping — refers to residues by that string.

Level of detail is applied to the polymer only. Heteroatoms are never decimated:
ligands, ions and structural waters are the content the Inspector is reporting
on, and a viewer that drops them cannot show what the diagnostics mean.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from titan.diagnostics import Diagnostic
from titan.structure.identity import ResidueUID
from titan.structure.snapshot import WATERS
from titan.structure.operations import AnyOperation
from titan.structure.plan import PreparationPlan, PreparedStructure
from titan.structure.snapshot import (
    Residue,
    ResidueClass,
    StructureSnapshot,
    peptide_bonded,
)

Detail = Literal["full", "backbone", "trace"]

#: Backbone atoms kept when the polymer is reduced.
_BACKBONE = ("N", "CA", "C", "O")
_TRACE = ("CA",)

#: Element colours, so the viewer and any report agree on what things look like.
ELEMENT_COLORS: dict[str, str] = {
    "C": "#7d8794", "N": "#4b7bd4", "O": "#c0504d", "S": "#d0a02a",
    "P": "#d98035", "H": "#d8dde5", "MG": "#37a37a", "ZN": "#8a7fc4",
    "K": "#b06fc4", "NA": "#5aa5d8", "CL": "#5cae72", "CA": "#3f9c8f",
    "FE": "#c46a3a", "MN": "#a05fa0",
}

ROLE_COLORS: dict[str, str] = {
    "amino_acid": "#7792b6",
    "nucleic_acid": "#6f8fa8",
    "ligand": "#b95263",
    "ion": "#d99a18",
    "water": "#8fb4c9",
    "modified": "#9a7bb0",
    "unknown": "#9aa3ae",
}


def uid_key(uid: ResidueUID) -> str:
    """Canonical string form of a residue identity.

    Deliberately lossless and parseable: `model/chain/resseq[icode]#occurrence`.
    The occurrence is always written, even when it is 1, so that nothing
    downstream is tempted to treat the short form as equivalent.
    """
    return f"{uid.model}/{uid.chain}/{uid.resseq}{uid.icode.strip()}#{uid.occurrence}"


def parse_uid_key(key: str) -> ResidueUID:
    """Inverse of `uid_key`, so a selection can round-trip from the interface."""
    body, _, occurrence = key.rpartition("#")
    model, _, rest = body.partition("/")
    chain, _, number = rest.partition("/")
    digits = "".join(c for c in number if c.isdigit() or c == "-")
    icode = number[len(digits):]
    return ResidueUID(
        model=int(model),
        chain=chain,
        resseq=int(digits),
        icode=icode,
        occurrence=int(occurrence or 1),
    )


class AtomView(BaseModel):
    """One atom, addressable and drawable."""

    id: str
    residue_id: str
    name: str
    element: str
    #: Where this atom sits in the *file's* own atom ordering.
    #:
    #: Not its position in `StructureView.atoms`, which is a position in the
    #: drawn set and therefore moves with the level of detail. The geometry
    #: payload has carried both since the two were found to disagree; this
    #: route drew the same molecule and carried only the drawn one, so an
    #: index that left the viewer from a scene named a different atom with no
    #: error anywhere. Required, not defaulted: an atom whose file index is
    #: unknown is a caller that must say so.
    topology_index: int
    x: float
    y: float
    z: float
    color: str = "#7d8794"
    radius: float = 1.6
    #: As written in the file. Carried because a colour scheme reads them, and
    #: the geometry route has always had both: without them "colour by
    #: B-factor" on a scene gave 193 distinct values one flat colour, and
    #: reported success. A default is the honest reading of a file that omits
    #: the column, which is what the PDB format's own defaults are.
    bfactor: float = 0.0
    occupancy: float = 1.0

    @property
    def position(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.z)


class ResidueView(BaseModel):
    """One residue, carrying its full identity."""

    id: str = Field(description="Canonical uid_key — the join key for everything")
    uid: ResidueUID
    name: str
    chain: str
    resseq: int
    icode: str = ""
    occurrence: int = 1
    kind: ResidueClass
    label: str
    atom_ids: list[str] = Field(default_factory=list)
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    color: str = "#7792b6"
    diagnostic_ids: list[str] = Field(default_factory=list)
    proposal_ids: list[str] = Field(default_factory=list)
    is_polymer: bool = False
    atom_count: int = 0
    truncated: bool = Field(
        default=False, description="Some atoms were omitted by the level of detail"
    )
    #: Model number, lifted out of `uid` so this view satisfies the same
    #: `CartoonResidue` shape the geometry route's entry does.
    model: int = 1
    #: Position along its chain's polymer sequence, or -1 for a non-polymer.
    #: What "colour the ribbon from N to C" counts along.
    sequence_index: int = -1
    #: Position in `StructureView.residues`. The stable ordinal the viewer keys
    #: a residue on; it was emitted by the renderer before it was ever sent.
    residue_index: int = -1

    # ------------------------------------------------ secondary structure
    #
    # Carried here for the same reason as on the geometry entry, and it was the
    # absence of exactly these five fields that turned the ribbon back into a
    # tube the moment a scene was opened: `cartoonSegments()` in the viewer
    # keeps only residues with `cartoon_fragment >= 0`, found none, and fell
    # back. Measured on the 25-residue inspector fixture: the geometry route
    # assigns 25 of 25 residues (13 helix, 12 loop) and the scene route
    # assigned none, so the app drew a featureless worm where nothing
    # distinguishes one residue from the next.
    #: One of the eight DSSP codes, or "" for a residue with no assignment.
    dssp: str = ""
    #: helix | sheet | loop. "" when the residue is not drawn as cartoon.
    cartoon: str = ""
    #: Which run of one class this residue belongs to, or -1.
    cartoon_segment: int = -1
    #: Which unbroken run of polymer. A ribbon is swept per *fragment* and
    #: changes cross-section where the class changes inside it.
    cartoon_fragment: int = -1
    #: start | middle | end | single, or "" when not drawn.
    cartoon_edge: str = ""

    @property
    def has_findings(self) -> bool:
        return bool(self.diagnostic_ids or self.proposal_ids)


class ChainView(BaseModel):
    id: str
    name: str
    residue_ids: list[str] = Field(default_factory=list)
    polymer_residue_count: int = 0
    hetero_residue_count: int = 0
    composition: dict[str, int] = Field(default_factory=dict)
    #: Solvent atoms this detail level did not draw. Stated rather than silent:
    #: a viewport that quietly drops 230,802 waters and one that never had them
    #: look identical, and only one of them is a solvated system.
    omitted_solvent_atoms: int = 0
    omitted_solvent_residues: int = 0


class TracePath(BaseModel):
    """An ordered run of alpha carbons, ready to draw as a polyline.

    Connectivity is computed here rather than in the viewer, for two reasons.
    A renderer that guesses which residues are bonded will draw a line across a
    chain break as though the chain were continuous — hiding exactly the defect
    the Inspector reports. And the break criterion is the same C-N distance the
    detectors use, so both agree by construction.
    """

    chain: str
    residue_ids: list[str] = Field(default_factory=list)
    points: list[tuple[float, float, float]] = Field(default_factory=list)
    broken_after: list[int] = Field(
        default_factory=list,
        description="Indices after which the chain is discontinuous",
    )


class StructureView(BaseModel):
    """A renderable structure: atoms, residues, chains and its extent."""

    label: Literal["original", "prepared"]
    atoms: list[AtomView] = Field(default_factory=list)
    residues: list[ResidueView] = Field(default_factory=list)
    chains: list[ChainView] = Field(default_factory=list)
    traces: list[TracePath] = Field(default_factory=list)
    center: tuple[float, float, float] = (0.0, 0.0, 0.0)
    radius: float = 1.0
    detail: Detail = "full"
    atom_count_total: int = Field(
        default=0, description="Atoms in the structure, before level of detail"
    )
    composition: dict[str, int] = Field(default_factory=dict)
    #: Solvent atoms this detail level did not draw. Stated rather than silent:
    #: a viewport that quietly drops 230,802 waters and one that never had them
    #: look identical, and only one of them is a solvated system.
    omitted_solvent_atoms: int = 0
    omitted_solvent_residues: int = 0

    def residue(self, residue_id: str) -> ResidueView | None:
        for candidate in self.residues:
            if candidate.id == residue_id:
                return candidate
        return None


class DiagnosticView(BaseModel):
    """A finding, bound to the residues it is about."""

    id: str
    code: str
    severity: str
    title: str
    detail: str = ""
    hint: str | None = None
    source: str = ""
    residue_ids: list[str] = Field(default_factory=list)
    blocking: bool = False


class ProposalView(BaseModel):
    """A proposed operation, bound to the residues it would change."""

    id: str
    op: str
    description: str
    reason: str = ""
    confidence: str = "moderate"
    origin: str = "suggested"
    accepted: bool = False
    residue_ids: list[str] = Field(default_factory=list)
    evidence: dict[str, str] = Field(default_factory=dict)


class MappingView(BaseModel):
    """How a residue's identity changed during preparation."""

    original_id: str
    prepared_id: str
    original_label: str
    prepared_label: str
    tleap_index: int
    operations: list[str] = Field(default_factory=list)


class Scene(BaseModel):
    """Everything the interface needs to render one inspection."""

    schema_version: int = 1
    source: Path
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    original: StructureView
    prepared: StructureView | None = None
    diagnostics: list[DiagnosticView] = Field(default_factory=list)
    proposals: list[ProposalView] = Field(default_factory=list)
    mapping: list[MappingView] = Field(default_factory=list)
    summary: dict[str, int] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    protocol: object | None = Field(
        default=None,
        description=(
            "A ProtocolView when a protocol was compiled against this system. "
            "Typed as object to keep the scene module free of a protocol import; "
            "`attach_protocol` sets it."
        ),
    )

    @property
    def blocking(self) -> list[DiagnosticView]:
        return [d for d in self.diagnostics if d.blocking]

    def write(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=None))
        return path


# ------------------------------------------------------------------ building


def build_structure_view(
    snapshot: StructureSnapshot,
    *,
    label: Literal["original", "prepared"] = "original",
    detail: Detail = "full",
) -> StructureView:
    """Turn a snapshot into a renderable view."""
    view = StructureView(label=label, detail=detail)
    chains: dict[str, ChainView] = {}
    sequence_counters: dict[str, int] = {}
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []

    # The file's own atom ordering, assigned before any detail level drops
    # anything, so that a dropped atom does not shift the index of the ones
    # after it. Identical rule and identical traversal to the geometry route's
    # `topology_of` — the two describe the same file and must agree atom for
    # atom, which `test_both_routes_agree_about_the_file_index` holds them to.
    topology_of: dict[int, int] = {}
    running = 0
    for residue in sorted(snapshot.residues, key=lambda r: r.order):
        for atom in residue.atoms:
            topology_of[id(atom)] = running
            running += 1

    for residue in sorted(snapshot.residues, key=lambda r: r.order):
        residue_id = uid_key(residue.uid)
        kept = _atoms_for_detail(residue, detail)
        view.atom_count_total += len(residue.atoms)
        if not kept and residue.name.strip() in WATERS:
            view.omitted_solvent_atoms += len(residue.atoms)
            view.omitted_solvent_residues += 1
            continue

        atom_ids: list[str] = []
        cx = cy = cz = 0.0
        for atom in kept:
            atom_id = f"{residue_id}:{atom.name}"
            if atom.altloc.strip():
                atom_id = f"{atom_id}:{atom.altloc.strip()}"
            element = atom.element.upper()
            view.atoms.append(
                AtomView(
                    id=atom_id,
                    residue_id=residue_id,
                    name=atom.name,
                    element=atom.element,
                    topology_index=topology_of[id(atom)],
                    x=atom.x,
                    y=atom.y,
                    z=atom.z,
                    color=ELEMENT_COLORS.get(element, "#7d8794"),
                    radius=_radius(element),
                    bfactor=atom.bfactor,
                    occupancy=atom.occupancy,
                )
            )
            atom_ids.append(atom_id)
            cx += atom.x
            cy += atom.y
            cz += atom.z
            xs.append(atom.x)
            ys.append(atom.y)
            zs.append(atom.z)

        count = max(len(kept), 1)
        sequence_index = -1
        if residue.is_polymer:
            sequence_index = sequence_counters.get(residue.uid.chain, 0)
            sequence_counters[residue.uid.chain] = sequence_index + 1
        view.residues.append(
            ResidueView(
                id=residue_id,
                uid=residue.uid,
                name=residue.name,
                chain=residue.uid.chain,
                resseq=residue.uid.resseq,
                icode=residue.uid.icode,
                occurrence=residue.uid.occurrence,
                model=residue.uid.model,
                kind=residue.residue_class,
                label=residue.label,
                atom_ids=atom_ids,
                center=(cx / count, cy / count, cz / count),
                color=ROLE_COLORS.get(residue.residue_class, "#9aa3ae"),
                is_polymer=residue.is_polymer,
                atom_count=len(residue.atoms),
                truncated=len(kept) < len(residue.atoms),
                sequence_index=sequence_index,
                residue_index=len(view.residues),
            )
        )

        chain = chains.setdefault(
            residue.uid.chain,
            ChainView(id=residue.uid.chain, name=residue.uid.chain),
        )
        chain.residue_ids.append(residue_id)
        if residue.is_polymer:
            chain.polymer_residue_count += 1
        else:
            chain.hetero_residue_count += 1
            chain.composition[residue.name] = chain.composition.get(residue.name, 0) + 1

    view.chains = [chains[name] for name in snapshot.chain_order if name in chains]
    view.composition = snapshot.composition()
    view.traces = build_traces(snapshot)
    _assign_secondary_structure(view, snapshot)

    if xs:
        center = (
            (min(xs) + max(xs)) / 2,
            (min(ys) + max(ys)) / 2,
            (min(zs) + max(zs)) / 2,
        )
        view.center = center
        view.radius = max(
            max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs), 1.0
        ) / 2
    return view


def _assign_secondary_structure(
    view: StructureView, snapshot: StructureSnapshot
) -> None:
    """Assign DSSP and cut the ribbon's runs, on the scene route too.

    **Computed from the snapshot, not from the drawn set.** The alpha carbons
    that decide where a ribbon may be swept are a fact about the molecule, and a
    level of detail that dropped a side chain has not moved them. Feeding the
    decimated view to the assignment would let the picture change the science.

    The same assignment and the same segmentation as the geometry route, by
    construction: both call `structure.cartoon.segment_cartoon`, and
    `test_both_routes_agree_about_the_ribbon` holds them to the same answer.
    """
    from titan.structure import secondary as ss
    from titan.structure.cartoon import segment_cartoon

    backbone = ss.backbone_from_snapshot(snapshot)
    if not backbone:
        return

    assignment = ss.assign_cached(backbone)
    by_id = {residue.id: residue for residue in view.residues}
    for residue_id, state, shape in zip(
        assignment.residue_ids, assignment.states, assignment.shapes
    ):
        entry = by_id.get(residue_id)
        if entry is None:
            continue
        entry.dssp = state
        entry.cartoon = shape

    segment_cartoon(
        view.residues,
        set(assignment.incomplete_backbone),
        {entry.residue_id: entry.ca for entry in backbone if entry.ca is not None},
    )


def build_traces(snapshot: StructureSnapshot) -> list[TracePath]:
    """One alpha-carbon polyline per chain, with the breaks marked."""
    traces: list[TracePath] = []
    for chain in snapshot.chains():
        polymer = sorted(chain.polymer_residues, key=lambda r: r.order)
        if len(polymer) < 2:
            continue

        trace = TracePath(chain=chain.name)
        previous: Residue | None = None
        for residue in polymer:
            alpha = residue.atom("CA") or residue.atom("C1'") or residue.atom("P")
            if alpha is None:
                continue
            if previous is not None:
                gap = peptide_bonded(previous, residue) is None
                if gap or residue.uid.resseq - previous.uid.resseq > 1:
                    trace.broken_after.append(len(trace.points) - 1)
            trace.residue_ids.append(uid_key(residue.uid))
            trace.points.append((alpha.x, alpha.y, alpha.z))
            previous = residue

        if len(trace.points) >= 2:
            traces.append(trace)
    return traces


def _atoms_for_detail(residue: Residue, detail: Detail):
    """Reduce the polymer; keep every heteroatom except bulk solvent.

    "Heteroatoms are never decimated" was the original rule and it is right for
    the things it was written about: a ligand, a cofactor, a catalytic metal is
    the content, and hiding one is how an interface lies about a system. Bulk
    solvent was swept along with them, and PfPK2 solvated is 76,934 waters —
    230,802 atoms drawn at every level of detail, which made the viewport
    unusable the moment a box was added.

    So solvent is its own case. It is omitted below `full`, counted, and the
    count is reported: `omitted_solvent_atoms` is on the view and the viewer
    says so. Omitted and stated is not the same as hidden.
    """
    if detail == "full":
        return list(residue.atoms)
    if residue.name.strip() in WATERS:
        return []
    if not residue.is_polymer:
        return list(residue.atoms)
    wanted = _BACKBONE if detail == "backbone" else _TRACE
    kept = [a for a in residue.atoms if a.name in wanted]
    return kept or list(residue.atoms[:1])


def _radius(element: str) -> float:
    return {
        "H": 1.1, "C": 1.7, "N": 1.55, "O": 1.52, "P": 1.8, "S": 1.8,
        "MG": 1.73, "K": 2.75, "NA": 2.27, "ZN": 1.39, "CL": 1.75, "CA": 2.31,
    }.get(element.upper(), 1.6)


def build_scene(
    snapshot: StructureSnapshot,
    diagnostics: list[Diagnostic],
    plan: PreparationPlan,
    *,
    prepared: PreparedStructure | None = None,
    detail: Detail = "full",
    source: Path | None = None,
) -> Scene:
    """Assemble the full contract, with every finding bound to its residues."""
    original = build_structure_view(snapshot, label="original", detail=detail)
    by_id = {residue.id: residue for residue in original.residues}

    diagnostic_views = _bind_diagnostics(diagnostics, snapshot, by_id)
    proposal_views = _bind_proposals(plan.operations, by_id)

    prepared_view: StructureView | None = None
    mapping: list[MappingView] = []
    if prepared is not None:
        prepared_view = build_structure_view(
            prepared.snapshot, label="prepared", detail=detail
        )
        mapping = _build_mapping(prepared)

    scene = Scene(
        source=source or snapshot.path,
        original=original,
        prepared=prepared_view,
        diagnostics=diagnostic_views,
        # Bounded on purpose. PfPK2 solvated proposes one renumbering per water:
        # 70,031 entries, 23.9 MB, none of which the viewport draws and all of
        # which the WebView parsed before the first frame. The full list stays in
        # `inspection.json`, which is written beside this and is what the plan is
        # read from; `summary["proposals"]` keeps the true count.
        proposals=proposal_views[:SCENE_PROPOSAL_LIMIT],
        mapping=mapping,
        summary={
            **snapshot.summary(),
            "diagnostics": len(diagnostic_views),
            "blocking": sum(1 for d in diagnostic_views if d.blocking),
            "proposals": len(proposal_views),
            "accepted": sum(1 for p in proposal_views if p.accepted),
        },
        notes=list(plan.notes),
    )
    return scene


def _bind_diagnostics(
    diagnostics: list[Diagnostic],
    snapshot: StructureSnapshot,
    by_id: dict[str, ResidueView],
) -> list[DiagnosticView]:
    """Attach findings to the residues they are about.

    A diagnostic's `location` is free text — sometimes a residue id, sometimes a
    residue *name* such as "K" when the finding is about all four of them. Both
    are resolved here so the viewer can highlight the geometry a message refers
    to without parsing prose.
    """
    views: list[DiagnosticView] = []
    label_index: dict[str, list[str]] = {}
    name_index: dict[str, list[str]] = {}
    for residue in by_id.values():
        label_index.setdefault(str(residue.uid), []).append(residue.id)
        name_index.setdefault(residue.name, []).append(residue.id)

    for index, diagnostic in enumerate(diagnostics):
        residue_ids: list[str] = []
        location = (diagnostic.location or "").strip()
        if location:
            residue_ids = list(label_index.get(location, []))
            if not residue_ids:
                residue_ids = list(name_index.get(location, []))

        # Findings name the residues they affect in the detail text; the ids in
        # `A/704` form are how the detectors write them.
        if not residue_ids and diagnostic.detail:
            for label, ids in label_index.items():
                if label in diagnostic.detail:
                    residue_ids.extend(ids)

        views.append(
            DiagnosticView(
                id=f"diag-{index:04d}",
                code=diagnostic.code,
                severity=diagnostic.severity,
                title=diagnostic.title,
                detail=diagnostic.detail,
                hint=diagnostic.hint,
                source=diagnostic.source,
                residue_ids=sorted(set(residue_ids)),
                blocking=diagnostic.blocking,
            )
        )

        for residue_id in set(residue_ids):
            if residue_id in by_id:
                by_id[residue_id].diagnostic_ids.append(views[-1].id)

    return views


#: How many proposals the scene carries. The rest are in the inspection report.
SCENE_PROPOSAL_LIMIT = 200


def _bind_proposals(
    operations: list[AnyOperation], by_id: dict[str, ResidueView]
) -> list[ProposalView]:
    """One operation, one name.

    These ids used to be `prop-0000` while the same operations were addressed as
    `op-0000` everywhere else — two names for one thing, in the two places that
    have to agree for a human decision to reach the right operation. The
    interface sends ids to Prepare and gets them from the scene, so a mismatch
    would mean either every decision silently naming nothing, or the wrong
    operation being applied if the two spaces happened to overlap.

    `operation_id` is the single definition, shared with the inspection report's
    loader and with `resolve_decisions`.
    """
    from titan.application.inspection_artifact import operation_id

    views: list[ProposalView] = []
    for index, operation in enumerate(operations):
        residue_ids = [uid_key(uid) for uid in operation.targets]
        view = ProposalView(
            id=operation_id(operation, index),
            op=operation.op,
            description=operation.describe(),
            reason=operation.reason,
            confidence=operation.confidence,
            origin=operation.origin,
            accepted=operation.accepted,
            residue_ids=residue_ids,
            evidence=dict(operation.evidence),
        )
        views.append(view)
        for residue_id in residue_ids:
            if residue_id in by_id:
                by_id[residue_id].proposal_ids.append(view.id)
    return views


def _build_mapping(prepared: PreparedStructure) -> list[MappingView]:
    views: list[MappingView] = []
    for entry in prepared.mapping.entries:
        original = ResidueUID(
            chain=entry.original_chain,
            resseq=entry.original_resseq,
            icode=entry.original_icode,
            occurrence=entry.original_occurrence,
        )
        prepared_uid = ResidueUID(
            chain=entry.prepared_chain,
            resseq=entry.prepared_resseq,
            icode=entry.prepared_icode,
        )
        views.append(
            MappingView(
                original_id=uid_key(original),
                prepared_id=uid_key(prepared_uid),
                original_label=f"{entry.original_resname} {original}",
                prepared_label=f"{entry.prepared_resname} {prepared_uid}",
                tleap_index=entry.tleap_index,
                operations=list(entry.operations),
            )
        )
    return views
