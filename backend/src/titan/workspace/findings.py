"""Findings as objects you can act on, not lines you can read.

A diagnostic in this project has always carried a `code`, a `severity` and prose
naming what it is about. That is enough to *print*. To click one and have the
viewport go there, the finding needs three more things, and this module supplies
them:

**Geometry.** Which atoms, in scene indices, so the renderer can light them up —
resolved from the diagnostic's canonical residue ids rather than parsed out of
its message text.

**An overlay.** A shape that says what the finding *is*: a line between the two
atoms of a clash, a dashed span across a chain break, a sphere at a radius, a
box around a region. A finding highlighted by colouring residues tells the user
where to look; an overlay tells them what they are looking at.

**Commands.** Which of the catalogue's actions make sense here, already scoped
to the finding's own selection. A missing-atom finding offers the 2D depiction
and a Prepare proposal; a clash offers the local environment and a measurement.
The list comes from the catalogue, so a finding cannot offer an action that does
not exist.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from titan.workspace.analysis import AnalysisResult, Workspace
from titan.workspace.commands import BY_ID

OverlayKind = Literal[
    "none", "line", "dashed", "sphere", "axis", "box", "surface_patch", "point"
]


class Overlay(BaseModel):
    """A shape drawn to explain a finding.

    Everything is in scene atom indices or world coordinates, so the renderer
    draws it without knowing what a diagnostic is.
    """

    kind: OverlayKind = "none"
    #: Pairs of scene atom indices, for `line` and `dashed`.
    segments: list[tuple[int, int]] = Field(default_factory=list)
    #: World-space points, for `sphere` centres, `axis` endpoints, `box` corners.
    points: list[tuple[float, float, float]] = Field(default_factory=list)
    radius: float = 0.0
    color: str = "#c94a54"
    label: str = ""


class FindingAction(BaseModel):
    """A command offered by a finding, already scoped to it."""

    command_id: str
    label: str
    mutability: str
    parameters: dict[str, object] = Field(default_factory=dict)
    reason: str = Field(default="", description="Why this action is offered here")


class InteractiveFinding(BaseModel):
    """One finding, bound to geometry and to the actions it admits."""

    id: str
    code: str
    severity: str
    title: str
    detail: str = ""
    hint: str | None = None
    source: str = ""
    blocking: bool = False

    atom_indices: list[int] = Field(default_factory=list)
    residue_ids: list[str] = Field(default_factory=list)
    chain_ids: list[str] = Field(default_factory=list)
    component_names: list[str] = Field(default_factory=list)

    overlay: Overlay = Field(default_factory=Overlay)
    actions: list[FindingAction] = Field(default_factory=list)
    #: Where the finding came from: which detector, which tool, which run.
    provenance: dict[str, str] = Field(default_factory=dict)
    #: The focus target — what the camera moves to when the finding is clicked.
    focus_atom_indices: list[int] = Field(default_factory=list)

    @property
    def locatable(self) -> bool:
        return bool(self.atom_indices)


#: Which actions each finding class admits, by the *prefix* of its code.
#:
#: Keyed on the diagnostic code's module prefix, which is a stable identifier
#: this project owns — not on the message text and not on any residue name. A
#: code with no entry gets the default set, which is always safe: focus,
#: environment, and a Prepare proposal.
ACTIONS_BY_PREFIX: dict[str, tuple[tuple[str, str], ...]] = {
    "ALTLOC": (
        ("analysis.local_environment", "the alternate conformations and what is around them"),
        ("workflow.propose", "choosing one location is a preparation decision"),
    ),
    "HISTIDINE": (
        ("analysis.hydrogen_bonds", "the network that determines the tautomer"),
        ("analysis.local_environment", "what the side chain is near"),
        ("workflow.protonation_review", "the tautomer is a protonation decision"),
    ),
    "IONISABLE": (
        ("analysis.local_environment", "the environment that shifts the pKa"),
        ("analysis.hydrogen_bonds", "what the group is hydrogen bonded to"),
        ("workflow.protonation_review", "the charge state is a protonation decision"),
    ),
    "DISULFIDE": (
        ("measure.distance", "the SG–SG separation this rests on"),
        ("workflow.propose", "forming the bond is a preparation decision"),
    ),
    "INCOMPLETE": (
        ("analysis.depiction", "which atoms the component should have"),
        ("workflow.propose", "rebuilding is a preparation decision"),
    ),
    "IDENTITY": (
        ("select.component", "every occurrence that shares this identity"),
        ("workflow.propose", "renumbering is a preparation decision"),
    ),
    "TERMINUS": (
        ("workflow.propose", "capping is a preparation decision"),
    ),
    "LIGAND": (
        ("analysis.depiction", "what the component actually is"),
        ("workflow.bond_order_review", "bond orders decide the parameterisation route"),
    ),
    "REDUCE": (
        ("analysis.hydrogen_bonds", "the network the tool optimised"),
    ),
    "PROPKA": (
        ("analysis.local_environment", "the environment behind the prediction"),
    ),
}

DEFAULT_ACTIONS: tuple[tuple[str, str], ...] = (
    ("view.focus", "go to the region this is about"),
    ("analysis.local_environment", "what is around it"),
    ("workflow.review", "keep it for review"),
)


def _actions_for(code: str) -> list[FindingAction]:
    prefix = code.split(".", 1)[0].upper()
    chosen = list(ACTIONS_BY_PREFIX.get(prefix, ()))
    # Focus is always offered and always first: a finding you cannot go to is
    # a finding you cannot check.
    ordered = [("view.focus", "go to the region this is about")] + [
        pair for pair in chosen if pair[0] != "view.focus"
    ]
    if not chosen:
        ordered = list(DEFAULT_ACTIONS)

    actions: list[FindingAction] = []
    for command_id, reason in ordered:
        command = BY_ID.get(command_id)
        if command is None:
            # A code referring to a command that does not exist would silently
            # offer nothing. Skipping is right; inventing one is not.
            continue
        actions.append(
            FindingAction(
                command_id=command.command_id, label=command.label,
                mutability=command.mutability,
                parameters=dict(command.parameters), reason=reason,
            )
        )
    return actions


def _overlay_for(
    workspace: Workspace, code: str, atoms: list[int], residues: list[str]
) -> Overlay:
    """The shape that explains this class of finding.

    Chosen by what the finding *is about* geometrically, not by its wording. A
    pairwise finding gets a line between the pair; a regional one gets a sphere
    around its centroid; a discontinuity gets a dashed span.
    """
    prefix = code.split(".", 1)[0].upper()

    if prefix in ("DISULFIDE", "CLASH", "CONTACT", "HBOND") and len(atoms) >= 2:
        return Overlay(
            kind="line", segments=[(atoms[0], atoms[-1])],
            color="#c94a54" if prefix == "CLASH" else "#2f6fed",
            label="the pair this finding is about",
        )

    if prefix in ("CHAIN", "GAP", "SEQUENCE") and len(atoms) >= 2:
        return Overlay(
            kind="dashed", segments=[(atoms[0], atoms[-1])],
            color="#d99a18",
            label="the chain is not continuous across this span",
        )

    if prefix in ("HISTIDINE", "IONISABLE", "PROPKA", "REDUCE") and atoms:
        centre = _centroid(workspace, atoms)
        return Overlay(
            kind="sphere", points=[centre], radius=5.0, color="#2f6fed",
            label="the 5 Å environment that determines this",
        )

    if prefix in ("ALTLOC",) and len(atoms) >= 2:
        return Overlay(
            kind="box", points=_bounds(workspace, atoms), color="#9a7bb0",
            label="the residue modelled in more than one location",
        )

    if atoms:
        centre = _centroid(workspace, atoms)
        return Overlay(
            kind="point", points=[centre], color="#d99a18",
            label="where this finding is",
        )
    return Overlay()


def _centroid(workspace: Workspace, atoms: list[int]) -> tuple[float, float, float]:
    count = max(len(atoms), 1)
    return (
        sum(workspace.xs[atom] for atom in atoms) / count,
        sum(workspace.ys[atom] for atom in atoms) / count,
        sum(workspace.zs[atom] for atom in atoms) / count,
    )


def _bounds(workspace: Workspace, atoms: list[int]) -> list[tuple[float, float, float]]:
    xs = [workspace.xs[atom] for atom in atoms]
    ys = [workspace.ys[atom] for atom in atoms]
    zs = [workspace.zs[atom] for atom in atoms]
    return [(min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))]


def bind_findings(
    workspace: Workspace,
    diagnostics,
    *,
    run_id: str = "",
) -> list[InteractiveFinding]:
    """Turn diagnostic views into interactive findings against this payload.

    `diagnostics` is a sequence of objects with `id`, `code`, `severity`,
    `title`, `detail`, `hint`, `source`, `residue_ids` and `blocking` — the
    scene contract's `DiagnosticView`, or anything shaped like it. Duck-typed
    on purpose: this module must not import the presentation layer, and the
    Inspect run's own diagnostics and an analysis's hits both fit.
    """
    payload = workspace.payload
    by_residue = {entry.id: position for position, entry in enumerate(payload.residues)}

    findings: list[InteractiveFinding] = []
    for diagnostic in diagnostics:
        residue_ids = list(getattr(diagnostic, "residue_ids", []) or [])
        atoms: list[int] = []
        chains: list[str] = []
        components: list[str] = []
        for residue_id in residue_ids:
            position = by_residue.get(residue_id)
            if position is None:
                continue
            entry = payload.residues[position]
            atoms.extend(range(entry.atom_start, entry.atom_end))
            if entry.chain not in chains:
                chains.append(entry.chain)
            if entry.name not in components:
                components.append(entry.name)

        code = getattr(diagnostic, "code", "")
        finding = InteractiveFinding(
            id=getattr(diagnostic, "id", "") or f"finding-{len(findings):04d}",
            code=code,
            severity=getattr(diagnostic, "severity", "info"),
            title=getattr(diagnostic, "title", ""),
            detail=getattr(diagnostic, "detail", "") or "",
            hint=getattr(diagnostic, "hint", None),
            source=getattr(diagnostic, "source", "") or "",
            blocking=bool(getattr(diagnostic, "blocking", False)),
            atom_indices=atoms,
            residue_ids=residue_ids,
            chain_ids=chains,
            component_names=components,
            overlay=_overlay_for(workspace, code, atoms, residue_ids),
            actions=_actions_for(code),
            provenance={
                "source": getattr(diagnostic, "source", "") or "",
                "run_id": run_id,
                "structure": payload.label,
            },
            # Focus on the whole affected set, or on nothing when the finding
            # is about the file rather than a place in it. A finding with no
            # geometry says so rather than moving the camera somewhere arbitrary.
            focus_atom_indices=atoms,
        )
        findings.append(finding)

    return findings


def finding_from_analysis(
    workspace: Workspace, result: AnalysisResult, hit_index: int
) -> InteractiveFinding:
    """One hit of an analysis, as an interactive finding.

    Lets an analysis result be navigated the same way an Inspect diagnostic is —
    click, focus, overlay, act — without a second implementation of any of it.
    """
    hit = result.hits[hit_index]
    return InteractiveFinding(
        id=f"{result.kind}-{hit_index:05d}",
        code=result.kind.upper(),
        severity=hit.severity,
        title=hit.label or result.kind.replace("_", " "),
        detail=hit.detail or result.method,
        source=f"workspace.analysis.{result.kind}",
        atom_indices=list(hit.atom_indices),
        residue_ids=list(hit.residue_ids),
        overlay=Overlay(
            kind="line" if len(hit.atom_indices) >= 2 else "point",
            segments=(
                [(hit.atom_indices[0], hit.atom_indices[1])]
                if len(hit.atom_indices) >= 2 else []
            ),
            points=(
                [] if len(hit.atom_indices) >= 2
                else [_centroid(workspace, hit.atom_indices)]
            ),
            color="#c94a54" if hit.severity == "error" else "#2f6fed",
            label=f"{hit.value} {hit.unit}".strip() if hit.value is not None else "",
        ),
        actions=_actions_for(result.kind.upper()),
        provenance={
            "source": f"workspace.analysis.{result.kind}",
            "method": result.method,
        },
        focus_atom_indices=list(hit.atom_indices),
    )
