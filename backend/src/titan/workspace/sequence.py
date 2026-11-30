"""The hierarchy tree and the sequence track.

Two views of the same structure, both built from the payload and both carrying
canonical identity on every node, so clicking either selects in the viewport.

**The tree is what the structure declares, not what a convention assumes.**
Models contain chains, chains contain polymers and components, polymers contain
observed segments, segments contain residues. A structure with one model, one
chain and no gaps collapses to a shallow tree and that is correct; a structure
with four models, twelve chains and nine gaps produces all of it.

**The sequence track shows gaps as gaps.** A chain with residues 1–40 and 78–120
is not a 82-residue sequence and must not be drawn as one. Each observed segment
is its own run, the gap between them carries the number of residues unaccounted
for, and a renumbering that made the sequence contiguous would hide exactly the
defect the Inspector reports.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from titan.workspace.analysis import Workspace
from titan.workspace.panels import one_letter

NodeKind = Literal[
    "structure", "model", "chain", "polymer", "segment", "residue",
    "component_group", "component", "solvent_group",
]


class HierarchyNode(BaseModel):
    """One node of the structure tree.

    `selection_level` and `selection_key` are what the interface sends back to
    select this node — a canonical residue id, a chain id, or a component name.
    No node is addressed by its position in the tree.
    """

    kind: NodeKind
    label: str
    detail: str = ""
    selection_level: str = ""
    selection_key: str = ""
    residue_index: int = -1
    chain_index: int = -1
    atom_count: int = 0
    residue_count: int = 0
    role: str = ""
    has_findings: bool = False
    children: list["HierarchyNode"] = Field(default_factory=list)
    #: True when the children were not built because there are too many to be
    #: useful — 76,934 waters is a count, not a list.
    collapsed: bool = False


HierarchyNode.model_rebuild()


class SequenceResidue(BaseModel):
    """One position in a sequence track."""

    residue_index: int
    id: str
    letter: str
    name: str
    resseq: int
    icode: str = ""
    role: str = "amino_acid"
    has_findings: bool = False
    #: True when the residue's name is not one of the standard parents — a
    #: modified residue, a nonstandard base, or something unrecognised. Shown
    #: as a mark on the track rather than being silently rendered as X.
    modified: bool = False
    truncated: bool = False


class SequenceGap(BaseModel):
    """A discontinuity between two observed segments."""

    after_index: int = Field(description="Position in the track this gap follows")
    from_resseq: int
    to_resseq: int
    missing: int
    label: str = ""


class SequenceTrack(BaseModel):
    """One chain's observed sequence, with the gaps kept visible."""

    chain_index: int
    chain: str
    is_polymer: bool = False
    residues: list[SequenceResidue] = Field(default_factory=list)
    gaps: list[SequenceGap] = Field(default_factory=list)
    letters: str = ""
    #: Non-polymer residues of this chain, which have no sequence position but
    #: belong to it — ligands, ions, cofactors, waters.
    components: list[SequenceResidue] = Field(default_factory=list)


#: Above this many children, a tree node reports a count instead of a list.
#: Building 76,934 water nodes costs more to serialise than the whole geometry
#: payload and nobody scrolls through them.
CHILD_LIMIT = 500


def build_hierarchy(
    workspace: Workspace,
    *,
    findings_by_residue: dict[str, list[str]] | None = None,
) -> HierarchyNode:
    payload = workspace.payload
    findings = findings_by_residue or {}

    root = HierarchyNode(
        kind="structure",
        label=payload.source.split("/")[-1] or "structure",
        detail=(
            f"{payload.atom_count:,} atoms drawn of {payload.detail.atoms_total:,}"
            if not payload.detail.complete
            else f"{payload.atom_count:,} atoms"
        ),
        atom_count=payload.atom_count,
        residue_count=len(payload.residues),
    )

    models = sorted({entry.model for entry in payload.residues})
    for model in models:
        model_node = (
            root if len(models) == 1
            else HierarchyNode(
                kind="model", label=f"Model {model}",
                selection_level="model", selection_key=str(model),
            )
        )
        if model_node is not root:
            root.children.append(model_node)

        for chain_index, chain in enumerate(payload.chains):
            members = [
                (position, entry) for position, entry in enumerate(payload.residues)
                if entry.chain_index == chain_index and entry.model == model
            ]
            if not members:
                continue

            chain_node = HierarchyNode(
                kind="chain",
                label=f"Chain {chain.name}" if chain.name.strip() else "Chain (unnamed)",
                detail=(
                    f"{chain.polymer_residue_count:,} polymer, "
                    f"{chain.hetero_residue_count:,} other"
                ),
                selection_level="chain", selection_key=chain.id,
                chain_index=chain_index,
                residue_count=len(members),
                atom_count=sum(entry.atom_end - entry.atom_start for _, entry in members),
            )
            model_node.children.append(chain_node)

            polymer = [(p, e) for p, e in members if e.is_polymer]
            if polymer:
                polymer_node = HierarchyNode(
                    kind="polymer",
                    label="Polymer",
                    detail=f"{len(polymer):,} residues",
                    selection_level="polymer", selection_key=chain.id,
                    chain_index=chain_index, residue_count=len(polymer),
                )
                chain_node.children.append(polymer_node)

                by_segment: dict[int, list[tuple[int, object]]] = {}
                for position, entry in polymer:
                    segment = workspace.index.segment_of_residue.get(position, -1)
                    by_segment.setdefault(segment, []).append((position, entry))

                for segment, run in sorted(by_segment.items()):
                    first, last = run[0][1], run[-1][1]
                    segment_node = HierarchyNode(
                        kind="segment",
                        label=(
                            f"{first.resseq}–{last.resseq}"
                            if len(by_segment) > 1 or segment >= 0
                            else "Observed"
                        ),
                        detail=f"{len(run):,} residues",
                        selection_level="segment", selection_key=first.id,
                        chain_index=chain_index, residue_count=len(run),
                        has_findings=any(findings.get(e.id) for _, e in run),
                    )
                    _attach_residues(segment_node, run, findings)
                    polymer_node.children.append(segment_node)

            others = [(p, e) for p, e in members if not e.is_polymer]
            if others:
                grouped: dict[tuple[str, str], list[tuple[int, object]]] = {}
                for position, entry in others:
                    grouped.setdefault((entry.name, entry.role), []).append((position, entry))

                for (name, role), run in sorted(grouped.items()):
                    kind: NodeKind = "solvent_group" if role == "water" else "component_group"
                    group = HierarchyNode(
                        kind=kind,
                        label=name,
                        detail=(
                            f"{len(run):,} occurrences" if len(run) > 1 else "1 occurrence"
                        ),
                        selection_level="component", selection_key=name,
                        chain_index=chain_index, role=role,
                        residue_count=len(run),
                        atom_count=sum(e.atom_end - e.atom_start for _, e in run),
                        has_findings=any(findings.get(e.id) for _, e in run),
                    )
                    _attach_residues(group, run, findings, kind="component")
                    chain_node.children.append(group)

    return root


def _attach_residues(node: HierarchyNode, run, findings, *, kind: NodeKind = "residue") -> None:
    if len(run) > CHILD_LIMIT:
        node.collapsed = True
        node.detail += f" — too many to list individually"
        return
    for position, entry in run:
        node.children.append(
            HierarchyNode(
                kind=kind,
                label=entry.label,
                detail=f"{entry.atom_end - entry.atom_start} atoms",
                selection_level="residue", selection_key=entry.id,
                residue_index=position, chain_index=entry.chain_index,
                role=entry.role,
                atom_count=entry.atom_end - entry.atom_start,
                has_findings=bool(findings.get(entry.id)),
            )
        )


def build_sequence(
    workspace: Workspace,
    *,
    findings_by_residue: dict[str, list[str]] | None = None,
) -> list[SequenceTrack]:
    payload = workspace.payload
    findings = findings_by_residue or {}
    tracks: list[SequenceTrack] = []

    for chain_index, chain in enumerate(payload.chains):
        members = [
            (position, entry) for position, entry in enumerate(payload.residues)
            if entry.chain_index == chain_index
        ]
        polymer = [(p, e) for p, e in members if e.is_polymer]
        others = [(p, e) for p, e in members if not e.is_polymer]

        track = SequenceTrack(
            chain_index=chain_index, chain=chain.name, is_polymer=bool(polymer),
        )

        previous_segment = None
        previous_entry = None
        for position, entry in polymer:
            segment = workspace.index.segment_of_residue.get(position, -1)
            if previous_segment is not None and segment != previous_segment:
                # A gap. Recorded with the numbering on both sides and how many
                # residues are unaccounted for, never smoothed over.
                missing = entry.resseq - previous_entry.resseq - 1
                track.gaps.append(
                    SequenceGap(
                        after_index=len(track.residues) - 1,
                        from_resseq=previous_entry.resseq,
                        to_resseq=entry.resseq,
                        missing=max(missing, 0),
                        label=(
                            f"{missing} residues unaccounted for"
                            if missing > 0 else
                            "the chain is discontinuous here despite consecutive numbering"
                        ),
                    )
                )
            letter = one_letter(entry.name)
            track.residues.append(
                SequenceResidue(
                    residue_index=position, id=entry.id, letter=letter,
                    name=entry.name, resseq=entry.resseq, icode=entry.icode,
                    role=entry.role,
                    has_findings=bool(findings.get(entry.id)),
                    modified=letter == "X" or entry.role == "modified",
                    truncated=entry.truncated,
                )
            )
            previous_segment, previous_entry = segment, entry

        track.letters = "".join(residue.letter for residue in track.residues)

        for position, entry in others:
            track.components.append(
                SequenceResidue(
                    residue_index=position, id=entry.id, letter="",
                    name=entry.name, resseq=entry.resseq, icode=entry.icode,
                    role=entry.role,
                    has_findings=bool(findings.get(entry.id)),
                )
            )

        if track.residues or track.components:
            tracks.append(track)

    return tracks
