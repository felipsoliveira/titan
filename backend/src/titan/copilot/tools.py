"""The copilot's tools: typed, declared, validated, and the only way it acts.

A tool is a name, a description, a JSON Schema for its arguments, and a handler.
The language model sees the first three. It never sees a function it can call
by any other route, there is no `eval`, no shell, no generic IPC, and a call
whose arguments do not satisfy the declared schema is refused before the handler
runs.

**A tool returns a status, and `success` has to be earned.** The set is
`success | partial | failed | unsupported | needs_disambiguation | dispatched`.
Selection tools read the selection back from the workspace after changing it
and compare it with what they meant to produce; a mismatch is `failed`, not a
confident message. `dispatched` is for things only the viewport can do —
colour, representation, camera. The backend sends them and cannot see the
pixels, so it says exactly that and the copilot is told not to say "done".

**Ambiguity is a result, not a guess.** "Residue 370" in a structure with four
chains is `needs_disambiguation` with the candidates listed; the same number
with and without an insertion code are two residues. Nothing is selected until
the reference is unique.

**Tools reach the workspace through the same entry points the interface uses**
(`WorkspaceService.select`, `.analyse`, `.set_selection`). A click and a
sentence go through the same code, and a result carries `ui` — the selection or
analysis the interface must show — so what the user sees is what the backend
holds.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from titan.copilot.memory import Memory, structure_key
from titan.copilot.schema import ArgumentError, validate
from titan.structure.snapshot import WATERS
from titan.workspace import selection as sel
from titan.workspace.atomspec import SpecError, resolve as resolve_spec
from titan.workspace.analysis import AnalysisResult, residues_within
from titan.workspace.measure import distance as _distance

HIT_LISTING = 25
MAX_RESIDUES_PER_CALL = 300

#: Renderer-only commands the copilot may dispatch. Not the whole catalogue —
#: nothing destructive, nothing interactive, nothing that opens a dialog — and
#: each is still checked against `availability` for the current selection.
VIEWER_COMMANDS = (
    "view.focus", "view.center", "view.zoom_to", "view.isolate", "view.hide",
    "view.show_only", "view.show_surroundings", "view.reset",
    "representation.lines", "representation.sticks", "representation.ball_and_stick",
    "representation.spheres", "representation.backbone", "representation.cartoon",
    "representation.show_sticks", "representation.hide_sticks", "representation.label",
    "representation.clear",
    "color.element", "color.chain", "color.residue", "color.role", "color.bfactor", "color.plddt",
    "color.occupancy", "color.charge", "color.custom", "color.reset",
    # the section plane (the wheel), depth fog, and taking back the last appearance change
    "view.slab", "view.fog", "view.undo",
)

#: What changes how the structure *looks* (visibility, representation, colour) and so can be taken back with `undo`.
#: The camera, the section plane and fog are views of the same picture, not edits of it, and are not in here.
APPEARANCE_COMMANDS = frozenset((
    "view.reset", "view.isolate", "view.hide", "view.show_only", "view.show_surroundings",
    "representation.lines", "representation.sticks", "representation.ball_and_stick",
    "representation.spheres", "representation.backbone", "representation.cartoon",
    "representation.show_sticks", "representation.hide_sticks", "representation.label", "representation.clear",
    "color.element", "color.chain", "color.residue", "color.role", "color.bfactor", "color.plddt",
    "color.occupancy", "color.charge", "color.custom", "color.reset",
))

#: A script is a handful of lines, not a program.
MAX_SCRIPT_LINES = 40
MAX_SCRIPT_LINE_LENGTH = 200

#: Analyses over the whole structure, optionally narrowed to the selection.
WHOLE_STRUCTURE = (
    "hydrogen_bonds", "contacts", "salt_bridges", "metal_coordination", "clashes",
    "disulfides", "bfactor_outliers", "occupancy_outliers", "chain_breaks",
    "alternate_locations", "covalent_links",
)
#: Analyses centred on the current selection.
AROUND_SELECTION = ("local_environment", "residues_within", "atoms_within")

ROLES = ("amino_acid", "nucleic_acid", "water", "ion", "ligand", "modified", "unknown")


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    #: True when the tool changes nothing — the scene, the selection, memory.
    read_only: bool = True
    side_effects: str = "none"
    #: Reads files or loops over many frames. It only reads the workspace, so it
    #: may run on a worker thread; everything else is run where the interface's
    #: own requests are handled, so a click and a tool never touch the scene at once.
    heavy: bool = False

    def declaration(self) -> dict[str, Any]:
        return {
            "name": self.name, "description": self.description,
            "input_schema": self.input_schema,
        }


#: Atom names of the backbone the fit uses and `atoms=backbone` measures: protein N CA C O, nucleic phosphate backbone.
BACKBONE_ATOM_NAMES = frozenset(("N", "CA", "C", "O", "P", "O5'", "C5'", "C4'", "C3'", "O3'"))
#: How many values of a series the model is shown. The interface always gets all of them.
MODEL_SERIES_HEAD = 200


@dataclass
class TrajectorySource:
    """A trajectory the copilot may analyse: where it is, and how it maps."""

    directory: Path
    manifest: dict[str, Any]


@dataclass
class Context:
    """What the tools share: the open structure, the memory, the history."""

    get_service: Callable[[], Any]
    memory: Memory
    get_trajectory: Callable[[], TrajectorySource | None] = lambda: None
    revision: int = 0
    _undo: list[Any] = field(default_factory=list)
    _index_for: int = 0
    _by_position: dict[tuple[str, int], list[Any]] = field(default_factory=dict)
    _profile_for: int = 0
    _profile: dict[str, Any] = field(default_factory=dict)
    #: Everything the interface must apply, in order, collected during one tool call.
    ui: dict[str, Any] = field(default_factory=dict)
    #: What kind of undoable change came when ("selection" | "appearance"), oldest first. The selection's own history
    #: is `_undo`; the appearance history lives in the viewport, which is the only place that can restore it. This
    #: only says which of the two a bare `undo` should take back.
    _timeline: list[str] = field(default_factory=list)

    def note_change(self, kind: str) -> None:
        self._timeline.append(kind)
        del self._timeline[:-60]

    def reset_history(self) -> None:
        """A different protein: nothing recorded for the old one can be taken back."""
        self._undo.clear()
        self._timeline.clear()

    def forget_last(self, kind: str) -> None:
        for position in range(len(self._timeline) - 1, -1, -1):
            if self._timeline[position] == kind:
                del self._timeline[position]
                return

    # ---------------------------------------------------------------- scene

    @property
    def service(self):
        return self.get_service()

    def residues_by_position(self) -> dict[tuple[str, int], list[Any]]:
        service = self.service
        if self._index_for != id(service.payload):
            table: dict[tuple[str, int], list[Any]] = {}
            for entry in service.payload.residues:
                table.setdefault((entry.chain, entry.resseq), []).append(entry)
            self._by_position = table
            self._index_for = id(service.payload)
        return self._by_position

    def profile(self) -> dict[str, Any]:
        """What this structure is — computed from the open workspace, never recalled."""
        service = self.service
        if self._profile_for == id(service.payload) and self._profile:
            return self._profile
        payload = service.payload
        chains: list[dict[str, Any]] = []
        sequences: list[str] = []
        seen: set[int] = set()
        for entry in payload.residues:
            if entry.chain_index in seen or not entry.is_polymer:
                continue
            seen.add(entry.chain_index)
            panel = service.chain(entry.chain_index)
            letters = panel.sequence_letters
            sequences.append(letters)
            chains.append({
                "chain": panel.id, "residues": panel.residue_count,
                "polymer_residues": panel.polymer_residue_count, "sequence": letters[:60]
                + ("…" if len(letters) > 60 else ""), "gaps": len(panel.gaps),
            })
        parts: Counter[tuple[str, str]] = Counter()
        for entry in payload.residues:
            if entry.role in ("ligand", "ion", "modified"):
                parts[(entry.name, entry.role)] += 1
        waters = sum(1 for e in payload.residues if e.role == "water")
        detail = payload.detail
        profile = {
            "structure": payload.label,
            "atoms": payload.atom_count,
            "residues": len(payload.residues),
            "chains": chains,
            "components": [
                {"name": name, "role": role, "occurrences": count}
                for (name, role), count in sorted(parts.items())
            ],
            "waters_in_scene": waters,
            "solvent_atoms_omitted_by_detail": detail.omitted_solvent_atoms,
            "detail_tier": detail.tier,
            "key": structure_key(payload.label, sequences),
        }
        self._profile, self._profile_for = profile, id(service.payload)
        return profile

    def protein_key(self) -> str:
        return self.profile()["key"]

    def register_protein(self) -> bool:
        """Note this structure in memory; True when it is new."""
        profile = self.profile()
        return self.memory.touch_protein(profile["key"], profile["structure"], {
            "chains": [c["chain"] for c in profile["chains"]],
            "components": profile["components"][:20],
            "atoms": profile["atoms"],
        })

    def bump(self) -> int:
        self.revision += 1
        return self.revision

    # ------------------------------------------------------------ identities

    def describe(self, entry) -> dict[str, Any]:
        return {
            "residue": entry.label or f"{entry.name} {entry.resseq}",
            "name": entry.name, "chain": entry.chain, "seq_id": entry.resseq,
            "insertion_code": entry.icode or None, "model": entry.model, "role": entry.role,
            "occurrence": entry.occurrence, "id": entry.id,
        }

    def selection_summary(self, limit: int = 40) -> dict[str, Any]:
        service = self.service
        current = service.selection
        by_id = {e.id: e for e in service.payload.residues}
        residues = [self.describe(by_id[r]) for r in current.residue_ids[:limit] if r in by_id]
        return {
            "level": current.level, "atoms": len(current.atom_indices),
            "residues": len(current.residue_ids),
            "residue_list": [r["residue"] + f" /{r['chain']}" for r in residues],
            "listing_truncated": len(current.residue_ids) > limit,
            "empty": not current.atom_indices,
        }


# ------------------------------------------------------------------ results


def ok(status: str = "success", **data: Any) -> dict[str, Any]:
    return {"status": status, **data}


def failed(code: str, message: str, status: str = "failed", **data: Any) -> dict[str, Any]:
    return {"status": status, "error": {"code": code, "message": message}, **data}


# --------------------------------------------------------------- resolution


def resolve_residue(ctx: Context, *, chain=None, seq_id, insertion_code=None, name=None,
                    model=None) -> tuple[str, list[Any]]:
    """Find the residue a reference means. Returns `(state, matches)`.

    `state` is `found` (exactly one), `none`, or `ambiguous`. Nothing is
    approximated: a missing insertion code does not match a residue that has
    one, and a missing chain matches every chain.
    """
    table = ctx.residues_by_position()
    if chain is not None:
        pool = list(table.get((chain, seq_id), []))
    else:
        pool = [e for (c, s), entries in table.items() if s == seq_id for e in entries]
    icode = insertion_code or ""
    pool = [e for e in pool if (e.icode or "") == icode]
    if name:
        pool = [e for e in pool if e.name.upper() == name.upper()]
    if model is not None:
        pool = [e for e in pool if e.model == model]
    if not pool:
        return "none", []
    return ("found" if len(pool) == 1 else "ambiguous"), pool


def _candidates(ctx: Context, entries: list[Any]) -> list[dict[str, Any]]:
    return [ctx.describe(e) for e in entries[:12]]


# ------------------------------------------------------------------- tools


def build_tools(ctx: Context) -> dict[str, Tool]:  # noqa: C901 - one flat registry is the point
    tools: dict[str, Tool] = {}

    def register(tool: Tool) -> None:
        tools[tool.name] = tool

    # --------------------------------------------------------------- scene

    def scene_get_state(_: dict) -> dict:
        profile = ctx.profile()
        service = ctx.service
        known = ctx.memory.protein(profile["key"])
        trajectory = ctx.get_trajectory()
        return ok(
            revision=ctx.revision,
            structure=profile["structure"], atoms=profile["atoms"], residues=profile["residues"],
            chains=profile["chains"], components=profile["components"],
            waters_in_scene=profile["waters_in_scene"],
            solvent_atoms_omitted_by_detail=profile["solvent_atoms_omitted_by_detail"],
            detail_tier=profile["detail_tier"],
            selection=ctx.selection_summary(),
            named_selections=service.named.names(),
            measurements=len(service.measurements),
            trajectory=(
                {"available": True, "frames": trajectory.manifest.get("frame_count"),
                 "total_time": trajectory.manifest.get("total_time"),
                 "periodic": trajectory.manifest.get("periodicity")}
                if trajectory else {"available": False}
            ),
            seen_before=bool(known and known["first_seen"] != known["last_seen"]),
        )

    register(Tool(
        "scene_get_state",
        "Read the live state of the open structure: chains, components (ligands, ions), what is "
        "currently selected, the level of detail, whether a trajectory is loaded. Call this "
        "before answering anything about 'what is selected' or 'what is in the structure'; the "
        "answer is read from the application, never from the chat.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        scene_get_state,
    ))

    # ----------------------------------------------------------- structure

    def structure_find_residues(args: dict) -> dict:
        service = ctx.service
        chain, name, role = args.get("chain"), args.get("name"), args.get("role")
        seq_id = args.get("seq_id")
        hits = []
        for entry in service.payload.residues:
            if chain is not None and entry.chain != chain:
                continue
            if seq_id is not None and entry.resseq != seq_id:
                continue
            if name and entry.name.upper() != name.upper():
                continue
            if role and entry.role != role:
                continue
            hits.append(entry)
        limit = args.get("limit", 30)
        return ok(count=len(hits), listing_truncated=len(hits) > limit,
                  residues=[ctx.describe(e) for e in hits[:limit]])

    register(Tool(
        "structure_find_residues",
        "List residues matching filters (chain, seq_id, three-letter name, role). Use it to "
        "resolve a name like 'the magnesium', 'the heme', or 'all HIS in chain B' into exact "
        "residues before selecting. Returns the count and up to `limit` entries.",
        {"type": "object", "additionalProperties": False, "properties": {
            "chain": {"type": "string"}, "seq_id": {"type": "integer"},
            "name": {"type": "string", "description": "Residue/component name, e.g. HIS, MG, HEM"},
            "role": {"type": "string", "enum": list(ROLES)},
            "limit": {"type": "integer", "minimum": 1, "maximum": 200},
        }},
        structure_find_residues,
    ))

    def structure_get_sequence(args: dict) -> dict:
        service = ctx.service
        wanted = args.get("chain")
        out = []
        seen = set()
        for entry in service.payload.residues:
            if not entry.is_polymer or entry.chain_index in seen:
                continue
            seen.add(entry.chain_index)
            panel = service.chain(entry.chain_index)
            if wanted is not None and panel.id != wanted:
                continue
            out.append({
                "chain": panel.id, "length": panel.residue_count,
                "sequence": panel.sequence_letters, "gaps": panel.gaps,
                "termini": panel.termini,
                "missing_residues": panel.missing_residues.value if panel.missing_residues else None,
            })
        if not out:
            return failed("CHAIN_NOT_FOUND", f"no polymer chain {wanted!r}")
        return ok(chains=out, numbering="author residue numbers as stored in the file")

    register(Tool(
        "structure_get_sequence",
        "Get the one-letter sequence of polymer chains from the file's coordinates, with gaps "
        "and termini. This is the sequence of what is modelled, which can differ from the full "
        "protein sequence when residues are unresolved.",
        {"type": "object", "additionalProperties": False,
         "properties": {"chain": {"type": "string"}}},
        structure_get_sequence,
    ))

    # ----------------------------------------------------------- selection

    def _remember_selection() -> None:
        ctx._undo.append(ctx.service.selection.model_copy(deep=True))
        del ctx._undo[:-30]
        ctx.note_change("selection")

    def _selection_ui() -> dict:
        ctx.ui["selection"] = ctx.service.selection.model_dump(mode="json")
        return ctx.ui

    def selection_select_residues(args: dict) -> dict:
        service = ctx.service
        chain, name, model = args.get("chain"), args.get("name"), args.get("model")
        mode = args.get("mode", "replace")

        wanted: list[tuple[int, str | None]] = []
        for item in args.get("residues", []):
            if isinstance(item, dict):
                wanted.append((item["seq_id"], item.get("insertion_code")))
            else:
                wanted.append((item, None))

        range_gaps: list[dict[str, Any]] = []
        for span in args.get("ranges", []):
            start, end = span["start"], span["end"]
            if end < start or end - start > MAX_RESIDUES_PER_CALL:
                return failed("BAD_RANGE", f"range {start}-{end} is empty or longer than "
                              f"{MAX_RESIDUES_PER_CALL} residues")
            table = ctx.residues_by_position()
            missing = []
            for number in range(start, end + 1):
                present = [
                    e for (c, s), entries in table.items() if s == number
                    and (chain is None or c == chain) for e in entries
                    if (not name or e.name.upper() == name.upper())
                    and (model is None or e.model == model)
                ]
                if not present:
                    missing.append(number)
                    continue
                for entry in present:
                    wanted.append((entry.resseq, entry.icode or None))
            if missing:
                range_gaps.append({"start": start, "end": end, "absent_numbers": missing[:50]})

        if not wanted:
            return failed("NOTHING_TO_SELECT", "give `residues` or `ranges`")
        if len(wanted) > MAX_RESIDUES_PER_CALL:
            return failed("TOO_MANY", f"at most {MAX_RESIDUES_PER_CALL} residues per call")

        resolved: list[Any] = []
        not_found: list[dict[str, Any]] = []
        for seq_id, icode in dict.fromkeys(wanted):
            state, matches = resolve_residue(
                ctx, chain=chain, seq_id=seq_id, insertion_code=icode, name=name, model=model,
            )
            if state == "ambiguous":
                return failed(
                    "AMBIGUOUS_RESIDUE",
                    f"residue {seq_id}{icode or ''} matches {len(matches)} residues; "
                    "ask the user which one, or add chain / name / model. Nothing was selected.",
                    status="needs_disambiguation", candidates=_candidates(ctx, matches),
                )
            if state == "none":
                not_found.append({"seq_id": seq_id, "insertion_code": icode, "chain": chain})
            else:
                resolved.append(matches[0])
        if not_found:
            known_chains = sorted({e.chain for e in service.payload.residues if e.is_polymer})
            return failed(
                "RESIDUE_NOT_FOUND",
                "these references do not exist in the open structure; nothing was selected",
                not_found=not_found[:20], chains_in_structure=known_chains,
            )

        _remember_selection()
        before = set(service.selection.residue_ids)
        for position, entry in enumerate(resolved):
            step = "add" if (mode == "replace" and position > 0) else mode
            service.select("residue", residue_id=entry.id, mode=step)
        after = set(service.selection.residue_ids)
        want = {e.id for e in resolved}
        expected = (
            want if mode == "replace" else before | want if mode == "add" else before - want
        )
        if after != expected:
            return failed(
                "SELECTION_MISMATCH",
                "the workspace did not end up with the selection that was requested "
                f"(expected {len(expected)} residues, holds {len(after)})",
                selection=ctx.selection_summary(),
            )
        revision = ctx.bump()
        _selection_ui()
        status = "partial" if range_gaps else "success"
        return ok(
            status, revision=revision, mode=mode, requested=len(want),
            selection=ctx.selection_summary(), range_gaps=range_gaps or None,
            note=("some numbers in the requested range do not exist in this structure"
                  if range_gaps else None),
        )

    register(Tool(
        "selection_select_residues",
        "Select residues by author numbering. `residues` is a list of numbers (or objects with "
        "seq_id and insertion_code); `ranges` selects every existing residue from start to end "
        "inclusive and reports numbers that do not exist. Give `chain` whenever the structure "
        "has more than one; `name` (e.g. ASP) narrows when a number is shared. `mode`: replace "
        "(default), add, remove. If the reference is ambiguous you get needs_disambiguation "
        "with candidates and NOTHING is selected — ask the user. Selection does not move the camera.",
        {"type": "object", "additionalProperties": False, "properties": {
            "chain": {"type": "string"}, "name": {"type": "string"},
            "model": {"type": "integer", "minimum": 1},
            "residues": {"type": "array", "maxItems": MAX_RESIDUES_PER_CALL, "items": {"oneOf": [
                {"type": "integer"},
                {"type": "object", "required": ["seq_id"], "additionalProperties": False,
                 "properties": {"seq_id": {"type": "integer"},
                                "insertion_code": {"type": ["string", "null"], "maxLength": 1}}},
            ]}},
            "ranges": {"type": "array", "maxItems": 20, "items": {
                "type": "object", "required": ["start", "end"], "additionalProperties": False,
                "properties": {"start": {"type": "integer"}, "end": {"type": "integer"}}}},
            "mode": {"type": "string", "enum": ["replace", "add", "remove"]},
        }},
        selection_select_residues, read_only=False,
        side_effects="changes the current selection (undoable with selection_undo)",
    ))

    def selection_select_component(args: dict) -> dict:
        service = ctx.service
        name = args["name"]
        matches = [e for e in service.payload.residues if e.name.upper() == name.upper()
                   and (args.get("chain") is None or e.chain == args["chain"])]
        if not matches:
            return failed("COMPONENT_NOT_FOUND", f"no component named {name!r}"
                          + (f" in chain {args['chain']}" if args.get("chain") else ""))
        if len(matches) > MAX_RESIDUES_PER_CALL:
            return failed("TOO_MANY", f"{len(matches)} occurrences; narrow with `chain` or use "
                          "selection_select_near", status="needs_disambiguation")
        occurrences = [ctx.describe(e) for e in matches[:12]]
        if len(matches) > 1 and not args.get("all_occurrences", False):
            return failed(
                "MULTIPLE_OCCURRENCES",
                f"{len(matches)} copies of {name} exist; say which one (chain / seq_id), or pass "
                "all_occurrences=true. Nothing was selected.",
                status="needs_disambiguation", candidates=occurrences,
            )
        _remember_selection()
        mode = args.get("mode", "replace")
        for position, entry in enumerate(matches):
            service.select("residue", residue_id=entry.id,
                           mode="add" if (mode == "replace" and position) else mode)
        after = set(service.selection.residue_ids)
        if not {e.id for e in matches} <= after and mode != "remove":
            return failed("SELECTION_MISMATCH", "the component was not fully selected")
        revision = ctx.bump()
        _selection_ui()
        return ok(revision=revision, selected=len(matches), selection=ctx.selection_summary())

    register(Tool(
        "selection_select_component",
        "Select a ligand, ion, cofactor or any residue type by name (e.g. MG, HEM, ATP). If the "
        "structure has several copies you get needs_disambiguation unless all_occurrences=true.",
        {"type": "object", "required": ["name"], "additionalProperties": False, "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 8},
            "chain": {"type": "string"}, "all_occurrences": {"type": "boolean"},
            "mode": {"type": "string", "enum": ["replace", "add", "remove"]},
        }},
        selection_select_component, read_only=False, side_effects="changes the current selection",
    ))

    def selection_select_near(args: dict) -> dict:
        service = ctx.service
        current = service.selection
        if not current.atom_indices:
            return failed("EMPTY_SELECTION", "there is no selection to be near; select something "
                          "first (selection_select_residues / selection_select_component)")
        radius = float(args["radius"])
        roles = args.get("roles")
        found = residues_within(service.workspace, current.atom_indices, radius)
        index_of = {e.id: i for i, e in enumerate(service.payload.residues)}
        atoms: list[int] = []
        kept: list[Any] = []
        for rid in found.residue_ids:
            entry = service.payload.residues[index_of[rid]]
            if roles and entry.role not in roles:
                continue
            kept.append(entry)
            atoms.extend(service.index.atoms_of_residue(index_of[rid]))
        if not kept:
            return ok("partial", revision=ctx.revision, found=0,
                      note=f"no residues of the requested kind within {radius:g} Å; "
                           "the selection was not changed")
        _remember_selection()
        base = list(current.atom_indices) if args.get("include_current", True) else []
        made = sel.from_atoms(service.index, base + atoms, level="set", space=service.payload.label)
        service.set_selection(made)
        omitted = service.payload.detail.omitted_solvent_atoms
        revision = ctx.bump()
        _selection_ui()
        return ok(
            revision=revision, radius_angstrom=radius, found=len(kept),
            method=found.method, selection=ctx.selection_summary(),
            warning=(f"{omitted:,} solvent atoms are not in this scene at the current level of "
                     "detail, so nearby waters may be missing" if omitted else None),
        )

    register(Tool(
        "selection_select_near",
        "Grow the selection to every residue with any atom within `radius` Å of the CURRENT "
        "selection (select the centre first). `roles` restricts which kinds of residue are added "
        "(e.g. ['amino_acid'] for protein only, ['water']). Distances are Euclidean on the open "
        "coordinates.",
        {"type": "object", "required": ["radius"], "additionalProperties": False, "properties": {
            "radius": {"type": "number", "minimum": 0.5, "maximum": 15},
            "roles": {"type": "array", "items": {"type": "string", "enum": list(ROLES)}, "maxItems": 7},
            "include_current": {"type": "boolean"},
        }},
        selection_select_near, read_only=False, side_effects="changes the current selection",
    ))

    def selection_clear(_: dict) -> dict:
        _remember_selection()
        ctx.service.clear_selection()
        revision = ctx.bump()
        _selection_ui()
        return ok(revision=revision, selection=ctx.selection_summary())

    register(Tool(
        "selection_clear", "Clear the current selection.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        selection_clear, read_only=False, side_effects="changes the current selection",
    ))

    def selection_select_spec(args: dict) -> dict:
        """Select by an atom spec (ChimeraX-style). Success is earned: the selection is read back."""
        service = ctx.service
        spec, mode = args["spec"], args.get("mode", "replace")
        try:
            resolved = resolve_spec(spec, service)
        except SpecError as exc:
            return failed("BAD_SPEC", str(exc))
        clearing = spec.strip().lower() == "none"
        if not resolved.atoms and not clearing:
            return failed("EMPTY_TARGET", f"{spec!r} matched nothing, so the selection was left as it was"
                          + (": " + "; ".join(resolved.warnings) if resolved.warnings else ""))
        _remember_selection()
        space = service.payload.label
        if clearing:
            made = sel.Selection(space=space)
        else:
            level = "residue" if len(resolved.residue_ids) == 1 else "set"
            made = sel.from_atoms(service.index, resolved.atoms, level=level, space=space)
        if mode == "add":
            made = sel.union(service.selection, made)
        elif mode == "remove":
            made = sel.difference(service.selection, made)
        service.set_selection(made)
        if set(service.selection.atom_indices) != set(made.atom_indices):
            return failed("SELECTION_MISMATCH", "the selection the workspace holds is not the one that was built")
        revision = ctx.bump()
        _selection_ui()
        return ok(revision=revision, residues=len(resolved.residue_ids), atoms=len(resolved.atoms),
                  selection=ctx.selection_summary(), warnings=resolved.warnings or None)

    register(Tool(
        "selection_select_spec",
        "Select by an atom spec, the notation ChimeraX users type: /A (chain), /A:10-15 (residues), :ASP (a "
        "residue name), protein | nucleic | ligand | water | ions | all | sel | none, combined with & | ~ and "
        "parentheses (e.g. '/A & ~water'). `mode`: replace (default), add, remove. A spec that matches nothing "
        "fails and leaves the selection alone. Residue-level: atom specs (@CA) are refused.",
        {"type": "object", "required": ["spec"], "additionalProperties": False, "properties": {
            "spec": {"type": "string", "minLength": 1, "maxLength": 200},
            "mode": {"type": "string", "enum": ["replace", "add", "remove"]},
        }},
        selection_select_spec, read_only=False,
        side_effects="changes the current selection (undoable with selection_undo)",
    ))

    def selection_undo(_: dict) -> dict:
        if not ctx._undo:
            return failed("NOTHING_TO_UNDO", "no earlier selection made through the copilot")
        previous = ctx._undo.pop()
        ctx.forget_last("selection")
        ctx.service.set_selection(previous)
        revision = ctx.bump()
        _selection_ui()
        return ok(revision=revision, selection=ctx.selection_summary())

    register(Tool(
        "selection_undo",
        "Restore the selection as it was before the copilot's last selection change.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        selection_undo, read_only=False, side_effects="changes the current selection",
    ))

    def selection_save_named(args: dict) -> dict:
        service = ctx.service
        if not service.selection.atom_indices:
            return failed("EMPTY_SELECTION", "there is nothing selected to save")
        name = args["name"].strip()
        if name in service.named.entries and not args.get("overwrite", False):
            return failed(
                "NAME_TAKEN", f"a selection named {name!r} already exists; choose another name "
                "or pass overwrite=true if the user asked to replace it",
                status="needs_disambiguation",
            )
        entry = service.name_selection(name, note=args.get("note", ""), origin="copilot")
        ctx.ui["named_changed"] = True
        return ok(name=entry.name, atoms=len(entry.selection.atom_indices),
                  residues=len(entry.selection.residue_ids), saved=service.named.names())

    register(Tool(
        "selection_save_named",
        "Save the CURRENT selection under a name (e.g. 'mg_site') so it can be recalled later and "
        "shows up in the Selections tab. Refuses to replace an existing name unless overwrite=true.",
        {"type": "object", "required": ["name"], "additionalProperties": False, "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 40},
            "note": {"type": "string", "maxLength": 300}, "overwrite": {"type": "boolean"},
        }},
        selection_save_named, read_only=False, side_effects="adds a named selection to the workspace",
    ))

    def selection_use_named(args: dict) -> dict:
        service = ctx.service
        if args["name"] not in service.named.entries:
            return failed("NAME_NOT_FOUND", f"no saved selection named {args['name']!r}",
                          saved=service.named.names())
        _remember_selection()
        service.use_named(args["name"])
        revision = ctx.bump()
        _selection_ui()
        return ok(revision=revision, selection=ctx.selection_summary())

    register(Tool(
        "selection_use_named",
        "Make a saved (named) selection the current selection. Names come from "
        "scene_get_state.named_selections.",
        {"type": "object", "required": ["name"], "additionalProperties": False,
         "properties": {"name": {"type": "string", "minLength": 1, "maxLength": 40}}},
        selection_use_named, read_only=False, side_effects="changes the current selection",
    ))

    def selection_get(_: dict) -> dict:
        return ok(revision=ctx.revision, selection=ctx.selection_summary(limit=100))

    register(Tool(
        "selection_get",
        "What is selected right now, read from the application (up to 100 residues listed).",
        {"type": "object", "properties": {}, "additionalProperties": False}, selection_get,
    ))

    # ------------------------------------------------------------ analysis

    def _hit(hit) -> dict[str, Any]:
        return {"label": hit.label, "value": hit.value, "unit": hit.unit or None,
                "residues": hit.residue_ids[:4], "detail": hit.detail or None,
                "severity": hit.severity}

    def analysis_run(args: dict) -> dict:
        service = ctx.service
        kind = args["kind"]
        options: dict[str, Any] = {}
        if "radius" in args:
            options["radius"] = args["radius"]
        try:
            result: AnalysisResult = service.analyse(kind, **options)
        except ValueError as exc:
            return failed("ANALYSIS_REFUSED", str(exc))
        hits = result.hits
        restricted = False
        if args.get("restrict_to_selection") and kind in WHOLE_STRUCTURE:
            chosen = set(service.selection.atom_indices)
            if not chosen:
                return failed("EMPTY_SELECTION", "restrict_to_selection needs a selection")
            hits = [h for h in hits if chosen & set(h.atom_indices)]
            restricted = True
        listing = hits[: HIT_LISTING]
        parameters = dict(result.parameters)
        summary = f"{len(hits)} {kind.replace('_', ' ')}" + (
            " involving the selection" if restricted else "") + (
            f" ({result.summary})" if result.summary and not restricted else "")
        try:
            ctx.register_protein()
            ctx.memory.add(
                ctx.protein_key(), "observation", f"{kind} {json.dumps(parameters)}: {summary}",
                tags=[kind], source="analysis_run",
                data={"count": len(hits), "parameters": parameters, "restricted": restricted},
            )
        except Exception:  # noqa: BLE001 - memory must never fail an analysis
            pass
        if args.get("show", True):
            ui = result.model_copy(update={"hits": hits}) if restricted else result
            ctx.ui["analysis"] = ui.model_dump(mode="json")
        return ok(
            kind=kind, count=len(hits), summary=summary, method=result.method,
            parameters=parameters, limitations=result.limitations,
            hits=[_hit(h) for h in listing], listing_truncated=len(hits) > len(listing),
            engine_truncated=result.truncated, restricted_to_selection=restricted,
            provenance="calculated by TITAN workspace analysis on the open coordinates",
        )

    register(Tool(
        "analysis_run",
        "Run a structural analysis on the open coordinates and return the count, the method, the "
        "exact thresholds used, the known limitations, and the first hits. Whole-structure kinds: "
        + ", ".join(WHOLE_STRUCTURE) + " (set restrict_to_selection=true to keep only hits that "
        "involve the current selection). Selection-centred kinds: " + ", ".join(AROUND_SELECTION)
        + " (need a selection; `radius` in Å). Always report the method and thresholds with the number.",
        {"type": "object", "required": ["kind"], "additionalProperties": False, "properties": {
            "kind": {"type": "string", "enum": list(WHOLE_STRUCTURE + AROUND_SELECTION)},
            "radius": {"type": "number", "minimum": 0.5, "maximum": 25},
            "restrict_to_selection": {"type": "boolean"},
            "show": {"type": "boolean", "description": "Draw the result in the viewer (default true)"},
        }},
        analysis_run, read_only=True, side_effects="records an observation in memory; draws the result",
    ))

    def _water_oxygens_in_scene() -> list[int]:
        service = ctx.service
        out = []
        for entry in service.payload.residues:
            if entry.role != "water":
                continue
            for atom in range(entry.atom_start, entry.atom_end):
                if service.workspace.elements[atom] == "O" and not service.workspace.is_hydrogen(atom):
                    out.append(atom)
        return out

    def _coordination_structure(args: dict) -> dict:
        service = ctx.service
        current = service.selection
        if not current.atom_indices:
            return failed("EMPTY_SELECTION", "select the site first (an ion, a residue, a ligand)")
        omitted = service.payload.detail.omitted_solvent_atoms
        if omitted:
            return failed(
                "SOLVENT_OMITTED_BY_DETAIL",
                f"this scene leaves out {omitted:,} solvent atoms at its current level of detail, "
                "so a water count from it would be an undercount. Use a trajectory analysis, or "
                "open the structure at full detail.", status="unsupported",
            )
        radius = float(args["radius"])
        workspace = service.workspace
        site = [a for a in current.atom_indices if not workspace.is_hydrogen(a)] or list(
            current.atom_indices)
        if len(site) > 64:
            return failed("SITE_TOO_LARGE", f"{len(site)} site atoms; select a residue, ion or "
                          "ligand rather than a large region")
        oxygens = _water_oxygens_in_scene()
        if not oxygens:
            return failed("NO_WATERS", "this structure has no water molecules", status="unsupported")
        inside: dict[int, tuple[float, int]] = {}
        for centre in site:
            x, y, z = workspace.point(centre)
            for atom in workspace.grid.within(x, y, z, radius):
                if atom in inside and inside[atom][0] <= workspace.separation(centre, atom):
                    continue
                if atom in oxygens_set:
                    inside[atom] = (workspace.separation(centre, atom), centre)
        waters = sorted(inside.items(), key=lambda kv: kv[1][0])
        listing = []
        for atom, (dist, centre) in waters[:HIT_LISTING]:
            entry = workspace.residue_entry(atom)
            listing.append({
                "water": entry.label or entry.name, "chain": entry.chain, "seq_id": entry.resseq,
                "distance_angstrom": round(dist, 2),
                "closest_site_atom": workspace.index.atom_name(centre),
                "bfactor": round(float(workspace.bfactor[atom]), 1),
            })
        return ok(
            source="structure", count=len(waters), radius_angstrom=radius, site_atoms=len(site),
            total_waters_in_structure=len(oxygens), waters=listing,
            listing_truncated=len(waters) > HIT_LISTING,
            method=f"water oxygens within {radius:g} Å of any heavy atom of the selection "
                   "(Euclidean, one set of coordinates)",
            limitations=[
                "a single static model: crystallographic waters are observed positions, "
                "not an equilibrium ensemble",
                "distance only; no hydrogen-bond geometry",
                "waters absent from the deposited model cannot be counted",
            ],
            provenance="calculated from the open coordinates",
        )

    oxygens_set: set[int] = set()

    def analysis_water_coordination(args: dict) -> dict:
        source = args.get("source", "structure")
        if source == "structure":
            oxygens_set.clear()
            oxygens_set.update(_water_oxygens_in_scene())
            return _record_coordination(args, _coordination_structure(args))
        return _record_coordination(args, _coordination_trajectory(args))

    def _record_coordination(args: dict, result: dict) -> dict:
        if result.get("status") in ("success", "partial"):
            try:
                ctx.register_protein()
                sel_text = ", ".join(ctx.selection_summary()["residue_list"][:4])
                if result.get("source") == "trajectory":
                    text = (f"water coordination of [{sel_text}] over {result['frames_sampled']} "
                            f"trajectory frames within {result['radius_angstrom']:g} Å: "
                            f"mean {result['mean']}, range {result['minimum']}–{result['maximum']}")
                else:
                    text = (f"water coordination of [{sel_text}] in the static structure within "
                            f"{result['radius_angstrom']:g} Å: {result['count']} waters")
                ctx.memory.add(ctx.protein_key(), "observation", text,
                               tags=["water", "coordination"], source="analysis_water_coordination",
                               data={"radius": result["radius_angstrom"]})
            except Exception:  # noqa: BLE001
                pass
        return result

    def _coordination_trajectory(args: dict) -> dict:
        from titan.trajectory.coordination import water_coordination
        from titan.trajectory.reader import TrajectoryReader

        service = ctx.service
        trajectory = ctx.get_trajectory()
        if trajectory is None:
            return failed("NO_TRAJECTORY", "no trajectory is loaded in the project",
                          status="unsupported")
        manifest = trajectory.manifest
        mapping = manifest.get("scene_to_topology") or []
        if len(mapping) != service.payload.atom_count:
            return failed(
                "SCENE_MISMATCH",
                "the open structure is not the scene this trajectory was exported from "
                f"({len(mapping)} vs {service.payload.atom_count} atoms), so a selection cannot "
                "be mapped onto its topology", status="unsupported",
            )
        source, topology = manifest.get("source"), manifest.get("topology")
        if not source or not topology:
            return failed("TRAJECTORY_INCOMPLETE", "the manifest does not name its source "
                          "trajectory and topology", status="unsupported")
        current = service.selection
        if not current.atom_indices:
            return failed("EMPTY_SELECTION", "select the site first (an ion, a residue, a ligand)")
        workspace = service.workspace
        site = [mapping[a] for a in current.atom_indices if not workspace.is_hydrogen(a)]
        site = [a for a in site if a >= 0] or [mapping[a] for a in current.atom_indices
                                                 if mapping[a] >= 0]
        import parmed

        try:
            structure = parmed.load_file(str(topology))
        except Exception as exc:  # noqa: BLE001
            return failed("TOPOLOGY_UNREADABLE", f"could not read {topology}: {exc}")
        oxygens = [
            atom.idx for atom in structure.atoms
            if atom.residue.name.strip().upper() in WATERS and atom.atomic_number == 8
        ]
        try:
            reader = TrajectoryReader(source)
        except Exception as exc:  # noqa: BLE001
            return failed("TRAJECTORY_UNREADABLE", f"could not open {source}: {exc}")
        try:
            total = reader.metadata.frame_count
            if reader.metadata.atom_count != len(structure.atoms):
                return failed(
                    "TOPOLOGY_MISMATCH",
                    f"trajectory has {reader.metadata.atom_count} atoms, topology "
                    f"{len(structure.atoms)}; counts would be attributed to the wrong atoms",
                    status="unsupported",
                )
            start = int(args.get("start_frame", 0))
            stop = int(args.get("end_frame", total - 1)) + 1
            stride = int(args.get("stride") or max(1, math.ceil((stop - start) / 500)))
            frames = ((f.index, f.coordinates, f.box) for f in reader.frames(
                start=start, stop=stop, stride=stride))
            series = water_coordination(
                frames, site_atoms=site, water_oxygens=oxygens, radius=float(args["radius"]),
            )
        except ValueError as exc:
            return failed("COORDINATION_REFUSED", str(exc))
        finally:
            reader.close()

        times = manifest.get("times") or []
        stamp = lambda i: times[i] if 0 <= i < len(times) else None  # noqa: E731
        return ok(
            source="trajectory", frames_sampled=series.sampled, stride=stride,
            frame_range=[series.frames[0], series.frames[-1]],
            time_range=[stamp(series.frames[0]), stamp(series.frames[-1])],
            radius_angstrom=series.radius_angstrom, site_atoms=series.site_atoms,
            water_oxygens_in_system=series.water_oxygens, periodic=series.periodic,
            mean=series.mean, std=series.std, minimum=series.minimum, maximum=series.maximum,
            histogram=series.histogram, distinct_waters=series.distinct_waters,
            most_persistent=[{"topology_atom_index": i, "fraction_of_frames": f}
                             for i, f in series.most_persistent],
            counts_by_frame=series.counts[:200], counts_truncated=series.sampled > 200,
            method=series.method, limitations=series.limitations,
            provenance="calculated from the trajectory frames by TITAN",
        )

    register(Tool(
        "analysis_water_coordination",
        "Count the water molecules coordinating the CURRENT SELECTION (an ion, residue or ligand). "
        "source='structure': waters within `radius` Å in the open (static) coordinates. "
        "source='trajectory': a per-frame series over the loaded MD trajectory with mean, spread, "
        "histogram and the most persistent waters (minimum-image applied when the box is periodic). "
        "`radius` is required and must be chosen deliberately: ~2.4–2.8 Å is a metal first shell, "
        "~3.2–3.5 Å is hydrogen-bond range. State it in the answer.",
        {"type": "object", "required": ["radius"], "additionalProperties": False, "properties": {
            "radius": {"type": "number", "minimum": 1.5, "maximum": 8},
            "source": {"type": "string", "enum": ["structure", "trajectory"]},
            "start_frame": {"type": "integer", "minimum": 0},
            "end_frame": {"type": "integer", "minimum": 0},
            "stride": {"type": "integer", "minimum": 1},
        }},
        analysis_water_coordination,
        side_effects="records an observation in memory", heavy=True,
    ))

    # ------------------------------------------------------ trajectory metrics

    def trajectory_metric(args: dict) -> dict:
        """RMSD, RMSF, radius of gyration or a group distance over the loaded trajectory, for an atom spec."""
        from titan.trajectory import analysis as traj
        from titan.trajectory.reader import TrajectoryReader

        metric = args["metric"]
        service = ctx.service
        trajectory = ctx.get_trajectory()
        if trajectory is None:
            return failed("NO_TRAJECTORY", "no trajectory is loaded in the project", status="unsupported")
        manifest = trajectory.manifest
        mapping = manifest.get("scene_to_topology") or []
        if len(mapping) != service.payload.atom_count:
            return failed(
                "SCENE_MISMATCH",
                "the open structure is not the scene this trajectory was exported from "
                f"({len(mapping)} vs {service.payload.atom_count} atoms), so a selection cannot be mapped onto its topology",
                status="unsupported",
            )
        source, topology = manifest.get("source"), manifest.get("topology")
        if not source or not topology:
            return failed("TRAJECTORY_INCOMPLETE", "the manifest does not name its source trajectory and topology",
                          status="unsupported")

        def scene_atoms(spec: str) -> tuple[list[int] | None, dict | None]:
            """A spec as topology atom indices (scene atoms that exist in the topology), or a failure."""
            try:
                resolved = resolve_spec(spec, service)
            except SpecError as exc:
                return None, failed("BAD_SPEC", str(exc))
            if not resolved.atoms:
                return None, failed("EMPTY_TARGET", f"{spec!r} matched no atoms")
            mapped = sorted({mapping[a] for a in resolved.atoms if 0 <= mapping[a]})
            if not mapped:
                return None, failed("NOT_IN_TOPOLOGY", f"{spec!r} matched atoms that the trajectory does not contain")
            return mapped, None

        # Which atoms: the spec says which residues; `atoms` says which of their atoms.
        default_spec = "sel" if service.selection.atom_indices else "protein"
        spec = args.get("spec") or default_spec
        between = metric in ("distance", "hbonds")
        if between and not (args.get("spec") and args.get("spec_b")):
            return failed("MISSING_GROUP", f"{'a distance' if metric == 'distance' else 'hydrogen bonds'} "
                                           "needs two groups: spec and spec_b")
        group, problem = scene_atoms(spec)
        if problem:
            return problem
        second = None
        if between:
            second, problem = scene_atoms(args["spec_b"])
            if problem:
                return problem

        import parmed

        try:
            structure = parmed.load_file(str(topology))
        except Exception as exc:  # noqa: BLE001
            return failed("TOPOLOGY_UNREADABLE", f"could not read {topology}: {exc}")
        n_top = len(structure.atoms)
        try:
            reader = TrajectoryReader(source)
        except Exception as exc:  # noqa: BLE001
            return failed("TRAJECTORY_UNREADABLE", f"could not open {source}: {exc}")
        try:
            if reader.metadata.atom_count != n_top:
                return failed(
                    "TOPOLOGY_MISMATCH",
                    f"trajectory has {reader.metadata.atom_count} atoms, topology {n_top}; values would be attributed "
                    "to the wrong atoms", status="unsupported")
            top_atoms = structure.atoms
            polymer = set()
            try:
                polymer = {mapping[a] for a in resolve_spec("protein | nucleic", service).atoms if 0 <= mapping[a]}
            except SpecError:
                pass

            def heavy(indices):
                return [i for i in indices if top_atoms[i].atomic_number != 1]

            def backbone(indices):
                return [i for i in indices if i in polymer and top_atoms[i].name.strip() in BACKBONE_ATOM_NAMES]

            def alpha(indices):
                return [i for i in indices if i in polymer and top_atoms[i].name.strip() in ("CA", "C4'")]

            pick = {"all": lambda ix: list(ix), "heavy": heavy, "backbone": backbone, "ca": alpha}
            default_atoms = "ca" if metric == "rmsf" else "heavy"
            kind = args.get("atoms", default_atoms)
            measured = pick[kind](group)
            if not measured:
                return failed("NO_ATOMS", f"{spec!r} has no {kind} atoms to measure")
            if second is not None:
                second = heavy(second) or second

            fit_atoms: list[int] = []
            fit_text = ""
            if metric in ("rmsd", "rmsf") and args.get("fit", True):
                fit_source = args.get("fit_spec") or spec
                fit_group, problem = scene_atoms(fit_source)
                if problem:
                    return problem
                fit_atoms = backbone(fit_group)
                if len(fit_atoms) < 3:
                    return failed(
                        "FIT_UNDEFINED",
                        f"{fit_source!r} has {len(fit_atoms)} protein or nucleic backbone atoms; a rigid fit needs at "
                        "least 3. Name a fit group that has them (fit_spec, for example the protein or a core domain) "
                        "or ask for no fit", )
                fit_text = f"fitted on the backbone (N, CA, C, O) of {fit_source}"

            total = reader.metadata.frame_count
            start = int(args.get("start_frame", 0))
            stop = min(int(args.get("end_frame", total - 1)) + 1, total)
            if start >= stop:
                return failed("NO_FRAMES", f"frames {start}-{stop - 1} are outside the {total} the trajectory holds")
            stride = int(args.get("stride") or max(1, math.ceil((stop - start) / 500)))
            frames = [(f.index, f.coordinates, f.box) for f in reader.frames(start=start, stop=stop, stride=stride)]
        finally:
            reader.close()

        try:
            if metric == "rmsd":
                series = traj.rmsd_series(frames, fit_atoms=fit_atoms, measure_atoms=measured, fit=bool(fit_atoms))
            elif metric == "rmsf":
                series = traj.rmsf(frames, atoms=measured, fit_atoms=fit_atoms or measured)
            elif metric == "rg":
                series = traj.radius_of_gyration(frames, atoms=measured,
                                                 masses=[top_atoms[i].mass for i in sorted(set(measured))])
            elif metric == "hbonds":
                polar = [i for i in range(n_top) if top_atoms[i].atomic_number in (7, 8, 16, 34)]
                donors = {i: [p.idx for p in top_atoms[i].bond_partners if p.atomic_number == 1] for i in polar}
                series = traj.hbond_series(
                    frames, group_a=measured, group_b=second, polar=polar,
                    hydrogens={k: v for k, v in donors.items() if v},
                    bonds=[(b.atom1.idx, b.atom2.idx) for b in structure.bonds])
            else:
                series = traj.distance_series(frames, group_a=measured, group_b=second)
        except ValueError as exc:
            return failed("METRIC_REFUSED", str(exc))

        times = manifest.get("times") or []
        stamp = lambda i: times[i] if 0 <= i < len(times) else None  # noqa: E731
        unit = series.unit
        per_atom = metric == "rmsf"
        sampled_frames = sorted({f[0] for f in frames})
        label = {"rmsd": "RMSD", "rmsf": "RMSF", "rg": "Radius of gyration", "distance": "Distance",
                 "hbonds": "Hydrogen bonds"}[metric]
        what = f"{spec} to {args['spec_b']}" if between else spec
        labels = []
        if per_atom:
            for i in series.atoms:
                a = top_atoms[i]
                labels.append(f"{a.residue.name} {a.residue.number}{a.residue.chain or ''}:{a.name}")
        ui_series = {
            "metric": metric, "title": f"{label} of {what}", "unit": unit, "method": series.method,
            "values": series.values, "mean": series.mean, "maximum": series.maximum,
            "x_axis": "atom" if per_atom else "frame",
            "frames": [] if per_atom else series.frames,
            "times": [] if per_atom else [stamp(i) or "" for i in series.frames],
            "labels": labels, "fit": fit_text,
        }
        ctx.ui["series"] = ui_series
        values = series.values
        head = values[:MODEL_SERIES_HEAD]
        frames_n = len(sampled_frames)
        extent = (f"over {frames_n} frames" if not per_atom else f"over {frames_n} frames, per atom")
        try:
            ctx.register_protein()
            ctx.memory.add(
                ctx.protein_key(), "observation",
                f"{label} of {what} {extent}: mean {series.mean:.2f} {unit}, max {series.maximum:.2f} {unit}"
                + (f"; {fit_text}" if fit_text else "; no fitting"),
                tags=["trajectory", metric], source="trajectory_metric", data={"metric": metric})
        except Exception:  # noqa: BLE001
            pass
        return ok(
            metric=metric, unit=unit, values=head, values_truncated=len(values) > len(head),
            frames_sampled=frames_n, stride=stride,
            frame_range=[sampled_frames[0], sampled_frames[-1]],
            time_range=[stamp(sampled_frames[0]), stamp(sampled_frames[-1])],
            mean=series.mean, std=getattr(series, "std", 0.0), maximum=series.maximum,
            minimum=getattr(series, "minimum", min(values)),
            measured_atoms=len(set(measured)), fit_atoms=len(set(fit_atoms)),
            x_axis="atom" if per_atom else "frame", labels=labels[:MODEL_SERIES_HEAD],
            fit=fit_text or "none", method=series.method, limitations=series.limitations,
            provenance="calculated from the trajectory frames by TITAN",
        )

    register(Tool(
        "trajectory_metric",
        "Measure the loaded MD trajectory: metric='rmsd' (per frame, against the first sampled frame), 'rmsf' (per atom), "
        "'rg' (radius of gyration, mass-weighted), 'distance' (between the geometric centres of spec and spec_b) or "
        "'hbonds' (how many hydrogen bonds join spec and spec_b, per frame; geometric criterion, with the D-H...A angle "
        "when the topology has hydrogens, and the answer says which was used). "
        "`spec` is an atom spec (/B, :ASP, ligand, sel...); with none, the current selection, else the protein. "
        "`atoms` narrows which atoms of the spec are measured: heavy (default; all but hydrogens), backbone (N CA C O), "
        "ca (alpha carbons; the default for rmsf), all. For rmsd/rmsf the frames are first superposed on `fit_spec` "
        "(default: the spec itself) using its backbone atoms; give `fit_spec` when the measured group is a ligand or a "
        "loop, and fit=false for no superposition. The answer carries the definition used and its limits: quote them. "
        "The full series is drawn in the interface; you receive the first values only.",
        {"type": "object", "required": ["metric"], "additionalProperties": False, "properties": {
            "metric": {"type": "string", "enum": ["rmsd", "rmsf", "rg", "distance", "hbonds"]},
            "spec": {"type": "string", "minLength": 1, "maxLength": 200},
            "spec_b": {"type": "string", "minLength": 1, "maxLength": 200,
                       "description": "distance and hbonds: the second group"},
            "fit_spec": {"type": "string", "minLength": 1, "maxLength": 200},
            "fit": {"type": "boolean"},
            "atoms": {"type": "string", "enum": ["heavy", "backbone", "ca", "all"]},
            "start_frame": {"type": "integer", "minimum": 0},
            "end_frame": {"type": "integer", "minimum": 0},
            "stride": {"type": "integer", "minimum": 1},
        }},
        trajectory_metric, side_effects="records an observation in memory", heavy=True,
    ))

    # --------------------------------------------------------- measurement

    def measurement_distance(args: dict) -> dict:
        service = ctx.service
        points = []
        described = []
        for key in ("a", "b"):
            spec = args[key]
            state, matches = resolve_residue(
                ctx, chain=spec.get("chain"), seq_id=spec["seq_id"],
                insertion_code=spec.get("insertion_code"), name=spec.get("name"),
                model=spec.get("model"),
            )
            if state == "none":
                return failed("RESIDUE_NOT_FOUND", f"atom {key}: no such residue", not_found=spec)
            if state == "ambiguous":
                return failed("AMBIGUOUS_RESIDUE", f"atom {key}: the residue reference is ambiguous",
                              status="needs_disambiguation", candidates=_candidates(ctx, matches))
            entry = matches[0]
            atoms = [a for a in range(entry.atom_start, entry.atom_end)
                     if service.index.atom_name(a).upper() == spec["atom_name"].upper()]
            if not atoms:
                return failed("ATOM_NOT_FOUND",
                              f"atom {key}: {entry.name} {entry.resseq} has no atom "
                              f"{spec['atom_name']!r}")
            if len(atoms) > 1:
                return failed(
                    "AMBIGUOUS_ATOM",
                    f"atom {key}: {len(atoms)} atoms named {spec['atom_name']} (alternate "
                    "locations); say which altloc", status="needs_disambiguation",
                    candidates=[{"atom_index": a, "altloc": service.index.altloc(a) or None}
                                for a in atoms],
                )
            atom = atoms[0]
            points.append(service.workspace.point(atom))
            described.append({"residue": ctx.describe(entry), "atom": spec["atom_name"],
                              "atom_index": atom})
        value = _distance(points[0], points[1])
        return ok(
            distance_angstrom=round(value, 3), atoms=described,
            space=service.payload.label,
            method="Euclidean distance between the two atoms in the open static structure; "
                   "no periodic imaging",
            provenance="calculated from the open coordinates",
        )

    atom_spec = {
        "type": "object", "required": ["seq_id", "atom_name"], "additionalProperties": False,
        "properties": {
            "chain": {"type": "string"}, "seq_id": {"type": "integer"},
            "insertion_code": {"type": ["string", "null"], "maxLength": 1},
            "name": {"type": "string", "description": "Residue name to disambiguate, e.g. ASP"},
            "model": {"type": "integer", "minimum": 1}, "atom_name": {"type": "string", "minLength": 1},
        },
    }
    register(Tool(
        "measurement_distance",
        "Distance in Å between two named atoms (residue reference + PDB atom name, e.g. MG of "
        "residue 801, OD1 of ASP 370 in chain A). Ambiguous residues or alternate locations return "
        "needs_disambiguation. Static structure only.",
        {"type": "object", "required": ["a", "b"], "additionalProperties": False,
         "properties": {"a": atom_spec, "b": atom_spec}},
        measurement_distance,
    ))

    # -------------------------------------------------------------- viewer

    def viewer_apply(args: dict) -> dict:
        service = ctx.service
        command_id = args["command_id"]
        spec = args.get("spec")
        warnings: list[str] = []
        if spec:
            # A target given as a spec: judged on those atoms, applied to those atoms, selection untouched.
            try:
                resolved = resolve_spec(spec, service)
            except SpecError as exc:
                return failed("BAD_SPEC", str(exc))
            warnings = resolved.warnings
            if not resolved.atoms and not service.command(command_id).scene:
                return failed("EMPTY_TARGET", f"{spec!r} matched nothing"
                              + (": " + "; ".join(warnings) if warnings else ""))
            command = service.command(command_id, atoms=resolved.atoms)
            # the whole structure travels as "no list" (the viewer's meaning of everything), not as every index
            whole = len(resolved.residue_ids) == len(service.payload.residues)
            atoms = [] if command.scene or whole else resolved.atoms
        else:
            command = service.command(command_id)
            atoms = [] if command.scene else list(service.selection.atom_indices)
        if not command.availability.available:
            return failed("COMMAND_UNAVAILABLE", command.availability.reason or "not available now",
                          status="unsupported")
        parameters = dict(args.get("parameters") or {})
        if command_id == "view.slab":
            if "amount" not in parameters and "back" not in parameters:
                return failed("MISSING_PARAMETER", "view.slab needs parameters.amount (the fraction of the depth to cut "
                              "away from the front) and/or parameters.back (from behind), each 0 to 0.96")
            if parameters.get("amount", 0) + parameters.get("back", 0) > 0.96 + 1e-9:
                return failed("SECTION_TOO_DEEP", "front and back planes together can cut at most 0.96 of the depth, so "
                              "some of the structure is always left")
        if command_id == "view.fog" and "enabled" not in parameters:
            return failed("MISSING_PARAMETER", "view.fog needs parameters.enabled (true or false)")
        ctx.ui.setdefault("viewer_actions", []).append(
            {"command_id": command_id, "parameters": parameters, "atoms": atoms})
        if command_id in APPEARANCE_COMMANDS:
            ctx.note_change("appearance")
        return ok(
            "dispatched", command=command_id, label=command.label, atoms=len(atoms),
            warnings=warnings or None,
            note="sent to the viewport, which does not report back; the backend cannot confirm "
                 "what is drawn. Say that it was applied/sent, not that it was verified on screen.",
        )

    register(Tool(
        "viewer_apply",
        "Change how the viewport shows the CURRENT SELECTION (or the whole scene for scene-level "
        "commands): focus/zoom, isolate, hide, representation (cartoon, sticks, spheres…), colour "
        "(chain, element, custom with parameters.color as '#rrggbb'). Select first. The result is "
        "'dispatched', not verified.",
        {"type": "object", "required": ["command_id"], "additionalProperties": False, "properties": {
            "command_id": {"type": "string", "enum": list(VIEWER_COMMANDS)},
            "spec": {"type": "string", "maxLength": 200, "description":
                     "Optional target instead of the current selection, in the atom-spec language "
                     "(/A:10-15, :ASP, protein, ligand, water, ions, sel; combine with & | ~)."},
            "parameters": {"type": "object", "additionalProperties": False, "properties": {
                "color": {"type": "string", "maxLength": 9},
                "radius": {"type": "number", "minimum": 1, "maximum": 20},
                "amount": {"type": "number", "minimum": 0, "maximum": 0.96, "description":
                           "view.slab only: the fraction of the structure's depth to cut away from the front."},
                "back": {"type": "number", "minimum": 0, "maximum": 0.96, "description":
                         "view.slab only: the fraction to cut away from behind. With amount, this leaves a slice; "
                         "amount + back is at most 0.96. A plane you leave out stays where it is; send both as 0 "
                         "to remove the section."},
                "enabled": {"type": "boolean", "description": "view.fog only."},
            }},
        }},
        viewer_apply, read_only=False, side_effects="changes how the scene is drawn",
    ))

    # ------------------------------------------------- undo, and scripts

    def appearance_undo(_: dict) -> dict:
        ctx.forget_last("appearance")
        ctx.ui.setdefault("viewer_actions", []).append({"command_id": "view.undo", "parameters": {}, "atoms": []})
        return ok(
            "dispatched", command="view.undo", label="Undo appearance",
            note="sent to the viewport, which restores what it kept; the backend cannot see whether anything was left "
                 "to undo. Say that it was sent, not that it was verified.",
        )

    register(Tool(
        "appearance_undo",
        "Take back the last change of colour, representation or visibility (not the selection, not the camera).",
        {"type": "object", "properties": {}, "additionalProperties": False},
        appearance_undo, read_only=False, side_effects="changes how the scene is drawn",
    ))

    def undo_last(_: dict) -> dict:
        """Whichever kind of change came last. With nothing recorded, the viewport may still remember a menu change."""
        last = ctx._timeline[-1] if ctx._timeline else ("selection" if ctx._undo else "appearance")
        result = (selection_undo if last == "selection" else appearance_undo)({})
        result["undid"] = last
        return result

    register(Tool(
        "undo_last",
        "Take back the most recent change, whether it was the selection or how the scene is drawn.",
        {"type": "object", "properties": {}, "additionalProperties": False},
        undo_last, read_only=False, side_effects="changes the selection or how the scene is drawn",
    ))

    def command_script(args: dict) -> dict:
        """Several command-line statements as ONE tool call: parsed first, run in order, stopped at the first failure."""
        from titan.workspace.textcommands import CommandError, parse_command, run_text

        lines = [line.strip() for line in args["lines"]]
        for position, line in enumerate(lines, start=1):
            if not line:
                return failed("EMPTY_LINE", f"line {position} is empty")
            if line.split()[0].lower() in ("command_script", "script"):
                return failed("NESTED_SCRIPT", f"line {position}: a script cannot run another script")
            try:
                parse_command(line)
            except CommandError as exc:
                return failed("BAD_COMMAND", f"line {position} ({line!r}): {exc} — nothing was run")

        steps: list[dict] = []
        merged: dict[str, Any] = {}
        status = "success"
        for line in lines:
            result = run_text(ctx, tools, line)
            steps.append({"line": line, "ok": result["ok"], "lines": result["lines"]})
            for entry in result["ui"]:
                for key, value in entry.items():
                    if key == "tool":
                        continue
                    if key == "viewer_actions":
                        merged.setdefault("viewer_actions", []).extend(value)
                    else:
                        merged[key] = value
            if not result["ok"]:
                status = "partial"
                break
        ctx.ui = merged          # `execute` cleared it before this call; the nested runs each cleared it again
        ran = sum(1 for step in steps if step["ok"])
        if status == "partial":
            return ok("partial", ran=ran, steps=steps,
                      error={"code": "SCRIPT_STOPPED", "message": f"stopped at line {len(steps)} of {len(lines)}: "
                                                                 + (steps[-1]["lines"][0] if steps[-1]["lines"] else "failed")})
        return ok(ran=ran, steps=steps)

    register(Tool(
        "command_script",
        "Run several command-line statements in ONE step, in order, stopping at the first that fails. Use it instead of "
        "many separate tool calls for a sequence like: select /A:10-15, show sticks sel, color red sel, view sel. "
        "Statements are those of the command line (select, show, hide, isolate, color, view, label, clip, fog, "
        "contacts, hbonds, undo). Every statement is checked before any runs.",
        {"type": "object", "required": ["lines"], "additionalProperties": False, "properties": {
            "lines": {"type": "array", "minItems": 1, "maxItems": MAX_SCRIPT_LINES,
                      "items": {"type": "string", "minLength": 1, "maxLength": MAX_SCRIPT_LINE_LENGTH}}}},
        command_script, read_only=False, side_effects="runs the commands: selection and how the scene is drawn",
    ))

    # -------------------------------------------------------------- memory

    def memory_remember(args: dict) -> dict:
        ctx.register_protein()
        entry_id = ctx.memory.add(
            ctx.protein_key(), args.get("kind", "note"), args["text"],
            tags=args.get("tags") or [], source="model",
        )
        return ok(id=entry_id, stored_for=ctx.profile()["structure"],
                  note="stored as a note: a claim, not a measurement")

    register(Tool(
        "memory_remember",
        "Store a note about this protein or a case worth remembering (a finding the user "
        "confirmed, a decision, a preference like 'use 3.5 Å for water shells'). Do NOT store "
        "numbers you did not get from a tool. Analyses are recorded automatically; do not repeat them.",
        {"type": "object", "required": ["text"], "additionalProperties": False, "properties": {
            "text": {"type": "string", "minLength": 3, "maxLength": 1500},
            "kind": {"type": "string", "enum": ["note", "case", "preference"]},
            "tags": {"type": "array", "maxItems": 8, "items": {"type": "string", "maxLength": 32}},
        }},
        memory_remember, read_only=False, side_effects="writes to the local copilot memory",
    ))

    def memory_recall(args: dict) -> dict:
        key = ctx.protein_key()
        scope = args.get("scope", "all")
        rows = ctx.memory.search(
            args["query"],
            protein_key=key if scope == "this_protein" else None,
            exclude_protein=key if scope == "other_proteins" else None,
            limit=args.get("limit", 8),
        )
        return ok(count=len(rows), memories=[
            {"id": r["id"], "kind": r["kind"], "protein": r["protein"],
             "same_protein": r["protein_key"] == key, "text": r["text"], "tags": r["tags"]}
            for r in rows],
            note="observation = produced by a tool in an earlier session; note/case = written by "
                 "the user or the copilot and not verified")

    register(Tool(
        "memory_recall",
        "Search what was recorded about this protein and about other proteins/cases seen before "
        "(full-text). Use it for 'what did we find last time', 'have we seen something like this'. "
        "Recalled items are context, not evidence about the open structure; say where each came from.",
        {"type": "object", "required": ["query"], "additionalProperties": False, "properties": {
            "query": {"type": "string", "minLength": 2, "maxLength": 200},
            "scope": {"type": "string", "enum": ["this_protein", "other_proteins", "all"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 20},
        }},
        memory_recall,
    ))

    return tools


def execute(ctx: Context, tools: dict[str, Tool], name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Validate and run one tool call. Never raises: failures are results."""
    tool = tools.get(name)
    if tool is None:
        return failed("UNKNOWN_TOOL", f"there is no tool named {name!r}; available: "
                      f"{sorted(tools)}", status="unsupported")
    try:
        validate(arguments, tool.input_schema)
    except ArgumentError as exc:
        return failed("INVALID_ARGUMENTS", str(exc))
    ctx.ui = {}
    try:
        return tool.handler(arguments)
    except Exception as exc:  # noqa: BLE001 - reported to the model as data
        return failed("TOOL_ERROR", f"{type(exc).__name__}: {exc}")
