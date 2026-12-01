"""The command line: ChimeraX-flavoured text in, the same tools the copilot uses out.

    select /A:10-15 · select add :ASP · select subtract water · select clear
    show sticks /A:10-15 · cartoon protein · hide water · isolate ligand
    color bfactor · color red :ASP · color #2f6fed /B · color plddt
    view · view /B · zoom ligand · label :ASP · contacts · hbonds /A · undo · help
    clip 40 · clip off · fog on · show sticks :ASP; color red :ASP; view :ASP   (several commands, one line)

Why it goes through the tools instead of calling the workspace directly: a tool validates its arguments,
reads the result back, keeps the selection undo stack, and reports what the interface must apply. The
command line therefore cannot do anything Knot cannot, and cannot skip a check Knot is held to.

`parse_command` is pure (no structure needed) so a typo is explained before anything is touched.
`run_text` runs the parsed calls in order and stops at the first one that does not succeed.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Any

from titan.copilot.tools import execute
from titan.workspace.atomspec import SpecError, parse as parse_spec


class CommandError(ValueError):
    """The text is not a command. The message says what to type instead."""


@dataclass
class Call:
    tool: str
    args: dict[str, Any] = field(default_factory=dict)


REPRESENTATIONS = {
    "cartoon": "representation.cartoon", "ribbon": "representation.cartoon",
    "stick": "representation.sticks", "sticks": "representation.sticks",
    "sphere": "representation.spheres", "spheres": "representation.spheres", "vdw": "representation.spheres",
    "line": "representation.lines", "lines": "representation.lines", "wire": "representation.lines",
    "ball": "representation.ball_and_stick", "balls": "representation.ball_and_stick",
    "ballstick": "representation.ball_and_stick", "ball_and_stick": "representation.ball_and_stick",
    "backbone": "representation.backbone", "tube": "representation.backbone",
}

SCHEMES = {
    "element": "color.element", "chain": "color.chain", "residue": "color.residue", "role": "color.role",
    "bfactor": "color.bfactor", "b-factor": "color.bfactor", "occupancy": "color.occupancy",
    "charge": "color.charge", "plddt": "color.plddt", "confidence": "color.plddt", "alphafold": "color.plddt",
    "reset": "color.reset",
}

COLOURS = {
    "red": "#e03131", "orange": "#f76707", "yellow": "#f59f00", "green": "#2f9e44", "teal": "#0ca678",
    "cyan": "#1098ad", "blue": "#2f6fed", "purple": "#7048e8", "magenta": "#d6336c", "pink": "#f783ac",
    "brown": "#8d5a2b", "white": "#ffffff", "gray": "#868e96", "grey": "#868e96", "black": "#212529",
}

VIEWS = {"focus": "view.focus", "zoom": "view.zoom_to", "center": "view.center", "centre": "view.center"}

#: Commands that act on the scene and take no target. They must not be given the default spec "all".
SCENE_COMMANDS = frozenset(("view.reset", "view.slab", "view.fog", "view.undo"))
MAX_CLIP_PERCENT = 96          # the viewer never lets the plane reach the far side, so there is always something to bring back
METRICS = {"rmsd": "RMSD", "rmsf": "RMSF", "rg": "Radius of gyration", "distance": "Distance", "hbonds": "Hydrogen bonds"}
ANALYSES = {"contacts": "contacts", "hbonds": "hydrogen_bonds", "clashes": "clashes"}

HELP = {
    "select": "select <spec> | select add <spec> | select subtract <spec> | select clear   — choose residues",
    "show": "show <cartoon|sticks|spheres|lines|ball|backbone> [spec]   — draw them that way (cartoon /A, sticks :ASP)",
    "hide": "hide [sticks] [spec]   — hide the atoms of a spec (or stop drawing them as sticks)",
    "isolate": "isolate <spec>   — show only that and hide the rest",
    "color": "color <scheme|name|#hex> [spec]   — schemes: element chain residue role bfactor occupancy plddt reset; "
             "names: " + " ".join(COLOURS),
    "view": "view [spec]   — no spec: reset the camera; with a spec: centre and fit it   (also: focus, zoom, center)",
    "label": "label [spec]   — write the residue names on them",
    "contacts": "contacts | hbonds | clashes [spec]   — analyse; with a spec, select it first and keep the hits that involve it",
    "undo": "undo   — take back the last change (selection, or colour/representation/visibility, whichever came last); "
            "undo selection | undo view   — say which",
    "clip": "clip <percent> | clip back <percent> | clip 20 back 30 | clip off   — cut the structure away with section "
            "planes (the wheel is the front one, Alt+wheel the back one); clip 40 takes the front 40% of its depth, "
            "front and back together at most " + str(MAX_CLIP_PERCENT),
    "slab": "slab <percent> | slab off   — same as clip",
    "fog": "fog on | fog off   — fade distant parts toward the background (off by default)",
    "script": "a line may hold several commands separated by ;   — show sticks :ASP; color red :ASP; view :ASP. "
              "The whole line is checked first; it runs in order and stops at the first command that fails.",
    "rmsd": "rmsd [spec] [fit <spec> | nofit]   — RMSD over the trajectory, after superposing on the backbone of the fit spec "
            "(default: the spec itself); the chart opens under the viewer",
    "rmsf": "rmsf [spec] [fit <spec> | nofit]   — per-atom fluctuation (alpha carbons) over the trajectory",
    "rg": "rg [spec]   — radius of gyration of the spec over the trajectory",
    "distance": "distance <spec> to <spec>   — distance between the centres of two groups over the trajectory",
    "hbonds": "hbonds [spec]   — hydrogen bonds in this frame;  hbonds <spec> to <spec>   — how many join two groups, frame by frame, over the trajectory",
    "spec": "specs: /A  /A:10-15  :10-15,20  :12A  :ASP  protein nucleic ligand water ions all sel none · combine with & | ~ ( )",
}


def _spec(words: list[str], verb: str, *, required: bool = False) -> str | None:
    text = " ".join(words).strip()
    if not text:
        if required:
            raise CommandError(f"{verb} what? Give a spec, for example {verb} /A:10-15 or {verb} protein (type help spec)")
        return None
    try:
        parse_spec(text)
    except SpecError as exc:
        raise CommandError(f"{verb}: {exc} (type help spec)") from exc
    return text


def _viewer(command_id: str, spec: str | None, parameters: dict | None = None) -> Call:
    """A viewer command. No target means *everything* here, as in ChimeraX (the tool alone means the selection)."""
    args: dict[str, Any] = {"command_id": command_id}
    if spec or command_id not in SCENE_COMMANDS:
        args["spec"] = spec or "all"
    if parameters:
        args["parameters"] = parameters
    return Call("viewer_apply", args)


def _colour(token: str) -> str:
    if token.startswith("#"):
        digits = token[1:]
        if re.fullmatch(r"[0-9a-fA-F]{3}", digits):
            digits = "".join(c * 2 for c in digits)
        if not re.fullmatch(r"[0-9a-fA-F]{6}", digits):
            raise CommandError(f"{token!r} is not a colour: write #rgb or #rrggbb (or a name: {' '.join(COLOURS)})")
        return "#" + digits.lower()
    return COLOURS[token.lower()]


def _clear() -> list[Call]:
    return [Call("selection_select_spec", {"spec": "none", "mode": "replace"})]


def _parse_select(rest: list[str]) -> list[Call]:
    if not rest:
        raise CommandError("select what? Give a spec (select /A:10-15), or 'select clear'")
    head = rest[0].lower()
    if head in ("clear", "none") and len(rest) == 1:
        return _clear()
    mode, spec_words = "replace", rest
    if head in ("add", "subtract", "remove"):
        mode, spec_words = ("add" if head == "add" else "remove"), rest[1:]
    return [Call("selection_select_spec", {"spec": _spec(spec_words, "select", required=True), "mode": mode})]


def _parse_show(verb: str, rest: list[str]) -> list[Call]:
    words = rest if verb == "show" else [verb, *rest]
    if not words:
        raise CommandError("what to show? show cartoon | sticks | spheres | lines | ball | backbone [spec]")
    word = words[0].lower()
    if word not in REPRESENTATIONS:
        raise CommandError(f"{words[0]!r} is not a representation. Use one of: cartoon, sticks, spheres, lines, ball, "
                           f"backbone — for example show sticks {words[0]}. (To see only a part: isolate <spec>)")
    return [_viewer(REPRESENTATIONS[word], _spec(words[1:], "show"))]


def _parse_hide(rest: list[str]) -> list[Call]:
    if rest and rest[0].lower() in REPRESENTATIONS:
        if REPRESENTATIONS[rest[0].lower()] != "representation.sticks":
            raise CommandError(f"only sticks can be hidden by name (hide sticks [spec]); to stop drawing atoms use "
                               f"hide <spec>, or draw them another way with show {rest[0].lower()} / show cartoon")
        return [_viewer("representation.hide_sticks", _spec(rest[1:], "hide"))]
    return [_viewer("view.hide", _spec(rest, "hide", required=True))]


def _parse_color(verb: str, rest: list[str]) -> list[Call]:
    if not rest:
        raise CommandError("which colour? color <scheme|name|#hex> [spec] — schemes: " + " ".join(SCHEMES))
    word = rest[0]
    spec = _spec(rest[1:], verb)
    if word.lower() in SCHEMES:
        return [_viewer(SCHEMES[word.lower()], spec)]
    if word.startswith("#") or word.lower() in COLOURS:
        return [_viewer("color.custom", spec, {"color": _colour(word)})]
    raise CommandError(f"{word!r} is not a colour or a colouring scheme. Schemes: {' '.join(SCHEMES)}. "
                       f"Names: {' '.join(COLOURS)}. Or #rrggbb.")


def _parse_analysis(verb: str, rest: list[str]) -> list[Call]:
    kind = ANALYSES[verb]
    spec = _spec(rest, verb)
    if spec is None:
        return [Call("analysis_run", {"kind": kind})]
    return [Call("selection_select_spec", {"spec": spec, "mode": "replace"}),
            Call("analysis_run", {"kind": kind, "restrict_to_selection": True})]


def _parse_metric(verb: str, rest: list[str]) -> list[Call]:
    """rmsd/rmsf [spec] [fit <spec>|nofit] · rg [spec] · distance|hbonds <spec> to <spec>."""
    metric = verb.lower()
    if metric in ("distance", "hbonds"):
        words = [w.lower() for w in rest]
        if "to" not in words:
            raise CommandError(f"{metric} between what? Write two groups: {metric} /B to ions (type help {metric})")
        cut = words.index("to")
        first, second = _spec(rest[:cut], metric, required=True), _spec(rest[cut + 1:], metric, required=True)
        return [Call("trajectory_metric", {"metric": metric, "spec": first, "spec_b": second})]
    args: dict[str, Any] = {"metric": metric}
    words = list(rest)
    lowered = [w.lower() for w in words]
    if metric in ("rmsd", "rmsf"):
        if "nofit" in lowered:
            args["fit"] = False
            words = [w for w in words if w.lower() != "nofit"]
            lowered = [w.lower() for w in words]
        if "fit" in lowered:
            cut = lowered.index("fit")
            fit_spec = _spec(words[cut + 1:], "fit")
            if fit_spec is None:
                raise CommandError("fit what? Name the group to superpose on, for example rmsd /B fit /A (type help rmsd)")
            args["fit_spec"] = fit_spec
            words = words[:cut]
    spec = _spec(words, verb)
    if spec is not None:
        args = {"metric": metric, "spec": spec, **{k: v for k, v in args.items() if k != "metric"}}
    return [Call("trajectory_metric", args)]


def _percent(verb: str, token: str) -> float:
    word = token.lower().rstrip("%")
    if word in ("off", "none", "reset"):
        return 0.0
    try:
        percent = float(word)
    except ValueError:
        raise CommandError(f"{token!r} is not a percentage: {verb} 40, {verb} back 30, or {verb} off") from None
    if percent < 0:
        raise CommandError(f"{token!r} is not a percentage: {verb} 40, {verb} back 30, or {verb} off")
    if percent > MAX_CLIP_PERCENT:
        raise CommandError(f"{verb} {token}: at most {MAX_CLIP_PERCENT} percent, so some of the structure is always left")
    return percent


def _parse_clip(verb: str, rest: list[str]) -> list[Call]:
    """clip <front%> · clip back <%> · clip <front%> back <%> · clip off (both planes)."""
    if not rest:
        raise CommandError(f"{verb} what? {verb} 40 cuts the front 40% of the depth away; {verb} back 30 cuts from "
                           f"behind; {verb} off brings it all back")
    words = [w.lower() for w in rest]
    if words[0] in ("off", "none", "reset"):
        if len(words) > 1:
            raise CommandError(f"{verb} off takes nothing after it")
        return [_viewer("view.slab", None, {"amount": 0.0, "back": 0.0})]
    parameters: dict[str, float] = {}
    if words[0] != "back":
        parameters["amount"] = round(_percent(verb, rest[0]) / 100, 4)
        rest, words = rest[1:], words[1:]
    if words:
        if words[0] != "back" or len(words) != 2:
            raise CommandError(f"{verb}: after the front percentage write back <percent>, for example {verb} 20 back 30")
        parameters["back"] = round(_percent(verb, rest[1]) / 100, 4)
    if parameters.get("amount", 0) + parameters.get("back", 0) > MAX_CLIP_PERCENT / 100 + 1e-9:
        raise CommandError(f"{verb}: front and back together can cut at most {MAX_CLIP_PERCENT} percent, so some of the "
                           "structure is always left")
    return [_viewer("view.slab", None, parameters)]


def _parse_fog(rest: list[str]) -> list[Call]:
    word = rest[0].lower() if rest else ""
    if word not in ("on", "off"):
        raise CommandError("fog on, or fog off")
    return [_viewer("view.fog", None, {"enabled": word == "on"})]


def _parse_undo(rest: list[str]) -> list[Call]:
    if not rest:
        return [Call("undo_last", {})]
    word = rest[0].lower()
    if word in ("selection", "sel"):
        return [Call("selection_undo", {})]
    if word in ("view", "appearance", "color", "colour", "look"):
        return [Call("appearance_undo", {})]
    raise CommandError("undo what? undo (the last change), undo selection, or undo view (colour, representation, visibility)")


def split_statements(text: str) -> list[str]:
    """`a; b;; c ;` -> ['a', 'b', 'c']. Specs never contain a semicolon, so this cannot cut one in half."""
    return [part.strip() for part in (text or "").split(";") if part.strip()]


def parse_command(text: str) -> list[Call]:
    """Text to tool calls (every statement of the line, in order). Raises `CommandError`; touches nothing."""
    statements = split_statements(text)
    if not statements:
        raise CommandError("type a command, for example: select /A:10-15  (type help for the list)")
    return [call for statement in statements for call in _parse_statement(statement)]


def _parse_statement(text: str) -> list[Call]:
    text = text.strip()
    if text.startswith("~select"):
        return _clear()
    words = text.split()
    verb, rest = words[0].lower(), words[1:]

    if verb == "help":
        return []
    if verb in ("select", "sel"):
        return _parse_select(rest)
    if verb == "clear":
        return _clear()
    if verb == "undo":
        return _parse_undo(rest)
    if verb in ("clip", "slab"):
        return _parse_clip(verb, rest)
    if verb == "fog":
        return _parse_fog(rest)
    if verb == "show" or verb in REPRESENTATIONS:
        return _parse_show(verb, rest)
    if verb == "hide":
        return _parse_hide(rest)
    if verb == "isolate":
        return [_viewer("view.isolate", _spec(rest, "isolate", required=True))]
    if verb in ("color", "colour"):
        return _parse_color(verb, rest)
    if verb == "view" and not rest:
        return [_viewer("view.reset", None)]
    if verb == "view" or verb in VIEWS:
        command = "view.focus" if verb == "view" else VIEWS[verb]
        return [_viewer(command, _spec(rest, verb, required=verb != "view"))]
    if verb == "label":
        return [_viewer("representation.label", _spec(rest, "label"))]
    if verb == "hbonds" and "to" in [w.lower() for w in rest]:
        return _parse_metric(verb, rest)        # two groups: over the trajectory; one or none: this frame
    if verb in ANALYSES:
        return _parse_analysis(verb, rest)
    if verb in METRICS:
        return _parse_metric(verb, rest)

    verbs = ["select", "show", "hide", "isolate", "color", "colour", "view", "focus", "zoom", "center", "label",
             "contacts", "hbonds", "clashes", "undo", "clear", "help", "clip", "slab", "fog", *METRICS, *REPRESENTATIONS]
    close = difflib.get_close_matches(verb, verbs, n=1, cutoff=0.6)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    raise CommandError(f"unknown command {words[0]!r}.{hint} Type help for the list.")


# --------------------------------------------------------------------------- running

def _describe(call: Call, result: dict) -> str:
    tool = call.tool
    if tool == "selection_select_spec":
        selection = result.get("selection") or {}
        if call.args["spec"] == "none":
            return "Selection cleared."
        verb = {"replace": "Selected", "add": "Added to the selection:", "remove": "Removed from the selection:"}[call.args["mode"]]
        return (f"{verb} {result.get('residues', 0)} residues ({result.get('atoms', 0)} atoms); "
                f"{selection.get('residues', 0)} selected now.")
    if tool == "viewer_apply" and call.args.get("command_id") == "view.slab":
        amount = float(call.args["parameters"]["amount"])
        return f"Section plane at {round(amount * 100)}% of the depth." if amount else "Section plane removed: all of it is shown."
    if tool == "viewer_apply" and call.args.get("command_id") == "view.fog":
        return "Depth fog on." if call.args["parameters"]["enabled"] else "Depth fog off."
    if tool == "viewer_apply":
        label = str(result.get("label") or result.get("command")).rstrip("….")
        return f"{label}: sent for {result['atoms']} atoms." if result.get("atoms") else f"{label}: sent for the whole scene."
    if tool == "trajectory_metric":
        unit, count = result.get("unit", "Å"), result.get("frames_sampled", 0)
        name = METRICS[call.args["metric"]]
        window = f" ({result['time_range'][0]}–{result['time_range'][1]})" if all(result.get("time_range") or []) else ""
        if result.get("x_axis") == "atom":
            return (f"{name} per atom over {count} frames{window}: mean {result['mean']:.2f} {unit}, "
                    f"max {result['maximum']:.2f} {unit}; {result['measured_atoms']} atoms, {result['fit']}.")
        return (f"{name} over {count} frames{window}: mean {result['mean']:.2f} {unit}, max {result['maximum']:.2f} {unit}, "
                f"last {result['values'][-1]:.2f} {unit}; {result['measured_atoms']} atoms, {result['fit']}.")
    if tool == "analysis_run":
        return str(result.get("summary") or f"{result.get('count', 0)} {result.get('kind', 'results')}")
    if tool == "selection_undo" or (tool == "undo_last" and result.get("undid") == "selection"):
        return "Selection restored."
    if tool in ("appearance_undo", "undo_last"):
        return "Asked the viewport to take back the last colour, representation or visibility change."
    return "Done."


def _help(topic: str | None) -> list[str]:
    if topic and topic.lower() in HELP:
        return [HELP[topic.lower()]]
    if topic and topic.lower() in REPRESENTATIONS:
        return [HELP["show"]]
    if topic and topic.lower() in ("colour", "colors"):
        return [HELP["color"]]
    if topic:
        return [f"no help for {topic!r}. Topics: " + ", ".join(HELP)]
    return [HELP[k] for k in ("select", "show", "hide", "isolate", "color", "view", "clip", "fog", "label", "contacts",
                              "rmsd", "distance", "undo", "script", "spec")]


def run_text(ctx, tools: dict, text: str) -> dict:
    """Run one line. Returns `{ok, lines, ui}`; `ui` is what the interface applies, in order, exactly as for a copilot turn."""
    words = (text or "").split()
    if words and words[0].lower() == "help":
        return {"ok": True, "lines": _help(words[1] if len(words) > 1 else None), "ui": []}
    statements = split_statements(text)
    owner: list[int] = []            # which statement each call came from
    calls: list[Call] = []
    try:
        for number, statement in enumerate(statements or [""], start=1):
            parsed = parse_command(statement) if statements else parse_command(text)
            calls.extend(parsed)
            owner.extend([number] * len(parsed))
    except CommandError as exc:
        message = str(exc)
        lines = [message[:1].upper() + message[1:]]
        if len(statements) > 1:
            lines.append(f"(statement {number} of {len(statements)}: {statements[number - 1]!r}; nothing was run)")
        return {"ok": False, "lines": lines, "ui": []}

    def where(position: int) -> str:
        if len(statements) < 2:
            return ""
        return f"Stopped at statement {owner[position]} of {len(statements)}: {statements[owner[position] - 1]!r}."

    lines: list[str] = []
    ui: list[dict] = []
    for position, call in enumerate(calls):
        result = execute(ctx, tools, call.tool, call.args)
        status = result.get("status")
        if status not in ("success", "dispatched", "partial"):
            error = result.get("error") or {}
            lines.append(error.get("message") or f"{call.tool} returned {status}")
            if where(position):
                lines.append(where(position))
            return {"ok": False, "lines": lines, "ui": ui}
        if ctx.ui:
            ui.append({"tool": call.tool, **ctx.ui})
        lines.append(_describe(call, result))
        for warning in result.get("warnings") or []:
            lines.append("Note: " + warning)
    return {"ok": True, "lines": lines, "ui": ui}
