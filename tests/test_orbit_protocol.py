"""The Orbit payload contract, checked across the language boundary.

The shell is TypeScript, the renderer is JavaScript in an HTML file, and until
now nothing compared them. `desktop/src/lib/useWorkspace.ts` sent
`highlight_atoms {atoms: [...]}`; `viewer/index.html` read only `residue_ids`
and did `Array.isArray(params.residue_ids) ? params.residue_ids : []`. Both
files were self-consistent. `Record<string, unknown>` accepted the payload, the
renderer accepted the message, and the handler turned an unknown key into an
empty list — so every finding click in the Inspect workspace cleared the
highlight and lit nothing, silently, for as long as it took someone to run the
viewport by hand.

Two independent sources are parsed here and compared: the viewer's
`ORBIT_SCHEMA` and every literal payload the shell actually sends. Neither is
taken as the definition of the other, which is what makes this a contract test
rather than a spelling test.

The *behavioural* half — that a malformed payload is refused and changes
nothing — is proved in a real browser by `tools/probe_interaction.mjs` and
gated by `tests/test_live_viewer_gate.py`. Static parsing cannot prove that,
and this file does not claim to.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from test_viewer_contract import strip_comments

ROOT = Path(__file__).resolve().parents[1]
VIEWER = ROOT / "viewer" / "index.html"
ORBIT_TS = ROOT / "desktop" / "src" / "lib" / "orbit.ts"
SHELL = ROOT / "desktop" / "src"


@pytest.fixture(scope="module")
def viewer_source() -> str:
    return strip_comments(VIEWER.read_text())


@pytest.fixture(scope="module")
def schema(viewer_source: str) -> dict[str, dict]:
    """The renderer's own schema, parsed out of the file that enforces it."""
    return parse_viewer_schema(viewer_source)


def parse_viewer_commands(source: str) -> set[str]:
    """The renderer's allowlist, sliced at its own closing bracket.

    Not "up to the next function": `ORBIT_SCHEMA` sits between the two now, and
    a slice that swallowed it collected every type name as a command.
    """
    start = source.index("const ORBIT_COMMANDS = [")
    block = source[start : source.index("];", start)]
    return set(re.findall(r"'(\w+)'", block))


def parse_viewer_schema(source: str) -> dict[str, dict]:
    start = source.index("const ORBIT_SCHEMA = {")
    block = source[start : source.index("function orbitTypeName", start)]

    entries: dict[str, dict] = {}
    heads = list(re.finditer(r"^    (\w+): \{", block, re.M))
    for index, head in enumerate(heads):
        end = heads[index + 1].start() if index + 1 < len(heads) else len(block)
        body = block[head.end() : end]

        fields_match = re.search(r"fields: \{(.*?)\n?\s*\},", body, re.S)
        if fields_match is None:
            fields_match = re.search(r"fields: \{(.*?)\}", body, re.S)
        fields = dict(re.findall(r"(\w+): '([\w]+)'", fields_match.group(1)))

        required = re.search(r"required: \[(.*?)\]", body, re.S)
        one_of = re.search(r"exactly_one_of: \[(.*?)\]", body, re.S)

        entries[head.group(1)] = {
            "fields": fields,
            "required": re.findall(r"'(\w+)'", required.group(1)) if required else [],
            "exactly_one_of": (
                re.findall(r"'(\w+)'", one_of.group(1)) if one_of else []
            ),
        }
    return entries


def shell_files() -> list[tuple[Path, str]]:
    """Every shell source, with prose removed.

    Comments are stripped because this file's subject is discussed in them:
    `orbit.ts` explains the contract by writing out the very call it forbids,
    and a scan of raw source reads that explanation as a call site.
    """
    out: list[tuple[Path, str]] = []
    for path in sorted(SHELL.rglob("*.ts*")):
        if ".bak" in path.name:
            continue
        out.append((path, strip_comments(path.read_text())))
    return out


def shell_sends() -> list[tuple[Path, int, str, set[str]]]:
    """Every `orbit.send("cmd", { ... })` literal in the shell.

    Only object literals are read. A spread or a variable is skipped rather
    than guessed at, and `test_every_send_payload_is_a_literal` keeps that from
    becoming a way to hide a call site from this test.
    """
    found: list[tuple[Path, int, str, set[str]]] = []
    for path, text in shell_files():
        for match in re.finditer(
            r'orbit\.send\(\s*"(\w+)"\s*(?:,\s*(\{.*?\})\s*)?\)', text, re.S
        ):
            command, literal = match.group(1), match.group(2)
            line = text[: match.start()].count("\n") + 1
            if literal is None:
                found.append((path, line, command, set()))
                continue
            # Top-level keys only: a nested object's keys are that field's
            # business, not this command's. Both `{ atoms: x }` and the
            # shorthand `{ atoms }` count — they send the same field, and
            # reading only the first form reported a real call site as sending
            # nothing at all.
            keys = set(
                re.findall(r"(?:^|[{,])\s*(\w+)\s*(?::|[,}])", strip_nested(literal))
            )
            found.append((path, line, command, keys))
    return found


def strip_nested(literal: str) -> str:
    """Flatten one object literal to its own top level."""
    out, depth = [], 0
    for index, char in enumerate(literal):
        if index == 0:
            out.append(char)
            continue
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
        if depth <= 0:
            out.append(char)
    return "".join(out)


# ------------------------------------------------------- the two sides agree


def test_the_viewer_schema_parses(schema: dict[str, dict]):
    """Guard the parser itself; a silently empty schema would pass everything."""
    assert "highlight_atoms" in schema
    assert schema["highlight_atoms"]["fields"] == {
        "atoms": "atom_index_list",
        "residue_ids": "residue_id_list",
        "finding_id": "string_or_null",
    }
    assert schema["highlight_atoms"]["exactly_one_of"] == ["atoms", "residue_ids"]
    assert len(schema) >= 7, sorted(schema)


def test_every_shell_payload_matches_the_renderer_schema(schema: dict[str, dict]):
    """The test that would have caught the original defect on the day it landed."""
    problems: list[str] = []
    for path, line, command, keys in shell_sends():
        if command not in schema:
            continue
        known = set(schema[command]["fields"])
        unknown = keys - known
        if unknown:
            problems.append(
                f"{path.relative_to(ROOT)}:{line} sends {command} with "
                f"{sorted(unknown)}, which the renderer does not accept "
                f"(it accepts {sorted(known)})"
            )
        missing = set(schema[command]["required"]) - keys
        if missing:
            problems.append(
                f"{path.relative_to(ROOT)}:{line} sends {command} without its "
                f"required {sorted(missing)}"
            )
        one_of = schema[command]["exactly_one_of"]
        if one_of:
            present = [field for field in one_of if field in keys]
            if len(present) != 1:
                problems.append(
                    f"{path.relative_to(ROOT)}:{line} sends {command} with "
                    f"{present or 'neither'} of {one_of}; exactly one is required"
                )
    assert not problems, "\n".join(problems)


def test_no_payload_uses_an_alias_for_the_atom_set(schema: dict[str, dict]):
    """One canonical field name for a scene-atom set, and it is `atoms`.

    Checked against the parsed payload *keys*, not against the text. The
    backend's `Selection` domain object has its own `atom_indices` field and
    `orbit.send("highlight_atoms", { atoms: selection.atom_indices })` is the
    correct call — the alias to forbid is the key, never the value.
    """
    aliases = {"atom_indices", "atomIndices", "scene_atom_indices", "indices"}
    offenders = [
        f"{path.relative_to(ROOT)}:{line} sends {command} with "
        f"{sorted(keys & aliases)}; the canonical field is `atoms`"
        for path, line, command, keys in shell_sends()
        if keys & aliases
    ]
    assert not offenders, "\n".join(offenders)
    assert "atoms" in schema["highlight_atoms"]["fields"]


def test_the_command_lists_are_the_same_on_both_sides(viewer_source: str):
    """A command the shell can name and the renderer cannot is dead on arrival."""
    viewer_commands = parse_viewer_commands(viewer_source)

    ts = ORBIT_TS.read_text()
    ts_block = ts[
        ts.index("export type OrbitCommand =") : ts.index("/* ---------------------------------------------------------- payloads")
    ]
    shell_commands = set(re.findall(r'"(\w+)"', ts_block))

    assert shell_commands == viewer_commands, (
        f"only in the shell: {sorted(shell_commands - viewer_commands)}; "
        f"only in the renderer: {sorted(viewer_commands - shell_commands)}"
    )


def test_every_schema_command_is_a_known_command(schema: dict[str, dict], viewer_source: str):
    unknown = set(schema) - parse_viewer_commands(viewer_source)
    assert not unknown, f"schema entries for commands that cannot be sent: {sorted(unknown)}"


def test_the_typescript_payloads_cover_the_schema(schema: dict[str, dict]):
    """Both halves of the fix pin the same commands.

    A command validated at runtime but typed as `Record<string, unknown>` can
    still be got wrong in the editor and only fail in the browser; a command
    typed but not validated fails nowhere at all.
    """
    ts = ORBIT_TS.read_text()
    block = ts[
        ts.index("export interface OrbitCommandPayloads {") :
    ]
    block = block[: block.index("}")]
    typed = set(re.findall(r"^\s*(\w+):", block, re.M))
    assert typed == set(schema), (
        f"typed but not validated: {sorted(typed - set(schema))}; "
        f"validated but not typed: {sorted(set(schema) - typed)}"
    )


def test_every_send_payload_is_a_literal():
    """Keep the call sites readable by the check above.

    A payload assembled elsewhere and passed by name would be invisible here,
    so the contract test would keep passing while the call site drifted.
    """
    escapes: list[str] = []
    for path, text in shell_files():
        for match in re.finditer(r'orbit\.send\(\s*"(\w+)"\s*,\s*([^{\s])', text):
            line = text[: match.start()].count("\n") + 1
            escapes.append(
                f"{path.relative_to(ROOT)}:{line} sends {match.group(1)} with a "
                f"non-literal payload starting {match.group(2)!r}"
            )
    assert not escapes, "\n".join(escapes)


# ------------------------------------------------- the policy, written down


def test_an_empty_atom_list_is_refused_by_policy(viewer_source: str):
    """One explicit policy, stated in the code that enforces it.

    An empty list is what the original defect produced, so accepting it as
    "highlight nothing" would keep the failure mode alive under a new name.
    `clear_highlight` is the command for lighting nothing, and it exists.
    """
    block = viewer_source[
        viewer_source.index("case 'atom_index_list':") :
    ]
    block = block[: block.index("case 'residue_id_list':")]
    assert "use clear_highlight to light nothing" in block
    assert "kind === 'atom_index_list'" in block, (
        "workspace_command must still accept an empty atom list"
    )


def test_invalid_atom_indices_are_rejected_not_filtered(viewer_source: str):
    """Reject, never filter: one policy, so a half-applied command cannot happen."""
    block = viewer_source[viewer_source.index("function orbitAtomIndexReason(value)") :]
    block = block[: block.index("function orbitFieldReason")]
    assert "Number.isInteger(value)" in block
    assert "value < 0" in block
    assert "is outside the" in block


def test_a_rejection_names_the_command_and_the_field(viewer_source: str):
    block = viewer_source[viewer_source.index("function orbitReject(command, field, reason") :]
    block = block[: block.index("function orbitState()")]
    assert "kind: 'protocol'" in block
    assert "command:" in block and "field:" in block and "reason," in block
    assert "console.error" in block


def test_the_handler_no_longer_defaults_a_missing_field_to_empty(viewer_source: str):
    """The exact line that caused it, and it must not come back."""
    block = viewer_source[viewer_source.index("case 'highlight_atoms':") :]
    block = block[: block.index("case 'clear_highlight':")]
    assert "Array.isArray(params.residue_ids) ? params.residue_ids : []" not in block
    assert "Array.isArray(params.atoms) ? params.atoms : []" not in block
    assert "params.residue_ids || []" in block


def test_the_dispatcher_validates_before_it_handles(viewer_source: str):
    block = viewer_source[viewer_source.index("window.addEventListener('message'") :]
    validate = block.index("validateOrbitParams(data.command")
    handle = block.index("orbitHandle(data.command")
    assert validate < handle, "a payload is read before it is judged"
    assert "orbitReject(data.command, fault.field, fault.reason" in block
