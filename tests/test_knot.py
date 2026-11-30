"""Knot (the copilot): live progress, stopping a turn, disconnecting.

A turn can take a minute. Until now the interface saw nothing until it ended and
had no way to say "stop". The loop now reports each model call and each tool
call as it happens, and checks a stop flag between them.

The rule that matters when stopping: the conversation history must stay valid.
A model reply that asked for two tools and had only one run, with no result for
the other, is a history every provider rejects on the next message. So a stopped
turn answers every requested call (with a "cancelled" result) and closes with an
assistant message, and the next turn works.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from titan.copilot import Copilot
from titan.copilot.llm import Reply
from titan.copilot.tools import execute
from titan.session.protocol import Request
from titan.session.sidecar import Sidecar

from test_copilot import Scripted, ctx, memory, pdb, tool_reply  # noqa: F401  (fixtures)
from test_copilot_sidecar import open_structure, rpc  # noqa: F401


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_HOME", str(tmp_path / "home"))


@pytest.fixture
def knot(ctx, tmp_path):  # noqa: F811
    return Copilot(ctx, audit_path=tmp_path / "audit.jsonl")


def text_reply(text: str) -> Reply:
    return Reply(text=text, usage={"input": 1, "output": 1})


def assert_history_is_valid(messages):
    """Every tool call an assistant message made has exactly one tool result after it."""
    wanted = None
    for message in messages:
        if message["role"] == "assistant":
            assert not wanted, f"tool calls without results: {wanted}"
            wanted = {c["id"] for c in message.get("tool_calls") or []} or None
        elif message["role"] == "tool":
            assert wanted and message["tool_call_id"] in wanted, message
            wanted.discard(message["tool_call_id"])
            wanted = wanted or None
        else:
            assert not wanted, f"a {message['role']} message arrived with tool calls unanswered: {wanted}"
    assert not wanted


# ------------------------------------------------------------------- persona


def test_the_assistant_is_called_knot(knot):
    assert knot.system_prompt("oi").startswith("You are Knot")


# ------------------------------------------------------------------ progress


def test_each_model_call_and_each_tool_call_is_reported_in_order(knot):
    knot.provider = Scripted(tool_reply(("selection_get", {})), text_reply("nada selecionado"))
    events: list[dict] = []

    out = knot.chat("o que está selecionado?", on_progress=events.append)

    assert [e["kind"] for e in events] == ["thinking", "step_start", "step_end", "thinking"]
    start, end = events[1], events[2]
    assert start["tool"] == end["tool"] == "selection_get"
    assert end["status"] == out.steps[0].status and end["summary"] == out.steps[0].summary
    assert out.text == "nada selecionado" and out.stopped == ""


def test_a_turn_with_no_progress_listener_still_works(knot):
    knot.provider = Scripted(text_reply("oi"))
    assert knot.chat("oi").text == "oi"


# ------------------------------------------------------------------ stopping


def test_stopping_before_the_model_is_asked_calls_nothing(knot):
    provider = Scripted()                      # raises if the loop asks for a reply
    knot.provider = provider

    out = knot.chat("oi", cancelled=lambda: True)

    assert out.stopped == "cancelled" and provider.seen == []
    assert_history_is_valid(knot.messages)
    assert knot.messages[-1]["role"] == "assistant"


def test_stopping_between_two_tool_calls_skips_the_second_and_keeps_history_valid(knot, ctx):
    knot.provider = Scripted(
        tool_reply(("selection_select_component", {"name": "MG"}), ("selection_clear", {})),
    )
    stop = {"now": False}

    def on_progress(event):
        if event["kind"] == "step_end":         # the user presses Stop after the first tool finishes
            stop["now"] = True

    out = knot.chat("seleciona o Mg e limpa", on_progress=on_progress, cancelled=lambda: stop["now"])

    assert out.stopped == "cancelled"
    assert [s.tool for s in out.steps] == ["selection_select_component", "selection_clear"]
    assert out.steps[0].status == "success"
    assert out.steps[1].status == "cancelled", "the skipped call is shown as skipped, not hidden"
    still = execute(ctx, knot.tools, "selection_get", {})
    assert still["status"] == "success" and still["selection"]["atoms"] > 0, \
        "the second tool (clear) must not have run: the Mg is still selected"
    assert_history_is_valid(knot.messages)


def test_the_next_message_after_a_stop_is_accepted(knot):
    knot.provider = Scripted(tool_reply(("selection_clear", {}), ("selection_get", {})))
    stop = {"now": False}
    knot.chat("faz duas coisas", cancelled=lambda: stop["now"],
              on_progress=lambda e: stop.update(now=True) if e["kind"] == "step_end" else None)
    provider = Scripted(text_reply("pronto"))
    knot.provider = provider

    out = knot.chat("e agora?")

    assert out.text == "pronto" and out.error == ""
    sent = provider.seen[0][1]
    assert_history_is_valid(sent)


# ----------------------------------------------------------------- the sidecar


def events_of(lines, type_):
    parsed = [json.loads(line) if isinstance(line, str) else line for line in lines]
    return [p for p in parsed if p.get("type") == type_]


def test_the_sidecar_streams_progress_events_during_a_turn(tmp_path, pdb):  # noqa: F811
    lines: list = []
    sidecar = Sidecar(emit=lines.append)
    open_structure(sidecar, tmp_path, pdb)
    sidecar._copilot_instance().provider = Scripted(tool_reply(("selection_get", {})), text_reply("ok"))

    reply = asyncio.run(sidecar.handle(Request(id="c", method="copilot.chat", params={"text": "?"})))

    assert reply.ok and reply.result["turn"]["text"] == "ok"
    kinds = [e["payload"]["kind"] for e in events_of(lines, "copilot.progress")]
    assert kinds == ["thinking", "step_start", "step_end", "thinking"]


def test_copilot_cancel_stops_the_running_turn_and_the_flag_is_fresh_next_time(tmp_path, pdb):  # noqa: F811
    sidecar = Sidecar(emit=lambda line: None)
    open_structure(sidecar, tmp_path, pdb)

    class StopsWhileThinking(Scripted):
        def complete(self, system, messages, tools):
            sidecar.do_copilot_cancel({})        # the user presses Stop while the model is working
            return super().complete(system, messages, tools)

    copilot = sidecar._copilot_instance()
    copilot.provider = StopsWhileThinking(tool_reply(("selection_clear", {})))
    stopped = asyncio.run(sidecar.handle(Request(id="1", method="copilot.chat", params={"text": "limpa"})))

    turn = stopped.result["turn"]
    assert turn["stopped"] == "cancelled"
    assert [s["status"] for s in turn["steps"]] == ["cancelled"], "the tool the model asked for did not run"

    copilot.provider = Scripted(text_reply("de novo"))
    again = asyncio.run(sidecar.handle(Request(id="2", method="copilot.chat", params={"text": "oi"})))
    assert again.result["turn"]["text"] == "de novo" and again.result["turn"]["stopped"] == ""


def test_disconnect_forgets_the_model_and_the_conversation(tmp_path, pdb):  # noqa: F811
    sidecar = Sidecar(emit=lambda line: None)
    open_structure(sidecar, tmp_path, pdb)
    copilot = sidecar._copilot_instance()
    copilot.provider = Scripted(text_reply("oi"))
    asyncio.run(sidecar.handle(Request(id="1", method="copilot.chat", params={"text": "oi"})))
    assert copilot.status()["messages"] > 0

    status = rpc(sidecar, "copilot.disconnect")

    assert status.ok and status.result["configured"] is False and status.result["messages"] == 0
    assert rpc(sidecar, "copilot.status").result["provider"] is None
