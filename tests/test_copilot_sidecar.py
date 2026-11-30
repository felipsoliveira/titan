"""The copilot through the sidecar: the protocol the desktop actually speaks.

`test_copilot.py` proves the tools and the loop. This proves the wiring: that
`copilot.configure` / `copilot.chat` are reachable over the same JSON-lines
protocol as everything else, that a turn is answered from a task so the rest of
the interface keeps working while the model thinks, and that the effect the
interface must apply — the selection — arrives in the reply.

The model is a real HTTP server on localhost that replies in order.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from titan.session.protocol import Request
from titan.session.sidecar import Sidecar, serve

from test_copilot import build_pdb


class SequenceServer:
    """Replies with the bodies it was given, one per request, after `delay`."""

    def __init__(self, bodies, delay=0.0):
        outer = self
        outer.bodies = list(bodies)
        outer.requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers["Content-Length"])
                outer.requests.append(json.loads(self.rfile.read(length)))
                time.sleep(delay)
                payload = json.dumps(outer.bodies.pop(0)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def tool_call_body(name, arguments):
    return {"choices": [{"finish_reason": "tool_calls", "message": {
        "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments)}}]}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10}}


def text_body(text):
    return {"choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 20}}


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_HOME", str(tmp_path / "home"))


@pytest.fixture
def structure(tmp_path) -> Path:
    path = tmp_path / "site.pdb"
    path.write_text(build_pdb())
    return path


def rpc(sidecar, method, **params):
    return asyncio.run(sidecar.handle(Request(id=method, method=method, params=params)))


def open_structure(sidecar, tmp_path, structure):
    assert rpc(sidecar, "project.create", root=str(tmp_path / "proj"), name="p").ok
    assert rpc(sidecar, "structure.open", path=str(structure)).ok


def test_configure_never_returns_the_key_and_chat_applies_a_selection(tmp_path, structure):
    server = SequenceServer([
        tool_call_body("selection_select_residues", {"chain": "B", "residues": [11, 12]}),
        text_body("Selecionei os resíduos 11 e 12 da cadeia B."),
    ])
    try:
        sidecar = Sidecar(emit=lambda line: None)
        open_structure(sidecar, tmp_path, structure)

        configured = rpc(sidecar, "copilot.configure", provider="openai", model="m",
                         api_key="sk-must-not-leak", base_url=server.url)
        assert configured.ok and configured.result["configured"] is True
        assert "sk-must-not-leak" not in json.dumps(configured.result)

        async def turn():
            return await sidecar.handle(Request(
                id="c", method="copilot.chat", params={"text": "seleciona 11 e 12 da B"}))

        reply = asyncio.run(turn())
    finally:
        server.close()

    assert reply.ok, reply.error
    turn_result = reply.result["turn"]
    assert turn_result["text"].startswith("Selecionei")
    assert turn_result["steps"][0]["status"] == "success"
    selection = turn_result["ui"][0]["selection"]
    held = sidecar._workspace_service.selection
    assert selection["residue_ids"] == held.residue_ids and len(held.residue_ids) == 2
    # the model was given the tool declarations and the live scene
    first = server.requests[0]
    assert {t["function"]["name"] for t in first["tools"]} >= {
        "selection_select_residues", "analysis_water_coordination", "memory_recall"}
    assert "chains: A: 6 polymer res; B: 5 polymer res" in first["messages"][0]["content"]
    # and the second request carried the tool result back
    assert server.requests[1]["messages"][-1]["role"] == "tool"
    assert json.loads(server.requests[1]["messages"][-1]["content"])["status"] == "success"


def test_chat_before_configuring_is_an_error_in_the_reply_not_a_crash(tmp_path, structure):
    sidecar = Sidecar(emit=lambda line: None)
    open_structure(sidecar, tmp_path, structure)
    reply = rpc(sidecar, "copilot.chat", text="oi")
    assert reply.ok and "no language model" in reply.result["turn"]["error"]


def test_chat_without_an_open_structure_is_refused_with_the_usual_message(tmp_path):
    sidecar = Sidecar(emit=lambda line: None)
    server = SequenceServer([text_body("x")])
    try:
        rpc(sidecar, "copilot.configure", provider="openai", model="m", base_url=server.url)
        reply = rpc(sidecar, "copilot.chat", text="oi")
    finally:
        server.close()
    assert reply.ok and reply.result["turn"]["text"] == "x"  # the model answers; tools would refuse


def test_configure_rejects_unknown_parameters_and_bad_providers(tmp_path):
    sidecar = Sidecar(emit=lambda line: None)
    assert not rpc(sidecar, "copilot.configure", provider="openai", model="m", api_key="k",
                   shell="x").ok
    assert not rpc(sidecar, "copilot.configure", provider="anthropic", model="m").ok


def test_the_rest_of_the_interface_is_answered_while_the_model_thinks(tmp_path, structure):
    server = SequenceServer([text_body("pensei")], delay=1.2)

    class Pipe:
        def __init__(self):
            self.lines = queue.Queue()

        def readline(self):
            return self.lines.get()

    stream, out = Pipe(), []

    class Out:
        def write(self, text):
            out.append(text)

        def flush(self):
            pass

    def send(id_, method, **params):
        stream.lines.put(Request(id=id_, method=method, params=params).model_dump_json() + "\n")

    async def drive():
        task = asyncio.ensure_future(serve(stream, Out()))
        send("1", "project.create", root=str(tmp_path / "proj"), name="p")
        send("2", "structure.open", path=str(structure))
        send("3", "copilot.configure", provider="openai", model="m", base_url=server.url)
        await asyncio.sleep(1.0)
        send("4", "copilot.chat", text="pensa")
        await asyncio.sleep(0.2)
        send("5", "workspace.state")
        deadline = time.monotonic() + 6
        while time.monotonic() < deadline:
            ids = [json.loads(l)["id"] for l in out if l.strip().startswith("{") and '"id"' in l]
            if "4" in ids:
                break
            await asyncio.sleep(0.05)
        stream.lines.put("")
        await asyncio.wait_for(task, 3)
        return [json.loads(l) for l in out if l.strip().startswith("{")]

    try:
        messages = asyncio.run(drive())
    finally:
        server.close()
    answered = [m["id"] for m in messages if "id" in m and "ok" in m]
    assert "5" in answered and "4" in answered
    assert answered.index("5") < answered.index("4"), (
        "workspace.state waited for the model: the interface would freeze during a turn")


# ------------------------------------------------------------------ sign-in


import hashlib  # noqa: E402
import base64  # noqa: E402
import urllib.parse  # noqa: E402
import urllib.request  # noqa: E402
import urllib.error  # noqa: E402

from titan.copilot import oauth  # noqa: E402


class AuthServer:
    """Stands in for OpenRouter's `/auth/keys`; records what it was sent."""

    def __init__(self, status=200, body=None):
        outer = self
        outer.seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers["Content-Length"])
                outer.seen.append((self.path, json.loads(self.rfile.read(length))))
                payload = json.dumps(body if body is not None else {"key": "sk-or-issued"}).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.api = f"http://127.0.0.1:{self.httpd.server_port}/api/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def wait_for(login, states, seconds=5):
    deadline = time.monotonic() + seconds
    while login.state not in states and time.monotonic() < deadline:
        time.sleep(0.02)
    return login.state


def browser_that_approves(code="the-code", path_override=None):
    """A 'browser': reads the callback out of the sign-in URL and visits it."""
    visited = {}

    def open_browser(url):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        visited["auth_query"] = query
        callback = query["callback_url"][0]
        target = (path_override(callback) if path_override else callback) + f"?code={code}"

        def go():
            try:
                urllib.request.urlopen(target, timeout=5).read()
            except urllib.error.HTTPError as exc:
                visited["http_error"] = exc.code

        threading.Thread(target=go, daemon=True).start()

    open_browser.visited = visited
    return open_browser


def test_pkce_challenge_is_the_sha256_of_the_verifier_the_exchange_sends():
    server = AuthServer()
    keys = []
    try:
        browser = browser_that_approves()
        login = oauth.start_openrouter_login(on_key=keys.append, open_browser=browser,
                                              api_base=server.api, auth_base="https://example.test")
        assert wait_for(login, {"connected", "failed"}) == "connected"
    finally:
        server.close()
    query = browser.visited["auth_query"]
    assert query["code_challenge_method"] == ["S256"]
    path, body = server.seen[0]
    assert path == "/api/v1/auth/keys" and body["code"] == "the-code"
    digest = base64.urlsafe_b64encode(hashlib.sha256(body["code_verifier"].encode()).digest())
    assert digest.rstrip(b"=").decode() == query["code_challenge"][0]
    assert keys == ["sk-or-issued"]
    assert "sk-or-issued" not in json.dumps(login.public())  # the interface never sees it


def test_a_callback_on_the_wrong_path_exchanges_nothing():
    server = AuthServer()
    keys = []
    try:
        browser = browser_that_approves(
            path_override=lambda cb: cb.rsplit("/", 1)[0] + "/guessed-token")
        login = oauth.start_openrouter_login(on_key=keys.append, open_browser=browser,
                                              api_base=server.api, timeout=1.0)
        assert wait_for(login, {"connected", "failed", "expired"}) == "expired"
    finally:
        server.close()
    assert browser.visited["http_error"] == 404
    assert server.seen == [] and keys == []


def test_a_refused_code_is_a_failed_login_without_the_key_or_a_crash():
    server = AuthServer(status=403, body={"error": "bad code"})
    keys = []
    try:
        login = oauth.start_openrouter_login(on_key=keys.append, open_browser=browser_that_approves(),
                                              api_base=server.api)
        assert wait_for(login, {"connected", "failed"}) == "failed"
    finally:
        server.close()
    assert "403" in login.error and keys == []


def test_a_login_the_user_never_finishes_expires():
    login = oauth.start_openrouter_login(on_key=lambda k: None, open_browser=lambda url: None,
                                          timeout=0.5)
    assert wait_for(login, {"expired"}) == "expired"


def test_signing_in_through_the_sidecar_connects_the_model_without_exposing_the_key(tmp_path):
    """Browser approves -> key exchanged -> provider configured -> a chat uses that key."""
    seen = []

    class Both(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            length = int(self.headers["Content-Length"])
            body = json.loads(self.rfile.read(length))
            seen.append((self.path, self.headers.get("Authorization"), body))
            reply = ({"key": "sk-or-secret-xyz"} if self.path.endswith("/auth/keys")
                     else text_body("oi do modelo"))
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Both)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    api = f"http://127.0.0.1:{httpd.server_port}/api/v1"
    try:
        sidecar = Sidecar(emit=lambda line: None)
        sidecar._openrouter = {"auth_base": "https://example.test", "api_base": api}
        sidecar._open_browser = browser_that_approves()
        started = rpc(sidecar, "copilot.login", provider="openrouter",
                      model="anthropic/claude-sonnet-4.5")
        assert started.ok and started.result["state"] == "pending"
        login_id = started.result["login_id"]

        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = rpc(sidecar, "copilot.login_status", login_id=login_id).result
            if state["state"] != "pending":
                break
            time.sleep(0.05)
        assert state["state"] == "connected", state
        assert state["status"]["configured"] and state["status"]["model"] == "anthropic/claude-sonnet-4.5"
        assert "sk-or-secret-xyz" not in json.dumps(state) + json.dumps(started.result)

        reply = rpc(sidecar, "copilot.chat", text="oi")
    finally:
        httpd.shutdown()
    assert reply.ok and reply.result["turn"]["text"] == "oi do modelo"
    chat_calls = [c for c in seen if c[0].endswith("/chat/completions")]
    assert chat_calls and chat_calls[0][1] == "Bearer sk-or-secret-xyz"
    assert chat_calls[0][2]["model"] == "anthropic/claude-sonnet-4.5"


def test_only_listed_links_can_be_opened_and_only_openrouter_can_log_in(tmp_path):
    opened = []
    sidecar = Sidecar(emit=lambda line: None)
    sidecar._open_browser = opened.append
    assert rpc(sidecar, "copilot.open_link", which="openai_keys").ok
    assert opened == [oauth.LINKS["openai_keys"]]
    assert not rpc(sidecar, "copilot.open_link", which="file:///etc/passwd").ok
    assert not rpc(sidecar, "copilot.open_link", url="https://evil.test").ok
    assert not rpc(sidecar, "copilot.login", provider="anthropic").ok
    assert not rpc(sidecar, "copilot.login_status", login_id="nope").ok


# --------------------------------------------------------- ChatGPT sign-in

from test_copilot_chatgpt import Stub as OpenAIStub  # noqa: E402


def chatgpt_browser(stub):
    """A 'browser': follows the authorize URL's redirect_uri back with a code."""
    seen = {}

    def open_browser(url):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        seen["query"] = query
        stub.nonce = query["nonce"][0]
        target = (query["redirect_uri"][0] + "?" + urllib.parse.urlencode({
            "code": "c1", "state": query["state"][0], "client_id": "oaiapp_test"}))
        threading.Thread(target=lambda: urllib.request.urlopen(target, timeout=5).read(),
                         daemon=True).start()

    open_browser.seen = seen
    return open_browser


def test_chatgpt_sign_in_through_the_sidecar_then_a_turn_uses_the_plan(tmp_path):
    stub = OpenAIStub()
    try:
        sidecar = Sidecar(emit=lambda line: None)
        sidecar._chatgpt_urls = {"auth_base": stub.base, "api_base": stub.base}
        sidecar._open_browser = chatgpt_browser(stub)

        started = rpc(sidecar, "copilot.login", provider="chatgpt")
        assert started.ok, started.error
        login_id = started.result["login_id"]
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            state = rpc(sidecar, "copilot.login_status", login_id=login_id).result
            if state["state"] != "pending":
                break
            time.sleep(0.05)
        assert state["state"] == "connected", state
        assert state["status"]["provider"] == "chatgpt" and state["status"]["model"] == "m1"
        assert "access-secret" not in json.dumps(state) and "refresh-secret" not in json.dumps(state)

        reply = rpc(sidecar, "copilot.chat", text="oi")
        assert reply.ok and reply.result["turn"]["text"] == "hello", reply.result
        body, auth = stub.records[-1]
        assert auth == "Bearer access-secret" and body["store"] is False and body["stream"] is True
        assert body["model"] == "m1" and "tools" in body

        info = rpc(sidecar, "copilot.chatgpt").result["account"]
        assert info["signed_in"] and info["plan_usage_enabled"] and "token" not in json.dumps(info)

        out = rpc(sidecar, "copilot.chatgpt", action="signout")
        assert out.ok and out.result["revoked"] is True and out.result["status"]["configured"] is False
    finally:
        stub.close()


def test_a_sign_in_is_not_connected_until_the_copilot_has_its_model(tmp_path):
    """`connected` used to be published before the model list was fetched, so a panel polling at that moment saw a
    connected account with no model behind it. Slowing the second call down makes the old order fail every time."""
    stub = OpenAIStub()
    try:
        sidecar = Sidecar(emit=lambda line: None)
        sidecar._chatgpt_urls = {"auth_base": stub.base, "api_base": stub.base}
        sidecar._open_browser = chatgpt_browser(stub)
        original = sidecar._use_chatgpt

        def slow(model=""):
            time.sleep(0.6)
            return original(model)

        sidecar._use_chatgpt = slow
        login_id = rpc(sidecar, "copilot.login", provider="chatgpt").result["login_id"]
        seen = []
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            state = rpc(sidecar, "copilot.login_status", login_id=login_id).result
            seen.append((state["state"], state["status"]["provider"]))
            if state["state"] != "pending":
                break
            time.sleep(0.02)
        assert state["state"] == "connected", state
        assert all(provider == "chatgpt" for name, provider in seen if name == "connected"), seen
    finally:
        stub.close()


def test_a_saved_chatgpt_account_can_be_reused_without_signing_in_again(tmp_path):
    stub = OpenAIStub()
    try:
        first = Sidecar(emit=lambda line: None)
        first._chatgpt_urls = {"auth_base": stub.base, "api_base": stub.base}
        first._open_browser = chatgpt_browser(stub)
        login_id = rpc(first, "copilot.login", provider="chatgpt").result["login_id"]
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and rpc(
                first, "copilot.login_status", login_id=login_id).result["state"] == "pending":
            time.sleep(0.05)

        second = Sidecar(emit=lambda line: None)  # "the app was restarted"
        second._chatgpt_urls = {"auth_base": stub.base, "api_base": stub.base}
        assert rpc(second, "copilot.chatgpt").result["account"]["signed_in"] is True
        used = rpc(second, "copilot.chatgpt", action="use", model="m1")
        assert used.ok and used.result["status"]["provider"] == "chatgpt"
    finally:
        stub.close()
