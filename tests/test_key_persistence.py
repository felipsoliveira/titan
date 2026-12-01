"""Remembering the model key in the operating system's keychain.

The rule that decides everything here: a key is saved **only when the user asks for it** (`remember`), it lives **only in the
keychain** (never in a file TITAN writes, never in a reply, never in the audit log), and anything wrong with the keychain
degrades to "not remembered" rather than to an error or a plaintext file. These tests use an in-memory keychain, so they
never touch the real one.
"""
from __future__ import annotations

import json

import keyring
import pytest
from keyring.backend import KeyringBackend
from keyring.errors import KeyringError

from titan.copilot import keystore
from titan.session.protocol import Request
from titan.session.sidecar import Sidecar

SECRET = "sk-test-0123456789-not-a-real-key"


class MemoryKeyring(KeyringBackend):
    priority = 1

    def __init__(self):
        self.items: dict[tuple[str, str], str] = {}

    def set_password(self, service, username, password):
        self.items[(service, username)] = password

    def get_password(self, service, username):
        return self.items.get((service, username))

    def delete_password(self, service, username):
        if (service, username) not in self.items:
            raise keyring.errors.PasswordDeleteError("not there")
        del self.items[(service, username)]


class BrokenKeyring(KeyringBackend):
    priority = 1

    def set_password(self, service, username, password):
        raise KeyringError("the keychain is locked")

    def get_password(self, service, username):
        raise KeyringError("the keychain is locked")

    def delete_password(self, service, username):
        raise KeyringError("the keychain is locked")


@pytest.fixture
def chain(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TITAN_LLM_API_KEY", raising=False)
    backend = MemoryKeyring()
    previous = keyring.get_keyring()
    keyring.set_keyring(backend)
    keystore.reset_cache()
    yield backend
    keyring.set_keyring(previous)
    keystore.reset_cache()


def rpc(sidecar, method, **params):
    import asyncio

    return asyncio.run(sidecar.handle(Request(id="x", method=method, params=params)))


def configure(sidecar, **extra):
    return rpc(sidecar, "copilot.configure", provider="openai", model="gpt-test", api_key=SECRET,
               base_url="http://127.0.0.1:9", **extra)


# ------------------------------------------------------------------------------ the store


def test_a_key_round_trips_and_is_gone_after_forget(chain):
    assert keystore.available()
    assert keystore.save("openai", SECRET) is True
    assert keystore.load("openai") == SECRET
    keystore.forget("openai")
    assert keystore.load("openai") == ""


def test_keys_are_kept_per_provider(chain):
    keystore.save("openai", "a" * 12)
    keystore.save("anthropic", "b" * 12)
    assert keystore.load("openai") == "a" * 12 and keystore.load("anthropic") == "b" * 12


def test_a_broken_keychain_is_unavailable_not_an_exception():
    previous = keyring.get_keyring()
    keyring.set_keyring(BrokenKeyring())
    keystore.reset_cache()
    try:
        assert keystore.save("openai", SECRET) is False
        assert keystore.load("openai") == ""
        keystore.forget("openai")  # must not raise
    finally:
        keyring.set_keyring(previous)
        keystore.reset_cache()


# ------------------------------------------------------------------- through the sidecar


def test_nothing_is_saved_unless_asked(chain, tmp_path):
    sidecar = Sidecar(emit=lambda line: None)
    result = configure(sidecar).result
    assert result["configured"] is True and result["remembered"] is False
    assert chain.items == {}
    assert not (tmp_path / "home" / "copilot" / "connection.json").exists()
    assert rpc(Sidecar(emit=lambda line: None), "copilot.status").result["configured"] is False


def test_remembering_stores_the_key_in_the_keychain_and_only_there(chain, tmp_path):
    sidecar = Sidecar(emit=lambda line: None)
    reply = configure(sidecar, remember=True)
    assert reply.ok and reply.result["remembered"] is True
    assert list(chain.items.values()) == [SECRET]
    # nothing TITAN wrote, and nothing it said, contains the key
    for path in (tmp_path / "home").rglob("*"):
        if path.is_file():
            assert SECRET not in path.read_bytes().decode("latin-1"), path
    assert SECRET not in json.dumps(reply.result)
    assert SECRET not in json.dumps(rpc(sidecar, "copilot.status").result)
    connection = json.loads((tmp_path / "home" / "copilot" / "connection.json").read_text())
    assert connection == {"provider": "openai", "model": "gpt-test", "base_url": "http://127.0.0.1:9"}


def test_a_restarted_app_is_connected_again_without_asking(chain):
    configure(Sidecar(emit=lambda line: None), remember=True)
    restarted = Sidecar(emit=lambda line: None)
    status = rpc(restarted, "copilot.status").result
    assert status["configured"] is True and status["remembered"] is True
    assert status["provider"] == "openai-compatible" and status["model"] == "gpt-test"
    assert restarted._copilot_instance().provider._key == SECRET
    assert SECRET not in json.dumps(status)


def test_disconnect_forgets_the_saved_key_too(chain, tmp_path):
    sidecar = Sidecar(emit=lambda line: None)
    configure(sidecar, remember=True)
    after = rpc(sidecar, "copilot.disconnect").result
    assert after["configured"] is False and after["remembered"] is False
    assert chain.items == {} and not (tmp_path / "home" / "copilot" / "connection.json").exists()
    assert rpc(Sidecar(emit=lambda line: None), "copilot.status").result["configured"] is False


def test_configuring_again_without_remember_replaces_what_was_remembered(chain):
    sidecar = Sidecar(emit=lambda line: None)
    configure(sidecar, remember=True)
    configure(sidecar)                              # same session, this time "just this once"
    assert chain.items == {}
    assert rpc(Sidecar(emit=lambda line: None), "copilot.status").result["configured"] is False


def test_a_missing_key_in_the_keychain_means_not_connected_not_an_error(chain):
    configure(Sidecar(emit=lambda line: None), remember=True)
    chain.items.clear()                             # the user deleted it in their keychain app
    status = rpc(Sidecar(emit=lambda line: None), "copilot.status")
    assert status.ok and status.result["configured"] is False


def test_with_no_usable_keychain_it_still_connects_for_the_session_and_says_so(tmp_path, monkeypatch):
    monkeypatch.setenv("TITAN_HOME", str(tmp_path / "home"))
    previous = keyring.get_keyring()
    keyring.set_keyring(BrokenKeyring())
    keystore.reset_cache()
    try:
        reply = configure(Sidecar(emit=lambda line: None), remember=True)
        assert reply.ok and reply.result["configured"] is True
        assert reply.result["remembered"] is False
        assert "keychain" in reply.result["remember_note"].lower()
        assert not (tmp_path / "home" / "copilot" / "connection.json").exists(), "no half-saved connection"
    finally:
        keyring.set_keyring(previous)
        keystore.reset_cache()


def test_status_says_whether_a_keychain_exists_so_the_checkbox_can_be_honest(chain):
    assert rpc(Sidecar(emit=lambda line: None), "copilot.status").result["keychain"] is True
    previous = keyring.get_keyring()
    keyring.set_keyring(BrokenKeyring())
    keystore.reset_cache()
    try:
        assert rpc(Sidecar(emit=lambda line: None), "copilot.status").result["keychain"] is False
    finally:
        keyring.set_keyring(previous)
        keystore.reset_cache()


def test_the_environment_key_is_not_written_anywhere(chain, monkeypatch):
    monkeypatch.setenv("TITAN_LLM_API_KEY", SECRET)
    sidecar = Sidecar(emit=lambda line: None)
    rpc(sidecar, "copilot.configure", provider="openai", model="m", base_url="http://127.0.0.1:9", remember=True)
    assert chain.items == {}, "a key that came from the environment stays in the environment"


# --------------------------------------------------------------------------- the interface


def test_the_connect_form_has_a_remember_choice_that_is_off_by_default():
    from pathlib import Path

    panel = (Path(__file__).resolve().parents[1] / "desktop" / "src" / "components" / "CopilotPanel.tsx").read_text(encoding="utf-8")
    assert 'data-testid="knot-remember"' in panel
    assert "const [remember, setRemember] = useState(false);" in panel
    assert "remember" in (Path(__file__).resolve().parents[1] / "desktop" / "src" / "lib" / "copilot.ts").read_text(encoding="utf-8")
