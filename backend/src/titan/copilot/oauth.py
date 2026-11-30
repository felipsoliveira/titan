"""One-click sign-in for the copilot: OpenRouter's OAuth PKCE flow.

What this is for. Most people do not want to create an API key by hand. OpenRouter
offers the one sign-in that an app like this one is allowed to use: the user
approves TITAN in their browser, OpenRouter issues an API key that belongs to
that user (they pay per token, can cap and revoke it), and a single account
reaches Claude, GPT, Gemini, Llama and others. See
https://openrouter.ai/docs/guides/overview/auth/oauth.

What this is *not*. It is not "log in with my Claude subscription": Anthropic's
terms do not allow third-party apps to use Claude.ai/Pro/Max sign-in or its
tokens, so that route is deliberately absent. It is not "log in with my ChatGPT
plan" either — OpenAI has a separate, documented flow for that and it is not
this one.

How it works, and what is protected.

- The browser is sent to `…/auth?callback_url=…&code_challenge=…&code_challenge_method=S256`.
  The PKCE verifier never leaves this process until the code is exchanged, so a
  code intercepted on the way back is useless without it.
- The callback is a one-shot HTTP listener on `127.0.0.1`, on a random port,
  whose path contains a random token. A request to any other path is refused
  and exchanges nothing, so another page in the browser cannot feed the app a
  code of its own (the login-CSRF case).
- The listener serves one valid request and closes; it also closes on timeout.
- The issued key is handed to the caller in memory. It is never written to disk
  here, never logged, and not part of any status the interface can read.
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Callable

OPENROUTER_AUTH = "https://openrouter.ai"
OPENROUTER_API = "https://openrouter.ai/api/v1"
LOGIN_TIMEOUT_S = 300

#: The only addresses the interface may ask the backend to open. A fixed list,
#: not a parameter: "open this URL" would be a way for a compromised page to
#: launch anything the desktop knows how to open.
LINKS = {
    "openrouter": "https://openrouter.ai/keys",
    "openai_keys": "https://platform.openai.com/api-keys",
    "anthropic_keys": "https://platform.claude.com/settings/keys",
}

_PAGE = """<!doctype html><meta charset="utf-8"><title>TITAN</title>
<body style="font:16px system-ui;margin:12vh auto;max-width:28em;text-align:center">
<h2>{title}</h2><p>{body}</p></body>"""


def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def pkce_pair() -> tuple[str, str]:
    """`(verifier, challenge)` with the S256 method (RFC 7636)."""
    verifier = _b64url(secrets.token_bytes(32))
    return verifier, _b64url(hashlib.sha256(verifier.encode()).digest())


@dataclass
class Login:
    """One sign-in attempt. `state` moves pending → connected | failed | expired | cancelled."""

    id: str
    url: str
    state: str = "pending"
    error: str = ""
    #: The issued key. Read once by the owner with `take_key`, then forgotten.
    _key: str = ""

    def take_key(self) -> str:
        key, self._key = self._key, ""
        return key

    def public(self) -> dict[str, str]:
        return {"login_id": self.id, "state": self.state, "error": self.error, "url": self.url}


def start_openrouter_login(
    *,
    on_key: Callable[[str], None],
    open_browser: Callable[[str], object] = webbrowser.open,
    auth_base: str = OPENROUTER_AUTH,
    api_base: str = OPENROUTER_API,
    timeout: float = LOGIN_TIMEOUT_S,
    key_label: str = "TITAN",
) -> Login:
    """Open the browser and return at once; `on_key` receives the key when it arrives.

    Raises nothing for a failed sign-in: the outcome is on the returned `Login`,
    which the interface polls.
    """
    verifier, challenge = pkce_pair()
    token = secrets.token_urlsafe(16)
    path = f"/callback/{token}"
    outcome: dict[str, str] = {}
    done = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path != path:
                self._reply(404, "Not found", "This address is not the sign-in callback.")
                return
            query = urllib.parse.parse_qs(parsed.query)
            code = (query.get("code") or [""])[0]
            if not code:
                outcome["error"] = (query.get("error") or ["the sign-in returned no code"])[0]
                self._reply(400, "Sign-in not completed", "You can close this tab and try again.")
            else:
                outcome["code"] = code
                self._reply(200, "TITAN is connected",
                            "You can close this tab and go back to the app.")
            done.set()

        def _reply(self, status: int, title: str, body: str) -> None:
            page = _PAGE.format(title=title, body=body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page)

        def log_message(self, *args):  # the console belongs to the app
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    callback = f"http://127.0.0.1:{server.server_port}{path}"
    url = f"{auth_base}/auth?" + urllib.parse.urlencode({
        "callback_url": callback, "code_challenge": challenge,
        "code_challenge_method": "S256", "key_label": key_label,
    })
    login = Login(id=secrets.token_hex(6), url=url)

    def run() -> None:
        deadline = time.monotonic() + timeout
        server.timeout = 0.25
        try:
            while not done.is_set() and time.monotonic() < deadline and login.state == "pending":
                server.handle_request()
        finally:
            server.server_close()
        if login.state != "pending":
            return
        if not done.is_set():
            login.state, login.error = "expired", "the sign-in was not completed in time"
            return
        if "code" not in outcome:
            login.state, login.error = "failed", outcome.get("error", "no code")
            return
        try:
            key = _exchange(api_base, outcome["code"], verifier)
        except Exception as exc:  # noqa: BLE001 - becomes the login's state
            login.state, login.error = "failed", str(exc)
            return
        on_key(key)
        login.state = "connected"

    threading.Thread(target=run, daemon=True, name="openrouter-login").start()
    try:
        open_browser(url)
    except Exception as exc:  # noqa: BLE001 - the user can still open the URL by hand
        login.error = f"could not open a browser ({exc}); open the link yourself"
    return login


def _exchange(api_base: str, code: str, verifier: str) -> str:
    request = urllib.request.Request(
        f"{api_base}/auth/keys", method="POST",
        data=json.dumps({
            "code": code, "code_verifier": verifier, "code_challenge_method": "S256",
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
            data = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"OpenRouter refused the code (HTTP {exc.code})") from None
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"could not complete the sign-in: {exc}") from None
    key = data.get("key") if isinstance(data, dict) else None
    if not isinstance(key, str) or not key:
        raise RuntimeError("OpenRouter's reply contained no key")
    return key
