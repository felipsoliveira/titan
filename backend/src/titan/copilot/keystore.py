"""The model key, kept in the operating system's keychain when the user asks for that, and nowhere else.

* A key is saved only on request (`remember`), by `keystore.save`, and read back only by `keystore.load`.
* The keychain holds the key. The one file TITAN writes (`connection.json`) holds the provider, the model and the base
  URL, which are not secrets, so that a restart knows *what* to reconnect to.
* Anything wrong with the keychain (no service running, a locked collection, a missing package) is an answer, not an
  exception: `save` returns False, `load` returns "", `forget` does nothing. The caller then says "not remembered" and
  carries on with the key in memory for the session. There is deliberately no plaintext fallback.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from titan import legacy

SERVICE = "titan-knot"
_PROBE = "__availability__"
_available: bool | None = None


def _keyring():
    try:
        import keyring  # noqa: PLC0415 - optional dependency
        return keyring
    except Exception:  # noqa: BLE001 - a missing package is "no keychain"
        return None


def available(*, refresh: bool = False) -> bool:
    """Whether a real keychain answers. Cached, because the answer does not change while the app runs."""
    global _available
    if _available is not None and not refresh:
        return _available
    module = _keyring()
    ok = False
    if module is not None:
        try:
            name = type(module.get_keyring()).__module__
            if not name.startswith(("keyring.backends.fail", "keyring.backends.null")):
                module.get_password(SERVICE, _PROBE)
                ok = True
        except Exception:  # noqa: BLE001
            ok = False
    _available = ok
    return ok


def reset_cache() -> None:
    """For tests that swap the keychain underneath."""
    global _available
    _available = None


def save(provider: str, key: str) -> bool:
    module = _keyring()
    if module is None or not key or not available(refresh=True):
        return False
    try:
        module.set_password(SERVICE, provider, key)
        return module.get_password(SERVICE, provider) == key       # read back: success is earned
    except Exception:  # noqa: BLE001
        return False


def load(provider: str) -> str:
    module = _keyring()
    if module is None:
        return ""
    try:
        return module.get_password(SERVICE, provider) or ""
    except Exception:  # noqa: BLE001
        return ""


def forget(provider: str) -> None:
    module = _keyring()
    if module is None:
        return
    try:
        module.delete_password(SERVICE, provider)
    except Exception:  # noqa: BLE001 - nothing there, or a keychain that will not say
        pass


# -------------------------------------------------------------------- what to reconnect to


def _connection_path() -> Path:
    return legacy.home() / "copilot" / "connection.json"


def write_connection(provider: str, model: str, base_url: str) -> None:
    path = _connection_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"provider": provider, "model": model, "base_url": base_url}), encoding="utf-8")


def read_connection() -> dict[str, Any] | None:
    try:
        data = json.loads(_connection_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("provider"):
        return None
    return {"provider": str(data["provider"]), "model": str(data.get("model", "")),
            "base_url": str(data.get("base_url", ""))}


def clear_connection() -> None:
    try:
        _connection_path().unlink()
    except OSError:
        pass
