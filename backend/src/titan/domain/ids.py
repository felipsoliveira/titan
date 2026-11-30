"""Identifier and hashing helpers.

Identifiers are content- or sequence-based rather than random where possible, so
that rebuilding an unchanged project produces the same manifest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def stable_hash(payload: Any) -> str:
    """Hash a JSON-serialisable payload with key order normalised."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode()).hexdigest()


def short(digest: str, length: int = 12) -> str:
    return digest[:length]


def sequential_id(prefix: str, index: int, width: int = 4) -> str:
    """Human-readable revision id, e.g. `build-0004`."""
    return f"{prefix}-{index:0{width}d}"
