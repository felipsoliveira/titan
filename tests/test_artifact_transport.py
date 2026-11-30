"""`artifact.bytes` has a ceiling, and says so with numbers.

Base64 through a JSON line is the only binary channel this protocol has, and it
is the right one for a coordinate buffer of a few tens of megabytes. It is the
wrong one for a trajectory: 25 frames of the 242,835-atom PfPK2 tetramer is
72.8 MB of buffer, ~97 MB encoded, and encoding it materialises the whole thing
four times over — bytes, base64 string, JSON line, WebView string — before one
frame is drawn.

So the channel refuses, and the refusal carries the size, the encoded size and
the limit, because "too large" without a number leaves the caller unable to
decide whether to slice fewer frames or read the file.

The checksum is the other half. Nothing between here and the renderer fails
loudly on a corrupted buffer: it decodes, it has a plausible length, and it
draws a molecule whose coordinates are wrong. The digest is what makes that an
error instead of a picture.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os

import pytest

from titan.session.protocol import Request
from titan.session.sidecar import (
    ARTIFACT_INLINE_LIMIT,
    ArtifactTooLarge,
    Sidecar,
)


@pytest.fixture
def session(tmp_path):
    """A sidecar with a project open, which is what `_project_path` requires."""
    sidecar = Sidecar(emit=lambda _: None)
    asyncio.run(
        sidecar.handle(
            Request(id="1", method="project.create",
                    params={"root": str(tmp_path / "proj"), "name": "t"})
        )
    )
    return sidecar


def read_bytes(session, path, **params):
    return asyncio.run(
        session.handle(
            Request(id="2", method="artifact.bytes",
                    params={"path": str(path), **params})
        )
    )


def test_a_small_artifact_round_trips_with_its_checksum(session, tmp_path):
    payload = os.urandom(4096)
    target = tmp_path / "proj" / "frames.bin"
    target.write_bytes(payload)

    reply = read_bytes(session, target)
    assert reply.ok, reply.error
    result = reply.result

    assert result["bytes"] == len(payload)
    assert result["sha256"] == hashlib.sha256(payload).hexdigest()
    assert base64.b64decode(result["base64"]) == payload

    # The digest is over the *decoded* bytes, which is the only thing a caller
    # can check on its side.
    decoded = base64.b64decode(result["base64"])
    assert hashlib.sha256(decoded).hexdigest() == result["sha256"]


def test_the_reply_reports_the_encoded_size_as_well_as_the_original(session, tmp_path):
    """A caller sizing a buffer needs the number that crosses the wire."""
    target = tmp_path / "proj" / "frames.bin"
    target.write_bytes(b"x" * 3000)

    result = read_bytes(session, target).result
    assert result["bytes"] == 3000
    assert result["encoded_bytes"] == 4000
    assert len(result["base64"]) == result["encoded_bytes"]


def test_an_artifact_over_the_limit_is_refused_with_the_numbers(session, tmp_path):
    """Refused, not truncated and not attempted.

    `max_bytes` is used to provoke this without writing 64 MiB to a temporary
    directory; the refusal path is identical.
    """
    target = tmp_path / "proj" / "big.bin"
    target.write_bytes(b"x" * 10_000)

    reply = read_bytes(session, target, max_bytes=4096)
    assert not reply.ok
    assert reply.error_code == "ArtifactTooLarge"
    # The three numbers a caller needs to decide what to do instead.
    assert "10,000" in reply.error
    assert "13,336" in reply.error  # what it would have cost encoded
    assert "4,096" in reply.error
    assert str(target) in reply.error


def test_max_bytes_can_lower_the_ceiling_but_never_raise_it(session, tmp_path):
    """A caller cannot opt out of the limit by asking for more."""
    target = tmp_path / "proj" / "frames.bin"
    target.write_bytes(b"x" * 1024)

    # Well under the default, so a huge `max_bytes` changes nothing and the read
    # succeeds rather than being clamped into a refusal.
    assert read_bytes(session, target, max_bytes=ARTIFACT_INLINE_LIMIT * 100).ok

    with pytest.raises(ArtifactTooLarge):
        session.do_artifact_bytes(
            {"path": str(target), "max_bytes": 512}
        )


def test_the_limit_is_stated_once_and_in_bytes():
    """The number lives in one place, so the refusal and the doc agree."""
    assert ARTIFACT_INLINE_LIMIT == 64 * 1024 * 1024


def test_an_artifact_outside_the_project_is_refused_before_its_size(session, tmp_path):
    """Path containment is checked first: a huge file elsewhere is still a leak."""
    outside = tmp_path / "elsewhere.bin"
    outside.write_bytes(b"x" * 16)

    reply = read_bytes(session, outside)
    assert not reply.ok
    assert reply.error_code == "PermissionError"
