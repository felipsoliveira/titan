"""The desktop's renderer is a copy of the viewer, and must not drift.

`desktop/public/orbit.html` is what the Tauri window loads. It is a copy of
`viewer/index.html`, which is where the renderer is actually developed. For two
slices the copy was made by hand and was not made: the viewer grew a
`local_environment_changed` emit carrying its neighbour list, and a
`select_atom` that accepts a topology index, and the desktop had neither. The
application answered with the old contract and nothing anywhere reported a
mismatch — the panel simply stayed empty.

The build now copies it (`npm run sync-viewer`, wired into `build`). This test
is the guard for the case where someone edits the copy instead of the source,
or commits a stale one.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "viewer" / "index.html"
COPY = ROOT / "desktop" / "public" / "orbit.html"
#: What `vite build` emits and what the Tauri binary actually embeds. The check
#: above is about the build's *input*; this one is about its output, and only
#: one of them is what the application runs.
BUILT = ROOT / "desktop" / "dist" / "orbit.html"
BINARY = ROOT / "desktop" / "src-tauri" / "target" / "release" / "titan"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_desktop_renderer_is_the_viewer():
    assert SOURCE.is_file(), f"{SOURCE} is missing"
    assert COPY.is_file(), f"{COPY} is missing; run `npm run sync-viewer`"
    assert digest(COPY) == digest(SOURCE), (
        "desktop/public/orbit.html has drifted from viewer/index.html. "
        "The viewer is the source; run `npm run sync-viewer` in desktop/ "
        "rather than editing the copy."
    )


def test_a_built_app_on_this_machine_is_not_stale():
    """The guard above passed for three days while the app ran old code.

    It compares the viewer with the *source* copy, which `npm run sync-viewer`
    keeps in step for free. What the application runs is `dist/orbit.html`,
    embedded into the binary at build time — and that was three days behind:
    every renderer change of that period was present in the repository, present
    in the test suite, green, and absent from the window the user opens.

    Only asserted when the artefacts exist. A checkout that has never been
    built has nothing stale to report; one that has been built is claiming to
    be runnable, and this is what that claim means.
    """
    if not BUILT.is_file():
        return
    assert digest(BUILT) == digest(SOURCE), (
        "desktop/dist/orbit.html is not the current viewer, so the built "
        "application is running an older renderer than this checkout. "
        "Run `npx tauri build --no-bundle` in desktop/ — `npm run build` "
        "refreshes dist but does not re-embed it into the binary."
    )

    if not BINARY.is_file():
        return
    assert BINARY.stat().st_mtime >= BUILT.stat().st_mtime, (
        "the TITAN binary is older than the assets it is supposed to embed, "
        "so launching it shows the previous renderer. Rebuild with "
        "`npx tauri build --no-bundle` in desktop/."
    )


def test_the_copy_is_produced_by_the_build():
    """A guard that is only a test would be a guard nobody runs before shipping."""
    package = (ROOT / "desktop" / "package.json").read_text()
    assert "sync-viewer" in package
    assert '"build": "npm run sync-viewer' in package
