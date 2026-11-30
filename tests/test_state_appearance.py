"""`failed` and `blocked` must be distinguishable on screen, measured.

The precedent is on the record in `test_viewer_contract`: `.follow-mode.active`
set `background: var(--accent)` with `--accent` undefined, which resolves to
nothing. The DOM said `class="active"`, every static check passed, and the
button was white on white for two slices. Only looking at the rendered pixels
found it.

So this file does not assert that `.step-failed` exists in the stylesheet — that
is asserted next to the contract, in `test_session`, and it is the weaker claim.
This asks a browser for the *computed* styles of a rendered `failed` panel and a
rendered `blocked` one and requires them to actually differ, in a channel a
person can perceive.

Skipped when no browser is present. A skip is honest; a static substitute
pretending to be this check is not.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PREVIEW = ROOT / "desktop" / "dist-preview" / "preview.html"


def chrome() -> str | None:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


@pytest.fixture(scope="module")
def preview_server(tmp_path_factory):
    """Serve the built preview, and the measuring harness, from one origin.

    Two things had to be true and neither is the obvious default.

    Not `file://`: a module script has origin `null` there, so the bundle never
    executes and the page renders an empty `<div id="root">`. Every query below
    would then report "the element is absent" — a *styling* failure — for what
    is a loading failure.

    And the harness page has to be served from the same origin as the frame it
    measures, or `contentDocument` is null and the measurement is of nothing.
    Both live in one directory, served over one port.
    """
    import functools
    import http.server
    import threading

    if not PREVIEW.is_file():
        pytest.skip(
            f"{PREVIEW} is not built — run, in desktop/: "
            "npx vite build --config vite.preview.config.ts"
        )

    root = tmp_path_factory.mktemp("preview-server")
    shutil.copytree(PREVIEW.parent, root / "app")

    handler = functools.partial(
        http.server.SimpleHTTPRequestHandler, directory=str(root)
    )
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", root
    finally:
        server.shutdown()
        server.server_close()


def measure(tmp_path: Path, script: str, server) -> dict:
    """Load the built preview and run `script`, returning its JSON verdict."""
    browser = chrome()
    if browser is None:
        pytest.skip("no headless browser available")

    base, root = server
    name = f"harness-{abs(hash(script)) % (10**8):08d}.html"
    (root / name).write_text(
        textwrap.dedent(f"""
        <!doctype html><meta charset="utf-8"><body style="margin:0">
        <div id="verdict">pending</div>
        <iframe id="f" src="app/preview.html" width="1280" height="1400"></iframe>
        <script>
          document.getElementById('f').addEventListener('load', () => {{
            setTimeout(() => {{
              let out;
              try {{
                const probe = document.getElementById('f')
                  .contentDocument.getElementById('root');
                if (!probe || probe.children.length === 0) {{
                  out = {{ error: 'the preview rendered nothing' }};
                }} else {{
                  out = (function () {{ {script} }})();
                }}
              }} catch (e) {{ out = {{ error: String(e) }}; }}
              document.getElementById('verdict').textContent = JSON.stringify(out);
            }}, 900);
          }});
        </script></body>
        """).strip()
    )

    result = subprocess.run(
        [
            browser, "--headless", "--disable-gpu", "--no-sandbox",
            "--virtual-time-budget=6000", "--dump-dom", f"{base}/{name}",
        ],
        capture_output=True, text=True, timeout=240,
    )
    dom = result.stdout
    assert 'id="verdict"' in dom, dom[:600]
    raw = dom.split('id="verdict">')[1].split("<")[0]
    assert raw != "pending", "the preview never loaded"
    verdict = json.loads(raw.replace("&quot;", '"').replace("&amp;", "&"))
    assert "error" not in verdict, verdict["error"]
    return verdict


BADGE_SCRIPT = """
  const doc = document.getElementById('f').contentDocument;
  const win = document.getElementById('f').contentWindow;
  const read = (cls) => {
    const node = doc.querySelector('.badge-' + cls);
    if (!node) return null;
    const s = win.getComputedStyle(node);
    const r = node.getBoundingClientRect();
    return {
      background: s.backgroundColor, color: s.color,
      text: node.textContent.trim(),
      width: r.width, height: r.height,
    };
  };
  return {
    failed: read('failed'), blocked: read('blocked'),
    passed: read('passed'), warning: read('warning'),
  };
"""


@pytest.mark.slow
def test_failed_is_rendered_and_is_not_the_blocked_colour(tmp_path, preview_server):
    v = measure(tmp_path, BADGE_SCRIPT, preview_server)

    assert v["failed"], "no `failed` badge was rendered in the preview at all"
    assert v["blocked"], "no `blocked` badge to compare against"

    transparent = ("transparent", "rgba(0, 0, 0, 0)", "")
    assert v["failed"]["background"] not in transparent, (
        f"the failed badge has background {v['failed']['background']!r} — an "
        "undefined variable resolves to nothing and the badge disappears"
    )
    assert v["failed"]["width"] > 10 and v["failed"]["height"] > 5, (
        f"the failed badge has no bounding box: {v['failed']}"
    )

    assert v["failed"]["background"] != v["blocked"]["background"], (
        "failed and blocked render the same background; at a glance they are "
        "one category, and they are two different claims"
    )
    assert v["failed"]["color"] != v["blocked"]["color"], (
        "failed and blocked render the same foreground"
    )
    # And distinct from every other state, not merely from blocked.
    backgrounds = [
        v[state]["background"] for state in ("failed", "blocked", "passed", "warning")
    ]
    assert len(set(backgrounds)) == 4, f"states share a colour: {backgrounds}"


@pytest.mark.slow
def test_failed_and_blocked_say_different_words(tmp_path, preview_server):
    """Colour alone is not enough: about 1 in 12 men cannot rely on hue."""
    v = measure(tmp_path, BADGE_SCRIPT, preview_server)
    assert "Failed" in v["failed"]["text"]
    assert "Blocked" in v["blocked"]["text"]
    assert v["failed"]["text"] != v["blocked"]["text"]


@pytest.mark.slow
def test_a_failed_run_shows_why_above_the_facts(tmp_path, preview_server):
    """A failure is not a finding among others; nothing was concluded."""
    v = measure(tmp_path, """
      const doc = document.getElementById('f').contentDocument;
      const win = document.getElementById('f').contentWindow;
      const node = doc.querySelector('[data-testid="failure-reason"]');
      if (!node) return { present: false };
      const s = win.getComputedStyle(node);
      const r = node.getBoundingClientRect();
      const facts = node.parentElement.querySelector('.facts');
      return {
        present: true,
        text: node.textContent.trim(),
        background: s.backgroundColor,
        borderLeft: s.borderLeftWidth,
        width: r.width, height: r.height,
        aboveTheFacts: facts ? r.top < facts.getBoundingClientRect().top : null,
      };
    """, preview_server)

    assert v["present"], "a failed run explains nothing"
    assert "PermissionError" in v["text"]
    assert v["width"] > 50 and v["height"] > 10
    assert v["background"] not in ("transparent", "rgba(0, 0, 0, 0)", "")
    assert v["borderLeft"] != "0px", "the left rule is the non-colour channel"
    assert v["aboveTheFacts"] is True


@pytest.mark.slow
def test_a_step_in_the_strip_is_distinguishable_too(tmp_path, preview_server):
    """The strip is where a user looks first, and it is only a glyph wide."""
    v = measure(tmp_path, """
      const doc = document.getElementById('f').contentDocument;
      const win = document.getElementById('f').contentWindow;
      const read = (cls) => {
        const node = doc.querySelector('.step-' + cls);
        if (!node) return null;
        const s = win.getComputedStyle(node);
        return {
          background: s.backgroundColor,
          glyph: node.querySelector('.step-glyph')?.textContent ?? '',
          glyphColor: win.getComputedStyle(
            node.querySelector('.step-glyph')).color,
          boxShadow: s.boxShadow,
        };
      };
      return { failed: read('failed'), blocked: read('blocked') };
    """, preview_server)

    assert v["failed"] and v["blocked"]
    assert v["failed"]["background"] != v["blocked"]["background"]
    assert v["failed"]["glyphColor"] != v["blocked"]["glyphColor"]
    assert v["failed"]["glyph"] != v["blocked"]["glyph"], "same glyph, both states"
    # The left rule: a third channel, so hue is not load-bearing on its own.
    assert v["failed"]["boxShadow"] not in ("none", ""), (
        "failed has no non-colour marker in the strip"
    )


@pytest.mark.slow
def test_an_unverified_pass_says_so(tmp_path, preview_server):
    """A `passed` from before the contract existed is a weaker claim."""
    v = measure(tmp_path, """
      const doc = document.getElementById('f').contentDocument;
      const win = document.getElementById('f').contentWindow;
      const node = doc.querySelector('[data-testid="unverified-note"]');
      if (!node) return { present: false };
      const r = node.getBoundingClientRect();
      return {
        present: true, text: node.textContent.trim(),
        width: r.width, height: r.height,
        background: win.getComputedStyle(node).backgroundColor,
      };
    """, preview_server)
    assert v["present"], "an unverified pass looks identical to a verified one"
    assert "predates the artifact contract" in v["text"]
    assert v["width"] > 50 and v["height"] > 10


@pytest.mark.slow
def test_the_contract_verdict_is_shown_per_kind(tmp_path, preview_server):
    """Which artifacts came back verified, and which did not."""
    v = measure(tmp_path, """
      const doc = document.getElementById('f').contentDocument;
      const win = document.getElementById('f').contentWindow;
      const lists = [...doc.querySelectorAll('[data-testid="contract-kinds"]')];
      const satisfied = lists.find((l) => !l.querySelector('.missing'));
      const unsatisfied = lists.find((l) => l.querySelector('.missing'));
      const swatch = (l, sel) => {
        const n = l?.querySelector(sel);
        return n ? win.getComputedStyle(n).backgroundColor : null;
      };
      return {
        lists: lists.length,
        prepareKinds: [...(doc.querySelector(
          '[data-testid="contract-prepared_structure"]')?.parentElement
          ?.children ?? [])].map((n) => n.textContent),
        okColour: swatch(satisfied, 'li'),
        missingColour: swatch(unsatisfied, 'li.missing'),
      };
    """, preview_server)

    assert v["lists"] >= 2
    assert set(v["prepareKinds"]) == {
        "prepared_structure", "preparation_mapping",
        "applied_operations", "preparation_provenance",
    }
    assert v["okColour"] and v["missingColour"]
    assert v["okColour"] != v["missingColour"], (
        "verified and missing artifact kinds render identically"
    )


@pytest.mark.slow
def test_every_css_variable_the_preview_uses_resolves(tmp_path, preview_server):
    """The exact failure mode `--accent` was. Asked of the document, not the file."""
    v = measure(tmp_path, """
      const doc = document.getElementById('f').contentDocument;
      const win = document.getElementById('f').contentWindow;
      const root = win.getComputedStyle(doc.documentElement);
      const css = [...doc.styleSheets].flatMap((sheet) => {
        try { return [...sheet.cssRules].map((r) => r.cssText); }
        catch { return []; }
      }).join('\\n');
      const used = new Set(
        [...css.matchAll(/var\\((--[a-z-]+)\\)/g)].map((m) => m[1]));
      return {
        unresolved: [...used].filter(
          (name) => root.getPropertyValue(name).trim() === ''),
      };
    """, preview_server)
    assert v["unresolved"] == [], f"unresolved CSS variables: {v['unresolved']}"
