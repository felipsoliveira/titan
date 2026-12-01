"""The way back to the start screen, and what the window shows before React runs.

Static checks on the sources: the behaviour itself was exercised in the real app (see the commit message), these keep the
parts that made it work from being quietly undone.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESKTOP = ROOT / "desktop"


def read(rel: str) -> str:
    return (DESKTOP / rel).read_text(encoding="utf-8")


def test_the_brand_in_the_top_bar_is_a_button_that_goes_to_the_start_screen():
    app = read("src/App.tsx")
    assert re.search(r'<button[^>]*className="brand"[^>]*onClick=\{requestHome\}', app), "the brand must be a real button"
    assert 'data-testid="brand-home"' in app


def test_only_a_temporary_project_asks_before_leaving_and_the_question_is_the_one_the_user_sees():
    app = read("src/App.tsx")
    assert re.search(r"if \(project\?\.temporary\) setConfirmHome\(true\);\s*else void goHome\(false\);", app)
    assert "Deseja salvar seu projeto?" in app
    # "Não salvar" is the only path that discards; "Salvar…" goes home only after a save really happened
    assert "goHome(true)" in app and app.count("goHome(true)") == 1
    assert re.search(r"if \(await saveProject\(\)\) await goHome\(false\)", app)


def test_going_home_resets_everything_that_belongs_to_the_project():
    app = read("src/App.tsx")
    body = app[app.index("const resetToStart"):app.index("const goHome")]
    for needle in ("ws.reset()", "setProject(null)", "setScene(null)", "setTrajectories([])", "setManifest(null)", "setTracking(INITIAL_TRACKING)"):
        assert needle in body, needle


def test_a_new_viewer_iframe_starts_not_ready():
    """Otherwise the first commands after going home and opening again are posted into a document still loading."""
    orbit = read("src/lib/orbit.ts")
    assert "frame !== this.lastFrame" in orbit and "this.ready = false" in orbit


def test_the_close_event_exists_on_both_sides_of_the_protocol():
    assert '"project.closed"' in (ROOT / "backend/src/titan/session/protocol.py").read_text()
    assert '"project.closed"' in read("src/lib/protocol.ts")


def test_the_splash_is_in_the_html_so_it_paints_before_any_script_runs():
    html = read("index.html")
    assert 'id="boot-splash"' in html
    assert html.index('id="boot-splash"') < html.index('src="/src/main.tsx"'), "markup must precede the bundle"
    assert "blur(" not in html and "backdrop-filter" not in html, "nothing blurred: it is composited on the CPU"
    assert "TITAN" in html and "titan-mark.png" in html
    splash = read("src/components/Splash.tsx")
    assert "boot-splash" in splash and "return null" in splash


def test_the_window_opens_in_the_splash_colour_not_white_or_black():
    cfg = json.loads(read("src-tauri/tauri.conf.json"))
    assert cfg["app"]["windows"][0]["backgroundColor"] == "#f8fafc"
    assert "background: #f8fafc" in read("index.html")
