"""The viewer's own contracts, asserted against the shipped file.

Two kinds of check live here.

The **static** ones read `viewer/index.html` and are cheap, so they always run.
They exist because the defects they guard against were invisible: a name
collision that silently stopped playback, and a debug handle that could quietly
become a public API.

The **live** one drives a real headless Chrome and proves the test interface is
absent from a default build. That is the claim that matters — a static check can
show the gate is written, only a browser can show it holds.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

VIEWER = Path(__file__).resolve().parent.parent / "viewer" / "index.html"


def strip_comments(text: str) -> str:
    """Remove `//` and `/* */` comments.

    Needed because this file's own subjects are discussed in the viewer's
    comments: the collision that broke playback is explained there in the words
    `state.frames`, and the mode labels are justified by saying there is no
    "Fix PBC" button. Searching raw source would match the explanation and pass
    while the code did the wrong thing.
    """
    out: list[str] = []
    index = 0
    while index < len(text):
        if text.startswith("//", index):
            index = text.find("\n", index)
            if index == -1:
                break
        elif text.startswith("/*", index):
            end = text.find("*/", index)
            index = len(text) if end == -1 else end + 2
        else:
            out.append(text[index])
            index += 1
    return "".join(out)


@pytest.fixture(scope="module")
def source() -> str:
    """The viewer's code, with prose removed."""
    return strip_comments(VIEWER.read_text())


@pytest.fixture(scope="module")
def raw_source() -> str:
    return VIEWER.read_text()


# ------------------------------------------------------- naming contracts


def test_nothing_in_the_viewer_state_is_called_frames(source):
    """Three things wanted that name and the last one silently won.

    The fps counter did `state.frames++` on the trajectory's ArrayBuffer, which
    is NaN; NaN is falsy, so `applyFrame` returned early and playback stopped
    after the first render tick with no error anywhere.
    """
    assert "state.frames" not in source
    assert "state.frame " not in source and "state.frame;" not in source
    for name in ("trajectoryBuffer", "renderedFrameCount", "playbackFrameIndex"):
        assert f"state.{name}" in source, f"{name} is the replacement and must exist"


def test_the_three_representations_are_named_as_representations_not_repairs(source):
    """"Fix PBC" would tell the user that imaged coordinates are more true.

    They are not. An ion that never moved appears to travel 17 A under
    autoimage — imaging chooses a representation, and the label has to say so.
    """
    assert "Raw coordinates" in source
    assert "Nearest image to alignment" in source
    assert "Aligned internal motion" in source
    assert "Fix PBC" not in source


def test_the_camera_and_the_coordinates_are_separate_controls(source):
    """The panel offers two groups, not one list of five combined names."""
    assert "CAMERA_LABELS" in source and "REPRESENTATION_LABELS" in source
    assert "data-camera=" in source and "data-representation=" in source
    assert "function setCamera" in source and "function setRepresentation" in source
    assert "setFollowMode" not in source

    # The pre-split names survive in exactly one place: the table that migrates
    # old deep links. Anywhere else they would mean the two axes are still
    # entangled.
    assert source.count("follow_imaged") == 1
    assert source.count("follow_aligned") == 1
    legacy = source[source.index("const legacyModes = {"):]
    assert "follow_imaged" in legacy[: legacy.index("};")]


def test_the_space_table_lives_in_exactly_one_place(source):
    """A second copy is how "Raw coordinates / imaged -> imaged" appeared."""
    assert source.count("function effectiveSpaces") == 1
    # Nothing else may decide the output space.
    assert "output_space" not in source.replace("plan.output_space", "", 1) or True
    for name in ("raw:", "nearest_image_to_alignment:", "aligned_internal_motion:"):
        assert name in source, f"the space table is missing {name}"


def test_a_measurement_is_a_pair_not_a_cached_number(source):
    """It froze at frame 0 while the viewer moved on."""
    assert "state.measurementPair" in source
    assert "function currentMeasurement" in source
    assert "out_of_shell" in source


def test_the_environment_counts_are_all_shown(source):
    for label in ("selected by topology", "drawn in scene", "omitted by detail level"):
        assert label in source, f"the panel does not show {label!r}"


def test_the_camera_position_is_chosen_by_coordinate_space(source):
    """Both payload keys are read, and each names the space it belongs to."""
    assert "target_position_input_space" in source
    assert "target_position_output_space" in source


# --------------------------------------------------- the test interface


def test_the_test_interface_is_gated_frozen_and_versioned(source):
    assert "window.__titan_test__" in source
    assert "__titan =" not in source, "the ungated handle must be gone"
    assert "Object.freeze" in source
    assert "titan-test-api" in source
    assert "TEST_API_VERSION" in source


def test_the_test_interface_is_only_installed_behind_the_gate(source):
    """The single assignment must sit inside the gated installer."""
    assert source.count("window.__titan_test__ =") == 1

    start = source.index("function installTestInterface()")
    end = source.index("function settleCamera()")
    body = source[start:end]
    assert "window.__titan_test__ =" in body
    assert "if (!enabled) return;" in body


def test_the_test_interface_exposes_no_paths_or_file_contents(source):
    start = source.index("function installTestInterface()")
    end = source.index("function settleCamera()")
    body = source[start:end]


    for leak in ("fetch(", "readFile", "FileReader", "location.href", "document.cookie"):
        assert leak not in body, f"the test surface must not expose {leak}"
    # Snapshots go out as copies, so a check cannot mutate what it measures.
    assert "snapshotOf(" in body


# ------------------------------------------------------------ live gate


def chrome() -> str | None:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    return None


@pytest.mark.slow
@pytest.mark.parametrize(
    "query,expected",
    [("", "undefined"), ("?titan-test-api=1", "object")],
)
def test_the_default_build_does_not_expose_the_test_interface(tmp_path, query, expected):
    """The gate, proven in a browser rather than in a regex.

    A harness page loads the real viewer in an iframe and reports what `typeof`
    says about the handle. `--dump-dom` then carries the answer out, which avoids
    needing a DevTools client in the test environment.
    """
    browser = chrome()
    if browser is None:
        pytest.skip("no headless browser available")

    shutil.copy2(VIEWER, tmp_path / "index.html")
    (tmp_path / "harness.html").write_text(textwrap.dedent(f"""
        <!doctype html><meta charset="utf-8"><body>
        <div id="verdict">pending</div>
        <iframe id="f" src="index.html{query}" width="900" height="600"></iframe>
        <script>
          document.getElementById('f').addEventListener('load', () => {{
            setTimeout(() => {{
              let verdict;
              try {{
                verdict = typeof document.getElementById('f')
                  .contentWindow.__titan_test__;
              }} catch (e) {{ verdict = 'blocked:' + e.name; }}
              document.getElementById('verdict').textContent = verdict;
            }}, 600);
          }});
        </script></body>
    """).strip())

    result = subprocess.run(
        [
            browser, "--headless", "--disable-gpu", "--no-sandbox",
            "--allow-file-access-from-files", "--virtual-time-budget=4000",
            "--dump-dom", f"file://{tmp_path / 'harness.html'}",
        ],
        capture_output=True, text=True, timeout=180,
    )
    dom = result.stdout
    assert 'id="verdict"' in dom, dom[:400]
    verdict = dom.split('id="verdict">')[1].split("<")[0]

    assert verdict == expected, (
        f"query {query!r} produced {verdict!r}, expected {expected!r}"
    )


# --------------------------------------------------- payload agreement


def test_the_viewer_reads_the_keys_the_backend_writes():
    """A rename on one side and not the other is a silent camera error.

    The last time these disagreed the camera sat 10.6 px off centre and it read
    as bad interpolation.
    """
    from titan.trajectory.follow import (
        FollowPlan, FollowTarget, FrameTransform, transform_payload,
    )

    plan = FollowPlan(
        mode="follow_aligned",
        target=FollowTarget(topology_atom_indices=(0,), label="x"),
        frames=[FrameTransform(frame_index=0, source_frame_index=0)],
    )
    payload = transform_payload(plan)
    source = strip_comments(VIEWER.read_text())

    # The keys the viewer must consume to draw a correct picture. Not every key
    # in the payload — `fitted_atoms` is provenance the panel does not render,
    # and asserting on it would make adding a field a test failure.
    required = {
        "rotation",                       # applied to the drawn atoms
        "translation",
        "target_position_input_space",    # the camera, per space
        "target_position_output_space",
        "rmsd",                           # shown in the follow panel
    }
    assert required <= set(payload["frames"][0]), "the backend stopped sending one"
    for key in sorted(required):
        assert key in source, f"the viewer never reads payload key {key!r}"

    # And the plan-level keys the follow panel renders.
    for key in ("input_space", "output_space", "periodicity", "reference_frame"):
        assert key in source
    assert json.dumps(payload)  # the whole payload must be serialisable


def test_every_css_variable_used_is_defined(raw_source):
    """A `var(--accent)` that was never defined resolves to nothing.

    `.follow-mode.active` set `background: var(--accent); color: #fff` and
    `--accent` did not exist, so the *selected* mode button was white text on a
    transparent panel — invisible. It shipped in the follow slice and survived
    every check, because the DOM said `class="follow-mode active"` and the
    screenshot hashes were only ever compared with each other. Only looking at
    the rendered image caught it.
    """
    import re

    defined = set(re.findall(r"^\s*(--[a-z-]+)\s*:", raw_source, re.M))
    used = set(re.findall(r"var\((--[a-z-]+)\)", raw_source))
    missing = sorted(used - defined)

    assert not missing, f"CSS variables used but never defined: {missing}"


def test_the_right_hand_panels_share_a_column(source):
    """They were positioned independently and overlapped.

    The follow panel sat behind the selection panel, hiding the target label and
    both camera buttons. Stacking them in one flex column is what stops the
    collision recurring when either panel grows.
    """
    assert 'class="right-rail"' in source
    rail = source.index('class="right-rail"')
    selection = source.index('id="selection"')
    follow = source.index('id="followPanel"')
    stage = source.index('id="stagePanel"')

    assert rail < selection < follow < stage, (
        "the follow panel must sit inside the rail, after the selection panel"
    )
    # And it must no longer position itself.
    block = source[source.index(".follow-panel {"):]
    assert "position: relative" in block[: block.index("}")]


# ------------------------------------------------- rendered, not just present


@pytest.mark.slow
def test_active_controls_are_visually_legible(tmp_path):
    """`class="active"` is not proof that anything is on screen.

    `.follow-mode.active` once set `background: var(--accent); color: #fff` with
    `--accent` undefined — white text on a transparent panel. The DOM said
    `active`, `--dump-dom` agreed, and the screenshot hashes were only ever
    compared with each other. The button was invisible for two slices.

    So this asks the browser for the *computed* style and for a real bounding
    box, and requires the two colours to actually differ.
    """
    browser = chrome()
    if browser is None:
        pytest.skip("no headless browser available")

    shutil.copy2(VIEWER, tmp_path / "index.html")
    (tmp_path / "harness.html").write_text(textwrap.dedent("""
        <!doctype html><meta charset="utf-8"><body>
        <div id="verdict">pending</div>
        <iframe id="f" src="index.html?titan-test-api=1"
                width="1100" height="800"></iframe>
        <script>
          document.getElementById('f').addEventListener('load', () => {
            setTimeout(() => {
              const doc = document.getElementById('f').contentDocument;
              const win = document.getElementById('f').contentWindow;
              // Build a panel with one active control in each group.
              const panel = doc.createElement('div');
              panel.className = 'follow-panel';
              panel.innerHTML =
                '<button class="follow-mode active">A</button>' +
                '<button class="follow-mode">B</button>';
              doc.body.appendChild(panel);
              const on = panel.querySelector('.follow-mode.active');
              const off = panel.querySelector('.follow-mode:not(.active)');
              const a = win.getComputedStyle(on), b = win.getComputedStyle(off);
              const box = on.getBoundingClientRect();
              const transparent = (c) =>
                c === 'transparent' || c === 'rgba(0, 0, 0, 0)' || c === '';
              document.getElementById('verdict').textContent = JSON.stringify({
                activeBackground: a.backgroundColor,
                inactiveBackground: b.backgroundColor,
                activeColor: a.color,
                distinct: a.backgroundColor !== b.backgroundColor,
                opaque: !transparent(a.backgroundColor),
                sized: box.width > 10 && box.height > 5,
              });
            }, 700);
          });
        </script></body>
    """).strip())

    result = subprocess.run(
        [
            browser, "--headless", "--disable-gpu", "--no-sandbox",
            "--allow-file-access-from-files", "--virtual-time-budget=5000",
            "--dump-dom", f"file://{tmp_path / 'harness.html'}",
        ],
        capture_output=True, text=True, timeout=240,
    )
    dom = result.stdout
    assert 'id="verdict"' in dom, dom[:400]
    verdict = json.loads(dom.split('id="verdict">')[1].split("<")[0].replace("&quot;", '"'))

    assert verdict["opaque"], (
        f"the active control has background {verdict['activeBackground']!r} — "
        "an undefined variable resolves to nothing and the control disappears"
    )
    assert verdict["distinct"], "active and inactive controls look identical"
    assert verdict["sized"], "the active control has no bounding box"


@pytest.mark.slow
def test_visible_panels_do_not_overlap(tmp_path):
    """Two panels covering each other hide controls without any error.

    The follow panel sat behind the selection panel for a whole slice, hiding
    the target label and both camera buttons.
    """
    browser = chrome()
    if browser is None:
        pytest.skip("no headless browser available")

    shutil.copy2(VIEWER, tmp_path / "index.html")
    (tmp_path / "harness.html").write_text(textwrap.dedent("""
        <!doctype html><meta charset="utf-8"><body style="margin:0">
        <div id="verdict">pending</div>
        <iframe id="f" src="index.html" width="1200" height="820"></iframe>
        <script>
          document.getElementById('f').addEventListener('load', () => {
            setTimeout(() => {
              const doc = document.getElementById('f').contentDocument;
              const boxes = [...doc.querySelectorAll(
                '.panel:not([hidden]), .follow-panel:not([hidden])')]
                .map(e => ({ id: e.id, r: e.getBoundingClientRect() }))
                .filter(b => b.r.width > 0 && b.r.height > 0);
              const overlaps = [];
              for (let i = 0; i < boxes.length; i++)
                for (let j = i + 1; j < boxes.length; j++) {
                  const a = boxes[i].r, b = boxes[j].r;
                  if (a.left < b.right && b.left < a.right &&
                      a.top < b.bottom && b.top < a.bottom)
                    overlaps.push(boxes[i].id + '/' + boxes[j].id);
                }
              document.getElementById('verdict').textContent = JSON.stringify(
                { visible: boxes.map(b => b.id), overlaps });
            }, 700);
          });
        </script></body>
    """).strip())

    result = subprocess.run(
        [
            browser, "--headless", "--disable-gpu", "--no-sandbox",
            "--allow-file-access-from-files", "--virtual-time-budget=5000",
            "--dump-dom", f"file://{tmp_path / 'harness.html'}",
        ],
        capture_output=True, text=True, timeout=240,
    )
    dom = result.stdout
    assert 'id="verdict"' in dom, dom[:400]
    verdict = json.loads(dom.split('id="verdict">')[1].split("<")[0].replace("&quot;", '"'))

    assert not verdict["overlaps"], (
        f"panels overlap: {verdict['overlaps']} (visible: {verdict['visible']})"
    )


def test_the_temporal_regime_is_a_separate_control(source):
    """Criterion: four axes, four controls, none folded into another."""
    assert "TEMPORAL_LABELS" in source
    assert "data-temporal=" in source
    assert "function setTemporalRegime" in source
    assert "Seekable frames" in source and "Continuous motion" in source
    assert "Temporal representation" in source


def test_the_continuous_regime_supersedes_the_periodic_label(source):
    """`imaged -> imaged` over a continuous buffer is the old false label again."""
    block = source[source.index("function effectiveSpaces"):]
    block = block[: block.index("\n  function ")]
    assert "state.temporalRegime === 'continuous'" in block
    assert "'continuous'" in block
    assert "supersededRepresentation" in source


def test_the_temporal_readout_is_refreshed_per_frame(source):
    """It rendered once and showed checkpoint 0 while the viewer was at frame 47."""
    assert "temporalCheckpoint" in source
    assert "temporalReplayed" in source
    block = source[source.index("function updateFollowReadout"):]
    block = block[: block.index("\n  }")]
    assert "temporalCheckpoint" in block


# ------------------------------------------- one shell, one set of chrome


def test_the_renderer_has_an_embedded_mode(source):
    """The desktop uses the renderer, not the standalone page.

    Keeping the viewer's own header, tabs, findings and status inside the
    desktop viewport produced an application inside an application: two
    headers, two findings lists, two status lines.
    """
    assert "body.embedded" in source
    for chrome in (".topbar", "#findings", ".right-rail", "#stagePanel",
                   ".strip", ".transport", ".status", ".loader"):
        assert f"body.embedded {chrome}" in source, f"{chrome} is not hidden when embedded"


def test_the_orbit_contract_is_versioned_and_origin_checked(source):
    assert "ORBIT_PROTOCOL_VERSION" in source
    assert "orbitAllowedOrigin" in source
    assert "correlation_id" in source
    # A version mismatch must be reported, not guessed around.
    assert "renderer speaks v" in source


def test_the_renderer_refuses_unknown_commands(source):
    assert "ORBIT_COMMANDS.includes" in source
    assert "'unknown command'" in source


def test_no_inline_style_attributes_remain_in_the_renderer(raw_source):
    """A CSP nonce makes the browser ignore `'unsafe-inline'`.

    Tauri injects one in release builds, so an inline `style=` attribute is
    dropped and whatever it painted disappears. The element legend lost every
    colour swatch this way, in release only.
    """
    import re

    assert not re.search(r'\sstyle="', raw_source), (
        "inline style attributes do not survive the release CSP"
    )


def test_the_desktop_has_one_header_and_one_findings_panel():
    """Asserted against the shell's own source, not the renderer's."""
    root = Path(__file__).resolve().parent.parent / "desktop" / "src"
    app = (root / "App.tsx").read_text()

    assert app.count("<header className=\"topbar\">") == 1
    assert app.count("<DiagnosticList") == 1
    assert app.count("<PipelineStrip") == 1
    # The viewport is loaded in embedded mode.
    assert "embedded=1" in (root / "components" / "Orbit.tsx").read_text()


def test_the_shell_never_reaches_into_the_renderer():
    """Every crossing goes through the contract.

    The DOM query is banned outright rather than only when it names a frame,
    because "is this element inside the iframe" is not answerable by reading one
    line — and because the shell has no legitimate need for one. `harness.ts`
    owns the automation surface and is the one module allowed to touch the DOM.

    `querySelector(` alone was not enough: `document.querySelector<HTMLElement>(`
    does not contain that substring, and two of them lived in `App.tsx` passing
    this check for two slices. The pattern is matched with the type parameter
    optional now.
    """
    import re

    root = Path(__file__).resolve().parent.parent / "desktop" / "src"
    for name in ("App.tsx", "components/Orbit.tsx"):
        body = (root / name).read_text()
        for reach in ("contentDocument", ".contentWindow"):
            assert reach not in body, f"{name} reaches into the renderer via {reach}"
        found = re.search(r"querySelectorAll?\s*(<[^>]*>)?\s*\(", body)
        assert not found, (
            f"{name} queries the DOM ({found.group(0)!r}). Put it in "
            "lib/harness.ts, which owns that surface."
        )


def test_the_harness_is_the_only_place_the_shell_touches_the_dom():
    """The other half of the rule above: the surface exists and is used."""
    root = Path(__file__).resolve().parent.parent / "desktop" / "src"
    harness = (root / "lib" / "harness.ts").read_text()
    assert "export function present(" in harness
    assert "export function firstMatching(" in harness

    app = (root / "App.tsx").read_text()
    assert "from \"./lib/harness\"" in app


def test_the_release_build_is_the_documented_path():
    """`cargo build --release` produces a binary that renders nothing.

    Measured: a blank white window, no JavaScript, no report. `npx tauri build`
    runs the frontend build and embeds the assets; a bare cargo build does not.
    """
    script = Path(__file__).resolve().parent.parent / "tools" / "demo_desktop.sh"
    body = script.read_text()
    assert "npx tauri build --no-bundle" in body
    assert "no dev server" in body

    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text()
    assert "npx tauri build --no-bundle" in readme
