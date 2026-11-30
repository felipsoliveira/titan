#!/usr/bin/env node
/**
 * The selection grammar, driven the way a hand drives it.
 *
 * This is the script a user gave, executed literally:
 *
 *     ATOM      click CA        -> only CA
 *               click O         -> only O
 *               Shift+click N   -> O + N
 *               Shift+click N   -> O
 *     Ctrl tap  -> RESIDUE, and the interface has to say so
 *     RESIDUE   click CA of X   -> all of X
 *               Shift+click Y   -> X + Y
 *               Shift+click Y   -> X
 *     Ctrl tap  -> ATOM
 *
 * **Every input goes through `Input.dispatchMouseEvent` and
 * `Input.dispatchKeyEvent`.** Not `element.dispatchEvent`: a synthesized DOM
 * event proves the listener is wired, and the two defects this grammar has
 * already had were both *upstream* of the listener — a click landing on a
 * panel instead of the canvas, and `selectAtom` defaulting `options.level` so
 * the mode was overridden on every click. CDP input goes through the browser's
 * real hit testing and its real modifier state, so neither can hide.
 *
 * Headed by default. Picking differs headless and this is about picking.
 *
 *   node tools/probe_selection_script.mjs --geometry g.json --out /tmp/shots
 */

import { spawn } from "node:child_process";
import { readFile, writeFile, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function args(argv) {
  const out = {
    geometry: null,
    out: "/tmp/titan-selection-script",
    url: "file:///home/girias/projects/MDsimplify/viewer/index.html?titan-test-api=1",
    //: Two residues far apart in the chain, so "a second, distant residue" is
    //: really distant and a stray neighbouring pick cannot pass for it.
    residueA: null,
    residueB: null,
    headless: false,
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--headless") out.headless = true;
    else if (argv[i].startsWith("--")) out[argv[i].slice(2)] = argv[++i];
  }
  return out;
}

const options = args(process.argv.slice(2));
await mkdir(options.out, { recursive: true });

const profile = await mkdtemp(join(tmpdir(), "titan-script-"));

/**
 * Let the OS pick the debugging port, and read back which one it picked.
 *
 * A random port in a fixed range collides: this repository already has three
 * browser probes, the suite runs them one after another, and a Chrome that has
 * just been killed does not release its port instantly. The failure looks like
 * a flaky product test rather than like two tools asking for the same socket.
 * `--remote-debugging-port=0` makes the kernel choose, and Chrome writes the
 * choice to `DevToolsActivePort` in its profile directory.
 */
async function debuggingPort(profile) {
  for (let i = 0; i < 200; i++) {
    try {
      const text = await readFile(join(profile, "DevToolsActivePort"), "utf8");
      const port = Number(text.split("\n")[0]);
      if (port > 0) return port;
    } catch { /* not written yet */ }
    await sleep(100);
  }
  throw new Error("chrome never reported a debugging port");
}

const chromeArgs = [
  "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions",
  "--window-size=1280,900", "--allow-file-access-from-files",
  "--ignore-gpu-blocklist", "--hide-scrollbars", "about:blank",
];
if (options.headless) chromeArgs.unshift("--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader");
const chrome = spawn("/usr/bin/google-chrome", chromeArgs, { stdio: "ignore" });

const report = { steps: [], console: [], shots: [] };
const step = (name, ok, expected, actual, extra) => {
  report.steps.push({
    name, ok: !!ok, expected, actual, ...(extra || {}),
  });
};

try {
  const port = await debuggingPort(profile);
  let target = null;
  for (let i = 0; i < 150; i++) {
    try { target = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json(); break; }
    catch { await sleep(120); }
  }
  if (!target) throw new Error("no debugging port");

  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r, { once: true }));
  let id = 0;
  const pending = new Map();
  ws.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.method === "Runtime.consoleAPICalled") {
      const text = (message.params.args || [])
        .map((a) => a.value || a.description || "").join(" ");
      if (text) report.console.push(text.slice(0, 300));
    }
    if (message.id && pending.has(message.id)) {
      pending.get(message.id)(message);
      pending.delete(message.id);
    }
  });
  const send = (method, params = {}, s) => {
    const i = ++id;
    ws.send(JSON.stringify(s ? { id: i, method, params, sessionId: s } : { id: i, method, params }));
    return new Promise((r) => pending.set(i, r));
  };

  const { result: created } = await send("Target.createTarget", { url: "about:blank" });
  const { result: attached } = await send(
    "Target.attachToTarget", { targetId: created.targetId, flatten: true },
  );
  const S = attached.sessionId;
  await send("Runtime.enable", {}, S);
  await send("Page.enable", {}, S);
  await send("Page.bringToFront", {}, S);
  await send("Page.navigate", { url: options.url }, S);
  await sleep(2400);

  const ev = async (expression) => {
    const { result } = await send(
      "Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }, S,
    );
    if (result.exceptionDetails) {
      throw new Error(JSON.stringify(result.exceptionDetails).slice(0, 900));
    }
    return result.result.value;
  };
  const api = (call) => ev(`window.__titan_test__.${call}`);

  const health = await api("getRendererHealth()");
  report.renderer = health.kind;
  if (!health.webgl2) throw new Error("WebGL2 did not start: " + JSON.stringify(health.fallback));

  const geometry = await readFile(options.geometry, "utf8");
  await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'load_geometry',params:{geometry:${geometry}},correlation_id:null},'*')`);
  await sleep(1800);

  // Ball-and-stick, so every atom the script names is drawn and clickable.
  // The grammar is not about the cartoon; making it depend on one would be
  // testing two things at once.
  await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'workspace_command',params:{command_id:'representation.ball_and_stick',parameters:{},atoms:[]},correlation_id:null},'*')`);
  await sleep(800);
  await api("setViewpoint({yaw:0.6, pitch:0.2, zoom:1.35})");
  await sleep(400);

  /* --- real input, through the browser --------------------------------- */

  const MOD = { none: 0, alt: 1, ctrl: 2, meta: 4, shift: 8 };

  const canvasBox = await ev(`(() => {
    const b = document.getElementById('canvas').getBoundingClientRect();
    return {left: b.left, top: b.top, width: b.width, height: b.height};
  })()`);

  /** A click at a canvas-relative point, as a mouse actually delivers it. */
  const clickAt = async (x, y, modifiers = 0) => {
    const common = {
      x: Math.round(canvasBox.left + x), y: Math.round(canvasBox.top + y),
      button: "left", buttons: 1, clickCount: 1, modifiers,
    };
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", ...common, buttons: 0 }, S);
    await send("Input.dispatchMouseEvent", { type: "mousePressed", ...common }, S);
    await sleep(30);
    await send("Input.dispatchMouseEvent",
      { type: "mouseReleased", ...common, buttons: 0 }, S);
    await sleep(320);
  };

  /** Ctrl pressed and released with nothing in between: the level tap. */
  const tapCtrl = async () => {
    await send("Input.dispatchKeyEvent", {
      type: "rawKeyDown", key: "Control", code: "ControlLeft",
      windowsVirtualKeyCode: 17, nativeVirtualKeyCode: 17, modifiers: MOD.ctrl,
    }, S);
    await sleep(60);
    await send("Input.dispatchKeyEvent", {
      type: "keyUp", key: "Control", code: "ControlLeft",
      windowsVirtualKeyCode: 17, nativeVirtualKeyCode: 17, modifiers: 0,
    }, S);
    await sleep(320);
  };

  /** Ctrl held down while another key is pressed — a shortcut, not a tap. */
  const ctrlChord = async (key, code, vk) => {
    await send("Input.dispatchKeyEvent", {
      type: "rawKeyDown", key: "Control", code: "ControlLeft",
      windowsVirtualKeyCode: 17, nativeVirtualKeyCode: 17, modifiers: MOD.ctrl,
    }, S);
    await send("Input.dispatchKeyEvent", {
      type: "keyDown", key, code, text: key,
      windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk, modifiers: MOD.ctrl,
    }, S);
    await send("Input.dispatchKeyEvent", {
      type: "keyUp", key, code,
      windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk, modifiers: MOD.ctrl,
    }, S);
    await send("Input.dispatchKeyEvent", {
      type: "keyUp", key: "Control", code: "ControlLeft",
      windowsVirtualKeyCode: 17, nativeVirtualKeyCode: 17, modifiers: 0,
    }, S);
    await sleep(320);
  };

  /* --- what the screen says, not what the state says -------------------- */

  const onScreen = () => ev(`(() => {
    const hud = document.getElementById('levelHud');
    const text = document.getElementById('levelHudText');
    const buttons = Array.from(document.querySelectorAll('[data-level]')).map((b) => ({
      level: b.dataset.level,
      active: b.classList.contains('active'),
      pressed: b.getAttribute('aria-pressed'),
      label: (b.textContent || '').trim(),
    }));
    const style = hud ? getComputedStyle(hud) : null;
    return {
      hudHidden: hud ? hud.hidden : null,
      hudText: text ? text.textContent.trim() : null,
      hudVisible: !!(style && style.display !== 'none' && style.visibility !== 'hidden'
                     && Number(style.opacity) > 0.05 && hud && !hud.hidden),
      hudClass: hud ? hud.className : null,
      buttons,
    };
  })()`);

  const selection = async () => {
    const state = await api("getSelectionState()");
    return {
      level: state.level,
      atomIds: state.atomIds.slice().sort(),
      residueIds: state.residueIds.slice().sort(),
      atomCount: state.atomCount,
      residueCount: state.residueCount,
    };
  };

  /** What the panel *says*, which is the only part the user actually reads. */
  const panel = () => ev(`(() => {
    const t = (id) => {
      const e = document.getElementById(id);
      return e ? (e.textContent || '').trim() : null;
    };
    return { title: t('selTitle'), subtitle: t('selSubtitle'),
             symbol: t('selSymbol'), metrics: t('selMetrics') };
  })()`);

  const shoot = async (name) => {
    const { result } = await send("Page.captureScreenshot", { format: "png" }, S);
    await writeFile(join(options.out, `${name}.png`), Buffer.from(result.data, "base64"));
    report.shots.push(name);
  };

  const same = (a, b) =>
    JSON.stringify(a.slice().sort()) === JSON.stringify(b.slice().sort());

  /* --- pick two residues the fixture really has ------------------------- */

  const residues = await ev(`(() => {
    const t = window.__titan_test__;
    return t.listResidues ? t.listResidues() : null;
  })()`);
  let A = options.residueA, B = options.residueB;
  if (!A || !B) {
    const polymer = (residues || []).filter((r) => r.polymer);
    if (polymer.length < 4) throw new Error("fixture has too few polymer residues");
    A = A || polymer[Math.floor(polymer.length * 0.3)].label;
    B = B || polymer[Math.floor(polymer.length * 0.8)].label;
  }
  report.residues = { A, B };

  const where = async (residue, atom) => {
    const spot = await api(
      `locateAtom(${JSON.stringify(residue)}, ${JSON.stringify(atom)})`,
    );
    if (!spot.found) {
      throw new Error(`cannot click ${atom} of ${residue}: ${spot.reason}`);
    }
    return spot;
  };

  /* --- one camera where the whole script is actually clickable ----------
   *
   * An atom hidden behind its own side chain cannot be clicked by a user
   * either, so a probe that clicked it anyway would be proving something no
   * hand can do. This turns the model the way a hand would, and stops at the
   * first angle where every atom the script names is the front-most thing at
   * its own pixel. The chosen angle is reported, so the run is repeatable.
   */
  const script = [[A, "CA"], [A, "O"], [A, "N"], [B, "CA"]];
  const angles = [];
  for (const zoom of [1.35, 1.8, 2.4]) {
    for (let yaw = 0; yaw < 6.2; yaw += 0.5236) {
      for (const pitch of [0.2, -0.35, 0.7]) angles.push([yaw, pitch, zoom]);
    }
  }
  let chosen = null;
  const misses = [];
  for (const [yaw, pitch, zoom] of angles) {
    await api(`setViewpoint({yaw:${yaw}, pitch:${pitch}, zoom:${zoom}})`);
    await api("drawOnce()");
    await sleep(90);
    let all = true;
    for (const [residue, atom] of script) {
      const spot = await api(
        `locateAtom(${JSON.stringify(residue)}, ${JSON.stringify(atom)})`,
      );
      if (!spot.found) {
        if (misses.length < 12) {
          misses.push(`${yaw.toFixed(2)}/${pitch}/${zoom} ${atom} ${residue}: ${spot.reason}`);
        }
        all = false;
        break;
      }
    }
    if (all) { chosen = { yaw, pitch, zoom }; break; }
  }
  if (!chosen) {
    throw new Error(
      "no camera makes the whole script clickable; nearest misses:\n"
      + misses.join("\n"),
    );
  }
  report.camera = chosen;
  await api(`setViewpoint({yaw:${chosen.yaw}, pitch:${chosen.pitch}, zoom:${chosen.zoom}})`);
  await sleep(300);

  /* ===================== ATOM ========================================== */

  await api("clearSelection()");
  await api("setSelectionLevel('atom')");
  await sleep(200);
  let screen = await onScreen();
  step("the interface says ATOM to begin with",
    screen.hudText === "ATOM" && screen.hudVisible
      && screen.buttons.some((b) => b.level === "atom" && b.active),
    "hud ATOM, visible, Atom button active", screen);
  await shoot("00-atom-mode");

  // click CA -> only CA
  const ca = await where(A, "CA");
  await clickAt(ca.x, ca.y);
  let got = await selection();
  step(`ATOM: click CA of ${A} selects only that atom`,
    got.atomCount === 1 && got.atomIds[0] === ca.atomId && got.level === "atom",
    `[${ca.atomId}]`, got);
  await shoot("01-atom-click-CA");

  // click O -> only O, CA drops
  const o = await where(A, "O");
  await clickAt(o.x, o.y);
  got = await selection();
  step(`ATOM: click O replaces it — CA is gone`,
    got.atomCount === 1 && got.atomIds[0] === o.atomId
      && !got.atomIds.includes(ca.atomId),
    `[${o.atomId}]`, got);
  await shoot("02-atom-click-O-replaces");

  // Shift + click N -> O + N
  const n = await where(A, "N");
  await clickAt(n.x, n.y, MOD.shift);
  got = await selection();
  step(`ATOM: Shift+click N adds — O and N together`,
    got.atomCount === 2 && same(got.atomIds, [o.atomId, n.atomId]),
    `[${o.atomId}, ${n.atomId}]`, got);
  let says = await panel();
  step("ATOM: the panel says two atoms are selected, not one",
    /\b2 atoms selected\b/.test(says.title),
    "title '2 atoms selected'", says);
  await shoot("03-atom-shift-adds-N");

  // Shift + click N again -> N removed
  await clickAt(n.x, n.y, MOD.shift);
  got = await selection();
  step(`ATOM: Shift+click N again removes it — O alone`,
    got.atomCount === 1 && got.atomIds[0] === o.atomId,
    `[${o.atomId}]`, got);
  says = await panel();
  step("ATOM: and the panel goes back to naming the one atom",
    !/selected/.test(says.title) && says.title.includes("O ·"),
    "title names the single atom O", says);
  await shoot("04-atom-shift-removes-N");

  // Ctrl+click must NOT promote to the residue.
  const beforeCtrlClick = await selection();
  await clickAt(ca.x, ca.y, MOD.ctrl);
  got = await selection();
  step("ATOM: Ctrl+click is a plain click — it does not promote to the residue",
    got.atomCount === 1 && got.atomIds[0] === ca.atomId && got.level === "atom",
    `[${ca.atomId}] and still level=atom`,
    got, { before: beforeCtrlClick });
  await shoot("05-atom-ctrl-click-does-not-promote");

  /* ===================== Ctrl tap -> RESIDUE =========================== */

  await tapCtrl();
  const levelAfterTap = await selection();
  screen = await onScreen();
  step("Ctrl tap switches to RESIDUE",
    levelAfterTap.level === "residue", "residue", levelAfterTap);
  step("and the interface says RESIDUE",
    screen.hudText === "RESIDUE" && screen.hudVisible
      && screen.buttons.some((b) => b.level === "residue" && b.active)
      && screen.buttons.every((b) => b.level === "residue" || !b.active),
    "hud RESIDUE, visible, Residue button active and Atom not", screen);
  await shoot("06-ctrl-tap-to-residue");

  /* ===================== RESIDUE ======================================= */

  await api("clearSelection()");
  await sleep(200);
  const caA = await where(A, "CA");
  await clickAt(caA.x, caA.y);
  got = await selection();
  const sizeA = (residues.find((r) => r.label === A) || {}).atomCount;
  step(`RESIDUE: click CA of ${A} selects the whole residue`,
    got.residueCount === 1 && got.residueIds[0] === caA.residueId
      && got.atomCount === sizeA && got.atomCount > 1,
    `${sizeA} atoms of ${A}`, got);
  await shoot("07-residue-click-selects-whole-residue");

  // Shift + click the distant residue -> both
  const caB = await where(B, "CA");
  await clickAt(caB.x, caB.y, MOD.shift);
  got = await selection();
  const sizeB = (residues.find((r) => r.label === B) || {}).atomCount;
  step(`RESIDUE: Shift+click ${B} adds it — ${A} + ${B}`,
    got.residueCount === 2
      && same(got.residueIds, [caA.residueId, caB.residueId])
      && got.atomCount === sizeA + sizeB,
    `2 residues, ${sizeA + sizeB} atoms`, got);
  says = await panel();
  step("RESIDUE: the panel says two residues are selected, not just the last one",
    /\b2 residues selected\b/.test(says.title),
    "title '2 residues selected'", says);
  await shoot("08-residue-shift-adds-second");

  // Shift + click it again -> removed whole
  await clickAt(caB.x, caB.y, MOD.shift);
  got = await selection();
  step(`RESIDUE: Shift+click ${B} again removes the whole residue`,
    got.residueCount === 1 && got.residueIds[0] === caA.residueId
      && got.atomCount === sizeA,
    `1 residue, ${sizeA} atoms`, got);
  says = await panel();
  step(`RESIDUE: and the panel goes back to naming ${A} alone`,
    !/selected/.test(says.title) && says.title === A,
    `title '${A}'`, says);
  await shoot("09-residue-shift-removes-second");

  /* ===================== Ctrl tap -> ATOM ============================== */

  await tapCtrl();
  got = await selection();
  screen = await onScreen();
  step("Ctrl tap switches back to ATOM",
    got.level === "atom", "atom", got);
  step("and the interface says ATOM again",
    screen.hudText === "ATOM" && screen.hudVisible
      && screen.buttons.some((b) => b.level === "atom" && b.active)
      && screen.buttons.every((b) => b.level === "atom" || !b.active),
    "hud ATOM, visible, Atom button active and Residue not", screen);
  await shoot("10-ctrl-tap-back-to-atom");

  step("the level change carried the selection rather than clearing it",
    got.atomCount === sizeA, `${sizeA} atoms kept`, got);

  /* ===================== Ctrl is not a modifier ======================== */

  const beforeChord = await selection();
  await ctrlChord("c", "KeyC", 67);
  let afterChord = await selection();
  step("Ctrl+C does not toggle the level",
    afterChord.level === beforeChord.level,
    beforeChord.level, afterChord);

  // Ctrl held, then a click, then released: a modifier, not a tap.
  await send("Input.dispatchKeyEvent", {
    type: "rawKeyDown", key: "Control", code: "ControlLeft",
    windowsVirtualKeyCode: 17, nativeVirtualKeyCode: 17, modifiers: MOD.ctrl,
  }, S);
  await clickAt(ca.x, ca.y, MOD.ctrl);
  await send("Input.dispatchKeyEvent", {
    type: "keyUp", key: "Control", code: "ControlLeft",
    windowsVirtualKeyCode: 17, nativeVirtualKeyCode: 17, modifiers: 0,
  }, S);
  await sleep(320);
  afterChord = await selection();
  step("Ctrl held across a click does not toggle the level either",
    afterChord.level === "atom", "atom", afterChord);
  await shoot("11-ctrl-held-across-click");

  report.ok = report.steps.every((s) => s.ok);
  process.stdout.write(JSON.stringify(report, null, 2) + "\n");
  process.exitCode = report.ok ? 0 : 1;
} catch (error) {
  report.error = String(error && error.message || error);
  report.ok = false;
  process.stdout.write(JSON.stringify(report, null, 2) + "\n");
  process.exitCode = 1;
} finally {
  try { chrome.kill("SIGTERM"); } catch {}
  await sleep(250);
  try { chrome.kill("SIGKILL"); } catch {}
  await rm(profile, { recursive: true, force: true }).catch(() => {});
}
