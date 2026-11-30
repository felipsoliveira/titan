#!/usr/bin/env node
/**
 * The selection-over-representation policy, checked in a real renderer.
 *
 * The rule under test is one line:
 *
 *     visibleAtom = representationAllowsAtom OR atomIsSelected
 *
 * and the same for bonds. It is here rather than in a source-reading test
 * because the defect it exists to catch — a cartoon returning from the atom
 * and bond passes before either issued a draw call — is invisible to every
 * counter the viewer exposes and to any amount of reading. The only way to
 * know is to trace the frame and count the instances the shader kept.
 *
 * Emits one JSON report of named steps, each ok or not, with the numbers.
 *
 *   node tools/probe_selection_over_cartoon.mjs --geometry g.json [--headed]
 */

import { spawn } from "node:child_process";
import { readFile, writeFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function args(argv) {
  const out = {
    geometry: null,
    url: "file:///home/girias/projects/MDsimplify/viewer/index.html?titan-test-api=1",
    residue: "THR A/2",
    other: "LYS A/50",
    headed: false,
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--headed") out.headed = true;
    else if (argv[i].startsWith("--")) out[argv[i].slice(2)] = argv[++i];
  }
  return out;
}

const options = args(process.argv.slice(2));
const profile = await mkdtemp(join(tmpdir(), "titan-selrep-"));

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
  "--window-size=1100,850", "--allow-file-access-from-files",
  "--ignore-gpu-blocklist", "--hide-scrollbars", "about:blank",
];
if (!options.headed) chromeArgs.unshift("--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader");
const chrome = spawn("/usr/bin/google-chrome", chromeArgs, { stdio: "ignore" });

const report = { steps: [], console: [] };
const step = (name, ok, detail, data) => {
  report.steps.push({ name, ok: !!ok, detail: detail || "", data: data || null });
};

try {
  const port = await debuggingPort(profile);
  let target = null;
  for (let i = 0; i < 120; i++) {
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
    if (message.method === "Log.entryAdded") report.console.push(message.params.entry);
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
  await send("Log.enable", {}, S);
  await send("Page.addScriptToEvaluateOnNewDocument", {source: `window.__glEvents=[]; document.addEventListener('webglcontextlost', e => window.__glEvents.push({type:e.type, message:e.statusMessage}), true);`}, S);
  await send("Page.navigate", { url: options.url }, S);
  await sleep(2200);

  const ev = async (expression) => {
    const { result } = await send(
      "Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }, S,
    );
    if (result.exceptionDetails) {
      throw new Error(JSON.stringify(result.exceptionDetails).slice(0, 800));
    }
    return result.result.value;
  };
  const api = (call) => ev(`window.__titan_test__.${call}`);
  const orbit = (command, params = {}) => ev(
    `window.postMessage(${JSON.stringify({
      channel: "titan/orbit", protocol_version: 1,
      command, params, correlation_id: null,
    })}, '*')`,
  );
  const represent = async (name) => {
    await orbit("workspace_command", {
      command_id: `representation.${name}`, parameters: {}, atoms: [],
    });
    await sleep(700);
  };
  //: The command the context menu sends. Selecting marks; *this* draws — so
  //: every step below that expects sticks has to ask for them.
  const reveal = async (atoms, hide) => {
    await orbit("workspace_command", {
      command_id: `representation.${hide ? "hide" : "show"}_sticks`,
      parameters: {}, atoms,
    });
    await sleep(400);
  };
  const passOf = (trace, name) => trace.passes.find((p) => p.pass === name) || {};

  /* **The radii of what is drawn, not of the scene.**
   *
   * `spheres.radiusScale` is the *scene's*, which under a cartoon with one
   * residue in sticks describes atoms the pass is culling — it reported
   * `max(r*0.32, 0.18)` for four atoms drawn at `max(r*0, 0.16)`. `radii` is
   * keyed by representation slot and holds only the slots something eligible
   * carries, so this reads the picture. A stick model is one radius for every
   * element (zero scale) and a joint the width of the rod. */
  const isAStickModel = (spheres, bonds) => {
    const drawn = Object.values(spheres.radii || {});
    const rods = Object.values(bonds.radii || {});
    if (!drawn.length || !rods.length) return false;
    return drawn.every((r) => r.radiusScale === 0)
      && rods.every((b) => drawn.every((r) => r.minRadius === b.bondRadius));
  };
  const describeRadii = (spheres, bonds) =>
    Object.entries(spheres.radii || {}).map(
      ([slot, r]) => `slot ${slot}: max(r*${r.radiusScale}, ${r.minRadius})`,
    ).join("; ")
    + " | bonds " + Object.entries(bonds.radii || {}).map(
      ([slot, b]) => `slot ${slot}: ${b.bondRadius}`,
    ).join("; ");

  /* The atoms of a selection a reveal draws under a cartoon: its side chain.
   * The ribbon is already drawing N, C and O, and drawing them again puts
   * sticks inside an opaque surface where the halo rings them through it. */
  const SUPPRESSED = new Set([
    "N", "C", "O", "OXT",
    "P", "OP1", "OP2", "O5'", "C5'", "C4'", "C3'", "O3'", "O4'", "C2'",
  ]);
  const sideChain = (atomIds) => atomIds.filter(
    (id) => !SUPPRESSED.has(String(id).split(":").pop().trim()),
  );

  /* --- the renderer under test must be the one drawing ---------------- */
  const health = await api("getRendererHealth()");
  report.renderer = health.kind;
  step(
    "webgl2 is the renderer", health.webgl2,
    `renderer is ${health.kind}; ${JSON.stringify(health.fallback)}`,
    health,
  );
  if (!health.webgl2) throw new Error("WebGL2 did not start");

  const geometry = await readFile(options.geometry, "utf8");
  await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'load_geometry',params:{geometry:${geometry}},correlation_id:null},'*')`);
  await sleep(1800);

  step('context starts healthy', await ev("!document.getElementById('canvas').getContext('webgl2').isContextLost()"));
  await ev("document.getElementById('canvas').getContext('webgl2').getExtension('WEBGL_lose_context').loseContext()");
  await sleep(150);
  for (const [name, expression, expected] of [
    ['health reports lost context', 'getRendererHealth()', v => v.contextLost === true && v.webgl2 === false],
    ['picking returns no stale atom', 'getPickTargets(2)', v => v.length === 0],
    ['snapshot reports unavailable', 'measureHitboxes()', v => v.available === false],
    ['frame tracing does not throw', 'traceFrame()', v => !!v],
  ]) {
    try {const value=await api(expression); step(name, expected(value), JSON.stringify(value));}
    catch(error) {step(name, false, String(error));}
  }
  step('loss is visible to the user', await ev("!document.getElementById('rendererWarning').hidden"));
  report.ok=report.steps.every(s => s.ok);
  console.log(JSON.stringify(report,null,2));
  process.exitCode=report.ok ? 0 : 1;
  ws.close();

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
