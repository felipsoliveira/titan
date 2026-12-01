#!/usr/bin/env node
/**
 * The surface and the atoms' colours: it wears them, follows `color`, and gives them back on `color reset` and `undo`.
 *
 * Judged from what the canvas really contains, not from a flag.
 *
 *   node tools/probe_surface_colour.mjs --geometry g.json --surface s.json [--url file://.../viewer/index.html?titan-test-api=1]
 */
import { spawn } from "node:child_process";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const options = {
  geometry: null,
  surface: null,
  url: "file://" + join(process.cwd(), "viewer/index.html") + "?titan-test-api=1",
};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) if (argv[i].startsWith("--")) options[argv[i].slice(2)] = argv[++i];
if (!options.geometry || !options.surface) throw new Error("--geometry and --surface are required");

async function debuggingPort(profile) {
  for (let i = 0; i < 200; i++) {
    try {
      const text = await readFile(join(profile, "DevToolsActivePort"), "utf8");
      const port = Number(text.split("\n")[0]);
      if (port > 0) return port;
    } catch { /* not written yet */ }
    await sleep(100);
  }
  throw new Error("Chrome never wrote DevToolsActivePort");
}

const profile = await mkdtemp(join(tmpdir(), "titan-surface-colour-"));
const chrome = spawn("google-chrome", [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--no-first-run", "--disable-gpu-sandbox", "--use-gl=angle",
  "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
  "--window-size=1100,850", "--allow-file-access-from-files", "about:blank",
], { stdio: ["ignore", "pipe", "pipe"] });

const report = { console: [], steps: [] };
const check = (name, ok, detail) => report.steps.push({ name, ok: !!ok, detail });
let ws;
try {
  const port = await debuggingPort(profile);
  const { webSocketDebuggerUrl } = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
  ws = new WebSocket(webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
  let id = 0;
  const pending = new Map();
  ws.onmessage = (event) => {
    const message = JSON.parse(event.data);
    if (message.method === "Runtime.consoleAPICalled") {
      const text = (message.params.args || []).map((a) => a.value || a.description || "").join(" ");
      if (text) report.console.push(text.slice(0, 300));
    }
    if (message.id && pending.has(message.id)) { pending.get(message.id)(message); pending.delete(message.id); }
  };
  const send = (method, params = {}, s) => {
    const i = ++id;
    ws.send(JSON.stringify(s ? { id: i, method, params, sessionId: s } : { id: i, method, params }));
    return new Promise((r) => pending.set(i, r));
  };
  const { result: created } = await send("Target.createTarget", { url: "about:blank" });
  const { result: attached } = await send("Target.attachToTarget", { targetId: created.targetId, flatten: true });
  const S = attached.sessionId;
  await send("Runtime.enable", {}, S);
  await send("Page.enable", {}, S);
  await send("Page.navigate", { url: options.url }, S);
  await sleep(2200);

  const ev = async (expression) => {
    const { result } = await send("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }, S);
    if (result.exceptionDetails) throw new Error(JSON.stringify(result.exceptionDetails).slice(0, 900));
    return result.result.value;
  };
  const api = (call) => ev(`window.__titan_test__.${call}`);
  const post = (command, params) => ev(
    `window.postMessage({channel:'titan/orbit',protocol_version:1,command:${JSON.stringify(command)},`
    + `params:${params},correlation_id:null},'*')`);
  const command = (id_, atoms = "[]") => ev(
    `window.postMessage({channel:'titan/orbit',protocol_version:1,command:'workspace_command',`
    + `params:{command_id:${JSON.stringify(id_)},parameters:{},atoms:${atoms}},correlation_id:null},'*')`);
  /** A real wheel event on the canvas, as the browser would deliver it. */
  const wheel = (deltaY, extra = {}) => ev(`(() => {
    const c = document.querySelector('canvas'); const r = c.getBoundingClientRect();
    c.dispatchEvent(new WheelEvent('wheel', { deltaY: ${deltaY}, bubbles: true, cancelable: true,
      clientX: r.left + r.width / 2, clientY: r.top + r.height / 2, ${Object.entries(extra).map(([k, v]) => `${k}: ${v}`).join(",")} }));
    return true; })()`);
  const settle = async () => { await sleep(500); await api("drawOnce()"); await sleep(250); };
  const camera = () => api("getCameraState()");
  const ink = async () => (await api("getCanvasHistogram()")).moleculePixels;

  const health = await api("getRendererHealth()");
  if (!health.webgl2) throw new Error("WebGL2 did not start: " + JSON.stringify(health.fallback));

  await post("load_geometry", `{geometry:${await readFile(options.geometry, "utf8")}}`);
  await sleep(1800);
  await api("setViewpoint({yaw:0.6, pitch:0.28, zoom:1.0})");
  await settle();

  const act = async (id_, parameters = {}, atoms = []) => {
    await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'workspace_command',`
      + `params:{command_id:${JSON.stringify(id_)},parameters:${JSON.stringify(parameters)},atoms:${JSON.stringify(atoms)}},`
      + `correlation_id:null},'*')`);
    await settle();
  };
  await post("load_surface_mesh", `{surface:${await readFile(options.surface, "utf8")}}`);
  await sleep(1500);
  await settle();

  const mean = async () => api("getCanvasMeanColour()");
  const opened = await mean();
  check("the surface is drawn", opened.pixels > 2000, `moleculePixels=${opened.pixels}`);
  check("it carries the atoms' colours, not one pale tint",
        opened.colourVariety > 0.06, `colour variety ${opened.colourVariety}`);

  await act("color.custom", { color: "#e03131" });
  const red = await mean();
  check("`color red` reddens the surface", red.r > red.g + 25 && red.r > red.b + 25 && red.r > opened.r + 8,
        `before rgb ${opened.r|0},${opened.g|0},${opened.b|0} -> after ${red.r|0},${red.g|0},${red.b|0}`);

  await act("color.custom", { color: "#2f6fed" });
  const blue = await mean();
  check("and a second colour replaces the first", blue.b > blue.r + 25, `after rgb ${blue.r|0},${blue.g|0},${blue.b|0}`);

  await act("color.reset");
  const back = await mean();
  check("`color reset` returns the surface to the colours the atoms opened with",
        Math.abs(back.r - opened.r) < 3 && Math.abs(back.g - opened.g) < 3 && Math.abs(back.b - opened.b) < 3,
        `opened ${opened.r|0},${opened.g|0},${opened.b|0} reset ${back.r|0},${back.g|0},${back.b|0}`);

  await act("view.undo");
  await act("view.undo");
  await act("view.undo");
  const afterUndo = await mean();
  check("undoing the colour changes brings the surface back too",
        Math.abs(afterUndo.r - opened.r) < 3 && Math.abs(afterUndo.b - opened.b) < 3,
        `after undo ${afterUndo.r|0},${afterUndo.g|0},${afterUndo.b|0}`);
} finally {
  if (ws) try { ws.close(); } catch { /* closing anyway */ }
  chrome.kill("SIGKILL");
  // Chrome may still be flushing into its profile for a moment after the kill; a plain `rm` then fails with ENOTEMPTY
  // after the verdict is already in, and the run reads as having produced nothing.
  await sleep(400);
  await rm(profile, { recursive: true, force: true, maxRetries: 8, retryDelay: 250 }).catch(() => {});
}
report.ok = report.steps.every((s) => s.ok);
console.log(JSON.stringify(report, null, 2));
process.exit(report.ok ? 0 : 1);
