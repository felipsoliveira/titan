#!/usr/bin/env node
/**
 * The surface's opacity: the slider's messages must not bring a second surface, the canvas must stay opaque, and the
 * surface must fade smoothly toward the background.
 *
 * Judged from what the canvas really contains, not from a flag.
 *
 *   node tools/probe_surface_opacity.mjs --geometry g.json --surface s.json [--url file://.../viewer/index.html?titan-test-api=1]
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

  const surfaceState = () => api("getSurfaceState()");
  const mean = async () => api("getCanvasMeanColour()");
  const opened = await surfaceState();
  check("a built mesh is on screen and the preview is not", opened.mesh && !opened.preview, JSON.stringify(opened));

  const distances = [];
  for (const opacity of [1.0, 0.8, 0.55, 0.3]) {
    // exactly what the Scene panel's slider sends, every time it moves
    await post("set_surface", `{enabled:true, opacity:${opacity}}`);
    await settle();
    const state = await surfaceState();
    check(`opacity ${opacity}: moving the slider does not bring the screen-space preview back over the mesh`,
          state.mesh && !state.preview && Math.abs(state.opacity - opacity) < 1e-6, JSON.stringify(state));
    const colour = await mean();
    check(`opacity ${opacity}: the canvas stays opaque (the page behind never shows through)`,
          colour.alphaMin > 0.98, `lowest canvas alpha under the molecule ${colour.alphaMin}`);
    distances.push(colour.fromBackground);
  }
  check("the surface fades toward the background steadily as opacity falls",
        distances.every((d, k) => k === 0 || d < distances[k - 1] - 0.01), distances.map((d) => d.toFixed(3)).join(" > "));

  await post("set_surface", `{enabled:true, opacity:0.55}`);
  await settle();
  const first = await mean();
  await settle();
  const second = await mean();
  check("the same frame twice is the same picture (no flicker from the layering)",
        Math.abs(first.r - second.r) + Math.abs(first.g - second.g) + Math.abs(first.b - second.b) < 0.5,
        `${first.r.toFixed(2)},${first.g.toFixed(2)},${first.b.toFixed(2)} vs ${second.r.toFixed(2)},${second.g.toFixed(2)},${second.b.toFixed(2)}`);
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
