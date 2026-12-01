#!/usr/bin/env node
/**
 * The mouse wheel as a slab, the way PyMOL does it, and no fog by default.
 *
 * Two complaints, one cause each:
 *
 *   1. "I opened a protein and could not see it". Fog started at 1.4 radii from the camera and the camera opens at
 *      2.6, so the far half of every structure was drawn 40-80% of the way to the background colour from the first
 *      frame. Fog is now off unless asked for.
 *   2. "It fades away as I zoom out; do it like PyMOL, take things away with the wheel". The wheel now moves the front
 *      clipping plane through the structure: a section is cut, nothing is dimmed. Zoom moved to Ctrl+wheel / pinch.
 *
 * Measured, not asserted from source: the number of molecule pixels the canvas really contains after each gesture.
 *
 *   node tools/probe_slab.mjs --geometry g.json [--url file://.../viewer/index.html?titan-test-api=1]
 */

import { spawn } from "node:child_process";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const options = {
  geometry: null,
  url: "file://" + join(process.cwd(), "viewer/index.html") + "?titan-test-api=1",
};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) if (argv[i].startsWith("--")) options[argv[i].slice(2)] = argv[++i];
if (!options.geometry) throw new Error("--geometry is required");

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

const profile = await mkdtemp(join(tmpdir(), "titan-slab-"));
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

  // ---- 1. no fog, no slab, on opening
  const opened = await camera();
  check("fog is off when a structure opens", opened.fog_enabled === false, `fog_enabled=${opened.fog_enabled}`);
  check("nothing is cut when a structure opens", opened.slab === 0, `slab=${opened.slab}`);
  const base = await ink();
  check("the structure is drawn on opening", base > 2000, `molecule pixels=${base}`);

  // ---- 2. the plain wheel cuts, and does not zoom
  const zoomBefore = (await camera()).target_zoom;
  const series = [];
  for (let notch = 0; notch < 12; notch++) {
    await wheel(-100);
    if (notch % 3 === 2) { await settle(); series.push({ slab: (await camera()).slab, pixels: await ink() }); }
  }
  const afterCut = await camera();
  report.series = series;
  check("rolling the wheel away from you advances the front plane", afterCut.slab > 0.2, `slab=${afterCut.slab}`);
  check("the plain wheel does not zoom", Math.abs(afterCut.target_zoom - zoomBefore) < 1e-6,
        `target_zoom ${zoomBefore} -> ${afterCut.target_zoom}`);
  check("every cut removes pixels, none adds them", series.every((s, i) => i === 0 ? s.pixels < base : s.pixels <= series[i - 1].pixels),
        JSON.stringify(series));
  check("cutting deep removes most of the molecule", series[series.length - 1].pixels < base * 0.6,
        `${base} -> ${series[series.length - 1].pixels}`);

  // ---- 2b. a cut says so, on the picture, so a cut is never mistaken for a protein that is not there
  const chip = await ev(`(() => { const c = document.getElementById('slabChip'); return c ? { hidden: c.hidden, text: c.textContent } : null; })()`);
  check("while cut, the viewer says how much", chip && !chip.hidden && /Section \d+%/.test(chip.text), JSON.stringify(chip));
  await ev(`document.getElementById('slabChip').click()`);
  await settle();
  const cleared = await camera();
  const chipAfter = await ev(`document.getElementById('slabChip').hidden`);
  check("clicking the chip restores the whole structure", cleared.slab === 0 && chipAfter === true, `slab=${cleared.slab} hidden=${chipAfter}`);
  check("and it is drawn in full again", Math.abs((await ink()) - base) / base < 0.02, `${base} vs ${await ink()}`);
  for (let notch = 0; notch < 12; notch++) await wheel(-100);   // cut again for what follows
  await settle();

  // ---- 3. rolling back restores it exactly (a slab is a view, not an edit)
  for (let notch = 0; notch < 40; notch++) await wheel(100);
  await settle();
  const restored = await camera();
  check("rolling back to the start puts every plane away", restored.slab === 0, `slab=${restored.slab}`);
  const back = await ink();
  check("the picture is the same as before cutting", Math.abs(back - base) / base < 0.02, `${base} vs ${back}`);

  // ---- 4. Ctrl+wheel zooms, and leaves the slab alone
  await wheel(-100, { ctrlKey: true });
  await wheel(-100, { ctrlKey: true });
  const zoomed = await camera();
  check("Ctrl+wheel zooms in", zoomed.target_zoom > zoomBefore, `target_zoom ${zoomBefore} -> ${zoomed.target_zoom}`);
  check("Ctrl+wheel does not cut", zoomed.slab === 0, `slab=${zoomed.slab}`);

  // ---- 5. a cut spheres representation really cuts spheres (they are impostors, so the plane is a shader test)
  await command("view.reset"); await sleep(600);
  await command("representation.spheres"); await sleep(700);
  await api("setViewpoint({yaw:0.6, pitch:0.28, zoom:1.0})"); await settle();
  const sphereBase = await ink();
  for (let notch = 0; notch < 12; notch++) await wheel(-100);
  await settle();
  const sphereCut = await ink();
  check("spheres are cut too", sphereCut < sphereBase * 0.75, `${sphereBase} -> ${sphereCut}`);
  const sphereSlab = (await camera()).slab;

  // ---- 6. Reset camera clears the slab
  await command("view.reset"); await sleep(700); await settle();
  const reset = await camera();
  check("view.reset clears the slab", reset.slab === 0, `was ${sphereSlab}, now ${reset.slab}`);

  // ---- 7. the slab never shows the user an empty viewer they cannot get out of
  for (let notch = 0; notch < 400; notch++) await wheel(-100);
  await settle();
  const deep = await camera();
  check("the front plane stops short of the far side", deep.slab < 1 && deep.slab >= 0.9, `slab=${deep.slab}`);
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
