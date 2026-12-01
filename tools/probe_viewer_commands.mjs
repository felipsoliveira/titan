#!/usr/bin/env node
/**
 * The viewer's own side of the command line: `view.slab`, `view.fog`, and `view.undo` (appearance undo).
 *
 * The probe drives the viewer with the same `workspace_command` messages the shell sends for a typed command or a Knot
 * turn, and compares what the canvas really contains before and after. An undo is judged by the picture coming back
 * exactly (same molecule pixels, same luminance histogram), not by a flag.
 *
 *   node tools/probe_viewer_commands.mjs --geometry g.json [--url file://.../viewer/index.html?titan-test-api=1]
 */
/* The remainder of the header below is shared with probe_slab.mjs. Original note: The mouse wheel as a slab.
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

  const act = async (id_, parameters = {}, atoms = []) => {
    await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'workspace_command',`
      + `params:{command_id:${JSON.stringify(id_)},parameters:${JSON.stringify(parameters)},atoms:${JSON.stringify(atoms)}},`
      + `correlation_id:null},'*')`);
    await settle();
  };
  /** What the canvas holds, in a form two equal pictures share. */
  const picture = async () => {
    const h = await api("getCanvasHistogram()");
    return JSON.stringify({ pixels: h.moleculePixels, histogram: h.histogram });
  };
  const same = (a, b) => a === b;

  // Atoms drawn as balls and sticks, so that hiding some of them changes the picture (a cartoon draws no atoms).
  await act("representation.ball_and_stick");
  const base = await picture();
  const basePixels = JSON.parse(base).pixels;
  check("the structure is drawn", basePixels > 2000, `pixels=${basePixels}`);

  // ---- colour reset means the colours it opened with, not grey
  await act("color.custom", { color: "#e03131" });
  await act("color.reset");
  check("color.reset brings back the colours the structure opened with", same(await picture(), base), "picture differs from the opening colours");
  await act("view.undo"); await act("view.undo");

  // ---- the section plane as a command
  await act("view.slab", { amount: 0.4 });
  let cam = await camera();
  check("view.slab sets the plane exactly", Math.abs(cam.slab - 0.4) < 1e-6, `slab=${cam.slab}`);
  const cut = JSON.parse(await picture()).pixels;
  check("and it cuts", cut < basePixels * 0.9, `${basePixels} -> ${cut}`);
  await act("view.slab", { amount: 5 });
  check("an amount past the limit stops short of the far side", (await camera()).slab <= 0.96 && (await camera()).slab > 0.9, `slab=${(await camera()).slab}`);
  await act("view.slab", { amount: 0 });
  check("view.slab 0 puts the whole structure back", same(await picture(), base) && (await camera()).slab === 0, "picture differs after clip off");

  // ---- the back plane: the far end of the section, so a slice of any thickness can be left standing
  await act("view.slab", { amount: 0, back: 0.4 });
  cam = await camera();
  check("view.slab back sets the rear plane exactly", Math.abs(cam.slab_back - 0.4) < 1e-6 && cam.slab === 0, `slab=${cam.slab} back=${cam.slab_back}`);
  const cutBack = JSON.parse(await picture()).pixels;
  check("the rear plane cuts from behind", cutBack < basePixels * 0.9, `${basePixels} -> ${cutBack}`);
  await act("view.slab", { amount: 0.3, back: 0.3 });
  const slice = JSON.parse(await picture()).pixels;
  check("front and back together leave a slice", slice < cutBack && slice > 0, `back only ${cutBack}, both ${slice}`);
  await act("view.slab", { amount: 0.9, back: 0.9 });
  cam = await camera();
  check("the two planes never meet: some of it is always left", cam.slab + cam.slab_back <= 0.96 + 1e-6 && (await ink()) > 50,
        `slab=${cam.slab} back=${cam.slab_back} ink=${await ink()}`);
  await act("view.slab", { amount: 0, back: 0 });
  check("both at zero put everything back", same(await picture(), base), "picture differs after clearing both planes");

  // ---- Alt + wheel is the back plane; the plain wheel stays the front one
  await wheel(-100, { altKey: true }); await wheel(-100, { altKey: true }); await settle();
  cam = await camera();
  check("Alt+wheel moves the back plane only", cam.slab_back > 0.05 && cam.slab === 0, `slab=${cam.slab} back=${cam.slab_back}`);
  await wheel(-100); await settle();
  check("the plain wheel moves the front plane only", (await camera()).slab > 0 && Math.abs((await camera()).slab_back - cam.slab_back) < 1e-9, "planes mixed up");
  await post("reset_camera", "{}"); await settle();     // (`view.reset` would also put the representation back to a cartoon)
  cam = await camera();
  check("reset camera clears both planes", cam.slab === 0 && cam.slab_back === 0, `slab=${cam.slab} back=${cam.slab_back}`);

  // ---- the right button, dragged, zooms (a right click without moving still asks for the menu)
  const drag = (button, dy) => ev(`(async () => {
    const c = document.getElementById('canvas');
    const at = (type, y, buttons) => c.dispatchEvent(new PointerEvent(type, { pointerId: 7, button: ${button}, buttons,
      clientX: 400, clientY: y, bubbles: true, cancelable: true }));
    at('pointerdown', 300, ${button === 2 ? 2 : 4});
    for (let i = 1; i <= 10; i++) at('pointermove', 300 + i * ${dy} / 10, ${button === 2 ? 2 : 4});
    at('pointerup', 300 + ${dy}, 0);
  })()`);
  const zoom0 = (await camera()).target_zoom;
  const pan0 = JSON.stringify((await camera()).pan);
  await drag(2, -120); await settle();
  const zoomed = await camera();
  check("dragging the right button up zooms in", zoomed.target_zoom > zoom0 * 1.1, `target_zoom ${zoom0} -> ${zoomed.target_zoom}`);
  check("and does not pan", JSON.stringify(zoomed.pan) === pan0, `pan ${pan0} -> ${JSON.stringify(zoomed.pan)}`);
  await drag(2, 120); await settle();
  check("dragging it down zooms back out", Math.abs((await camera()).target_zoom - zoom0) < zoom0 * 0.05, `target_zoom=${(await camera()).target_zoom}`);
  await drag(1, 80); await settle();
  check("the middle button still pans", JSON.stringify((await camera()).pan) !== pan0, "pan did not change");
  await api("setViewpoint({yaw:0.6, pitch:0.28, zoom:1.0})");
  await post("reset_camera", "{}"); await api("setViewpoint({yaw:0.6, pitch:0.28, zoom:1.0})");
  await settle();
  check("back at the opening view, the picture is the opening picture", same(await picture(), base), "picture differs after the camera tests");

  // ---- rotation has no end stop: over the pole, and round and round, in both axes
  const spin = (dx, dy, steps = 20) => ev(`(async () => {
    const c = document.getElementById('canvas');
    const at = (type, x, y) => c.dispatchEvent(new PointerEvent(type, { pointerId: 9, button: 0, buttons: type === 'pointerup' ? 0 : 1,
      clientX: x, clientY: y, bubbles: true, cancelable: true }));
    at('pointerdown', 400, 300);
    for (let i = 1; i <= ${steps}; i++) at('pointermove', 400 + i * ${dx} / ${steps}, 300 + i * ${dy} / ${steps});
    at('pointerup', 400 + ${dx}, 300 + ${dy});
  })()`);
  await api("setViewpoint({yaw:0.6, pitch:0.28, zoom:1.0})");
  await spin(0, -400);                                    // 400 px up: 2.4 rad, well past the old 1.35 stop
  await settle();
  cam = await camera();
  check("dragging up keeps going past the pole", Math.abs(cam.target_pitch) > 1.8, `target_pitch=${cam.target_pitch}`);
  check("and the structure is still drawn, upside down", (await ink()) > 2000, `ink=${await ink()}`);
  await spin(0, -800);                                    // another 4.8 rad: a full turn and more
  await settle();
  check("a full turn over the top is possible", Math.abs((await camera()).target_pitch) > 6.5, `target_pitch=${(await camera()).target_pitch}`);
  await spin(0, 1200);
  await settle();
  check("and back, below the old floor, the other way", (await camera()).target_pitch < 1.0, `target_pitch=${(await camera()).target_pitch}`);
  await api("setViewpoint({yaw:0.6, pitch:3.14159, zoom:1.0})");     // upside down
  const upsideDown = (await camera()).target_yaw;
  await spin(100, 0); await settle();
  const turned = (await camera()).target_yaw - upsideDown;
  await api("setViewpoint({yaw:0.6, pitch:0.0, zoom:1.0})");
  const upright0 = (await camera()).target_yaw;
  await spin(100, 0); await settle();
  const turnedUpright = (await camera()).target_yaw - upright0;
  check("dragging right turns the molecule the same way on screen, upside down or not", turned * turnedUpright < 0,
        `upside down ${turned.toFixed(3)}, upright ${turnedUpright.toFixed(3)} (opposite signs on yaw = the same direction on screen)`);
  await spin(8000, 0, 80); await settle();
  check("sideways has no end either", Math.abs((await camera()).target_yaw) > 20, `target_yaw=${(await camera()).target_yaw}`);
  const beforeReset = await camera();
  await post("reset_camera", "{}"); await settle();
  const back = await camera();
  const away = (x, y) => Math.abs(Math.atan2(Math.sin(x - y), Math.cos(x - y)));
  check("reset after many spins lands on the opening view", away(back.target_yaw, -0.34) < 1e-3 && away(back.target_pitch, 0.16) < 1e-3,
        `target_yaw=${back.target_yaw} target_pitch=${back.target_pitch}`);
  check("and takes the short way: it does not spin back through every turn", Math.abs(back.target_yaw - beforeReset.yaw) <= Math.PI + 1e-6
        && Math.abs(back.target_pitch - beforeReset.pitch) <= Math.PI + 1e-6, `from yaw=${beforeReset.yaw} to ${back.target_yaw}`);
  await api("setViewpoint({yaw:0.6, pitch:0.28, zoom:1.0})");
  await post("reset_camera", "{}"); await api("setViewpoint({yaw:0.6, pitch:0.28, zoom:1.0})");
  await settle();

  // ---- fog as a command
  await act("view.fog", {});
  check("view.fog with no value toggles it on (a button has no value to give)", (await camera()).fog_enabled === true, `fog_enabled=${(await camera()).fog_enabled}`);
  await act("view.fog", {});
  check("and off again", (await camera()).fog_enabled === false && same(await picture(), base), "fog did not go back off");

  // ---- fog as a command
  await act("view.fog", { enabled: true });
  cam = await camera();
  check("view.fog on", cam.fog_enabled === true, `fog_enabled=${cam.fog_enabled}`);
  check("fog changes the picture", !same(await picture(), base), "picture identical with fog on");
  await act("view.fog", { enabled: false });
  check("view.fog off restores it", same(await picture(), base) && (await camera()).fog_enabled === false, "picture differs after fog off");

  // ---- undo: colour
  await act("color.custom", { color: "#e03131" });
  const red = await picture();
  check("a colour change changes the picture", !same(red, base), "no change");
  await act("view.undo");
  check("undo takes the colour back exactly", same(await picture(), base), `after undo ${await picture()} vs ${base}`);

  // ---- undo: visibility
  const first = Array.from({ length: 60 }, (_, i) => i);
  await act("view.isolate", {}, first);
  const isolated = await picture();
  check("isolating changes the picture", !same(isolated, base) && JSON.parse(isolated).pixels < basePixels, "no change");
  await act("view.undo");
  check("undo brings the hidden atoms back", same(await picture(), base), "picture differs");

  // ---- undo: representation
  await act("representation.spheres");
  const spheres = await picture();
  check("a representation change changes the picture", !same(spheres, base), "no change");
  await act("view.undo");
  check("undo restores the representation", same(await picture(), base), "picture differs");

  // ---- a chain of two comes back one at a time, in reverse
  await act("color.custom", { color: "#2f9e44" });
  const green = await picture();
  await act("view.isolate", {}, first);
  await act("view.undo");
  check("the second-last change is what is left after one undo", same(await picture(), green), "not the colour-only picture");
  await act("view.undo");
  check("and the second undo reaches the start", same(await picture(), base), "not the original picture");

  // ---- undo never moves the camera, and an empty stack is harmless
  await api("setViewpoint({yaw:1.1, pitch:-0.2, zoom:1.7})");
  await settle();
  const before = await camera();
  await act("color.custom", { color: "#7048e8" });
  await act("view.undo");
  const after = await camera();
  check("undo leaves the camera alone", Math.abs(after.yaw - before.yaw) < 1e-6 && Math.abs(after.pitch - before.pitch) < 1e-6
        && Math.abs(after.target_zoom - before.target_zoom) < 1e-6, JSON.stringify({ before: before.yaw, after: after.yaw }));
  await act("view.undo");
  await act("view.undo");
  check("undoing with nothing left does nothing and does not throw", (await ink()) > 2000, "viewer empty after extra undos");

  // ---- the section plane and fog are views, not edits: undo does not touch them
  await act("view.slab", { amount: 0.3 });
  await act("color.custom", { color: "#f76707" });
  await act("view.undo");
  check("undo does not undo the section plane", Math.abs((await camera()).slab - 0.3) < 1e-6, `slab=${(await camera()).slab}`);

  // ---- a new structure forgets the old undo history
  await act("view.slab", { amount: 0 });
  await act("color.custom", { color: "#0ca678" });
  await post("load_geometry", `{geometry:${await readFile(options.geometry, "utf8")}}`);
  await sleep(1800);
  await api("setViewpoint({yaw:0.6, pitch:0.28, zoom:1.0})");
  await settle();
  const reloaded = await picture();
  await act("view.undo");
  check("history does not survive a new structure", same(await picture(), reloaded), "undo changed a freshly loaded structure");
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
