#!/usr/bin/env node
/**
 * Where an atom is against where it can be clicked, on both load routes.
 *
 * The report was "selection is hard to hit, and worse after Run Inspect". Two
 * causes were found and fixed by reading rather than by measuring: a
 * `representationBase` that survived a structure swap sized to the *old* atom
 * count — past its end `base[i]` is `undefined`, so the atom was drawn by
 * nothing and still accepted by the pick pass, which is invisible-but-clickable
 * geometry — and an inspection scene that replaced the structure and threw away
 * every bond in it. This re-measures with both gone, which is the only way to
 * know whether anything is left.
 *
 * **One id render for the whole structure.** The first measurement used
 * `locateAtom`, which spirals out from the projected centre and renders the id
 * pass again at every pixel: 169 renders per atom for a 13x13 scan, over every
 * atom, and the run that would have said *why* timed out under SwiftShader.
 * `measureHitboxes` renders the id buffer once and reads every atom's footprint
 * out of it in one pass.
 *
 * **`radialCorrelation` is the decisive number.** A pick buffer rendered at the
 * wrong scale produces an error proportional to the distance from the viewport
 * centre; anything else does not. Near 1 means scaling, near 0 means the offset
 * is elsewhere.
 *
 *   node tools/probe_hitbox.mjs --geometry g.json [--scene s.json]
 */

import { spawn } from "node:child_process";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const options = {
  geometry: null,
  scene: null,
  url: "file://" + join(process.cwd(), "viewer/index.html") + "?titan-test-api=1",
  //: The representations to measure under. A hitbox is a *radius* question and
  //: every representation draws a different one — the pick pass floors them all
  //: (`PICK_RADIUS_SCALE`) precisely so a thin picture is not a small target,
  //: and that floor is what this checks.
  representations: "cartoon,ball_and_stick,lines,spheres",
};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (argv[i].startsWith("--")) options[argv[i].slice(2)] = argv[++i];
}
if (!options.geometry) throw new Error("--geometry is required");

/** Let the OS pick the port; a fixed range collides with the other probes. */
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

const profile = await mkdtemp(join(tmpdir(), "titan-hitbox-"));
const chrome = spawn("google-chrome", [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--no-first-run", "--disable-gpu-sandbox", "--use-gl=angle",
  "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
  "--window-size=1100,850", "--allow-file-access-from-files", "about:blank",
], { stdio: ["ignore", "pipe", "pipe"] });

const report = { console: [], routes: {} };
let ws;
try {
  const port = await debuggingPort(profile);
  const { webSocketDebuggerUrl } = await (
    await fetch(`http://127.0.0.1:${port}/json/version`)
  ).json();

  ws = new WebSocket(webSocketDebuggerUrl);
  await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });

  let id = 0;
  const pending = new Map();
  ws.onmessage = (event) => {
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
  };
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
  await send("Page.navigate", { url: options.url }, S);
  await sleep(2200);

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
  const post = (command, params) => ev(
    `window.postMessage({channel:'titan/orbit',protocol_version:1,`
    + `command:${JSON.stringify(command)},params:${params},correlation_id:null},'*')`,
  );
  const represent = async (name) => {
    await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,`
      + `command:'workspace_command',params:{command_id:'representation.${name}',`
      + `parameters:{},atoms:[]},correlation_id:null},'*')`);
    await sleep(600);
  };

  const health = await api("getRendererHealth()");
  report.renderer = health.kind;
  if (!health.webgl2) {
    throw new Error("WebGL2 did not start: " + JSON.stringify(health.fallback));
  }

  /* One camera for every measurement, set rather than inherited. A hitbox
   * error that only appears at one angle is a finding; one that appears
   * because two runs used two angles is noise. */
  const measureAll = async () => {
    const out = {};
    for (const name of String(options.representations).split(",")) {
      await represent(name.trim());
      await api("setViewpoint({yaw:0.6, pitch:0.28, zoom:1.0})");
      await api("drawOnce()");
      await sleep(250);
      out[name.trim()] = await api("measureHitboxes({scale:1})");
    }
    return out;
  };

  const geometry = await readFile(options.geometry, "utf8");
  await post("load_geometry", `{geometry:${geometry}}`);
  await sleep(1600);
  report.routes.geometry = await measureAll();

  /* **A number that cannot go red is not a measurement.**
   *
   * Every representation reports zero unreachable atoms, which is the answer
   * hoped for and therefore the answer to distrust: an instrument that always
   * says zero says nothing. So the same instrument is pointed at a case whose
   * answer is known — every atom hidden, which the pick pass culls at the same
   * `drawFloor` the picture does. `absent` must be everything on screen.
   *
   * Run once, on the geometry route, because it is a property of the probe and
   * not of the route. */
  await represent("ball_and_stick");
  await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,`
    + `command:'workspace_command',params:{command_id:'view.hide',parameters:{},`
    + `atoms:Array.from({length:${
      (report.routes.geometry.ball_and_stick || {}).atomCount || 0
    }},(_,i)=>i)},correlation_id:null},'*')`);
  await sleep(600);
  await api("drawOnce()");
  const blind = await api("measureHitboxes({scale:1})");
  report.control = {
    name: "with every atom hidden, no atom is reachable",
    ok: blind.available && blind.onScreen > 0 && blind.absent === blind.onScreen
        && blind.hit === 0,
    measurement: blind,
  };
  await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,`
    + `command:'workspace_command',params:{command_id:'view.reset',parameters:{},`
    + `atoms:[]},correlation_id:null},'*')`);
  await sleep(600);

  /* And after a scene, which is the route the report was about: the symptoms
   * all began after Run Inspect. */
  if (options.scene) {
    const scene = await readFile(options.scene, "utf8");
    await post("load_scene", `{scene:${scene}}`);
    await sleep(1600);
    report.routes.scene = await measureAll();
  }
} finally {
  if (ws) try { ws.close(); } catch { /* closing anyway */ }
  chrome.kill("SIGKILL");
  // Chrome may still be flushing into its profile for a moment after the kill; a plain `rm` then fails with ENOTEMPTY
  // after the verdict is already in, and the run reads as having produced nothing.
  await sleep(400);
  await rm(profile, { recursive: true, force: true, maxRetries: 8, retryDelay: 250 }).catch(() => {});
}

console.log(JSON.stringify(report, null, 2));
