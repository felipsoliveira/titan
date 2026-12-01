#!/usr/bin/env node
/**
 * Does the ribbon survive a scene?
 *
 * The application loads a structure twice: `load_geometry` when it is opened,
 * and `load_scene` when Inspect finishes — and the second *replaces* the atoms
 * and residues the first built. Any fact the scene route does not carry is
 * therefore silently lost at the moment a user finishes inspecting, which is
 * exactly when they start looking. `cartoonSegments()` keeps only residues with
 * `cartoon_fragment >= 0`; a scene that carried none put the ribbon back to a
 * featureless tube, and nothing failed.
 *
 * So this drives *both* routes in one page, in the order the app uses, and
 * prints what the cartoon is after each. "The cartoon appears" is not the
 * measurement — a ribbon in one flat colour appears perfectly and still cannot
 * be read — so the colour count is reported beside the triangle count.
 *
 *   node tools/probe_ribbon_routes.mjs \
 *     --geometry /tmp/ribbon_geometry.json --scene /tmp/ribbon_scene.json
 */

import { spawn } from "node:child_process";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const options = {
  geometry: "/tmp/ribbon_geometry.json",
  scene: "/tmp/ribbon_scene.json",
  url: "file://" + join(process.cwd(), "viewer/index.html") + "?titan-test-api=1",
};
const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (argv[i].startsWith("--")) options[argv[i].slice(2)] = argv[++i];
}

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

const profile = await mkdtemp(join(tmpdir(), "titan-ribbon-"));
const chrome = spawn("google-chrome", [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--no-first-run", "--disable-gpu-sandbox", "--use-gl=angle",
  "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
  "--allow-file-access-from-files", "about:blank",
], { stdio: ["ignore", "pipe", "pipe"] });

const report = { console: [], routes: {} };
let ws;
try {
  const port = await debuggingPort(profile);
  const { webSocketDebuggerUrl } = await (
    await fetch(`http://127.0.0.1:${port}/json/version`)
  ).json();

  const { WebSocket } = await import("ws").catch(() => ({ WebSocket: globalThis.WebSocket }));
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

  // The renderer under test must be the one drawing. A silent Canvas 2D
  // fallback produces a picture and every number below would describe it.
  const health = await api("getRendererHealth()");
  report.renderer = health.kind;
  if (!health.webgl2) throw new Error("WebGL2 did not start: " + JSON.stringify(health.fallback));

  const geometry = await readFile(options.geometry, "utf8");
  await post("load_geometry", `{geometry:${geometry}}`);
  await sleep(1500);
  await ev(`window.__titan_test__.runCommand`
    ? `window.postMessage({channel:'titan/orbit',protocol_version:1,`
      + `command:'workspace_command',params:{command_id:'representation.cartoon',`
      + `parameters:{},atoms:[]},correlation_id:null},'*')`
    : "0");
  await sleep(900);
  report.routes.geometry = await api("getCartoonStats()");

  // The second route, in the order the application uses it. Everything the
  // scene does not carry is lost here.
  const scene = await readFile(options.scene, "utf8");
  await post("load_scene", `{scene:${scene}}`);
  await sleep(1500);
  report.routes.scene = await api("getCartoonStats()");

  // And a scheme change, which must rewrite colours without rebuilding.
  // Close in, with *nothing* selected. A selection dims every other residue to
  // a flat colour by design, so a zoomed shot with one residue picked shows a
  // uniform ribbon whatever the scheme did — which is how a working gradient
  // can be mistaken for a broken one.
  if (options.shot) {
    await api("setViewpoint({yaw:0.9, pitch:0.35, zoom:1.9})");
    await api("drawOnce()");
    await sleep(400);
    const { result: shot } = await send("Page.captureScreenshot", { format: "png" }, S);
    const { writeFile } = await import("node:fs/promises");
    await writeFile(options.shot, Buffer.from(shot.data, "base64"));
    report.shot = options.shot;
  }

  await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,`
    + `command:'workspace_command',params:{command_id:'color.bfactor',`
    + `parameters:{},atoms:[]},correlation_id:null},'*')`);
  await sleep(600);
  report.routes.sceneAfterRecolour = await api("getCartoonStats()");
} finally {
  if (ws) try { ws.close(); } catch { /* closing anyway */ }
  chrome.kill("SIGKILL");
  // Chrome may still be flushing into its profile for a moment after the kill; a plain `rm` then fails with ENOTEMPTY
  // after the verdict is already in, and the run reads as having produced nothing.
  await sleep(400);
  await rm(profile, { recursive: true, force: true, maxRetries: 8, retryDelay: 250 }).catch(() => {});
}

console.log(JSON.stringify(report, null, 2));
