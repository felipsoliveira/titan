#!/usr/bin/env node
/**
 * Print the whole selection → framebuffer path, and the ribbon's geometry.
 *
 * Written because two defects had each survived several rounds of fixing by
 * hypothesis: sticks that never appeared over a cartoon, and a dark wedge on
 * the ribbon. Neither is visible to a counter and neither is diagnosable from a
 * screenshot, so this drives the renderer to the exact state that shows them
 * and prints what every stage actually did.
 *
 *   node tools/diagnose_cartoon.mjs --geometry g.json --residue "THR A/2"
 */

import { spawn } from "node:child_process";
import { readFile, writeFile, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function args(argv) {
  const out = {
    geometry: "/tmp/pgb_geometry.json",
    residue: "THR A/2",
    out: "/tmp/titan-diagnose",
    url: "file:///home/girias/projects/MDsimplify/viewer/index.html?titan-test-api=1",
    yaw: "0.9", pitch: "0.35", zoom: "1.6",
    //: The camera the dark wedge was reported at. Fixed, so the five debug
    //: views are five views of one region rather than five different regions.
    blotchYaw: "0.9", blotchPitch: "0.35", blotchZoom: "1.6",
    headed: false,
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--headed") out.headed = true;
    else if (argv[i].startsWith("--")) out[argv[i].slice(2)] = argv[++i];
  }
  return out;
}

const options = args(process.argv.slice(2));
await mkdir(options.out, { recursive: true });

const profile = await mkdtemp(join(tmpdir(), "titan-diag-"));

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
if (!options.headed) chromeArgs.unshift("--headless=new");
const chrome = spawn("/usr/bin/google-chrome", chromeArgs, { stdio: "ignore" });

const report = { console: [], shots: [] };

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
    if (message.method === "Runtime.consoleAPICalled") {
      const text = (message.params.args || [])
        .map((a) => a.value || a.description || "").join(" ");
      if (text) report.console.push(text.slice(0, 400));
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
  const orbit = (command, params = {}) => ev(
    `window.postMessage(${JSON.stringify({
      channel: "titan/orbit", protocol_version: 1,
      command, params, correlation_id: null,
    })}, '*')`,
  );

  // The renderer under test must be the one drawing. A silent Canvas 2D
  // fallback produces a picture and every number below would describe it.
  const health = await api("getRendererHealth()");
  if (!health.webgl2) {
    throw new Error("WebGL2 did not start: " + JSON.stringify(health.fallback));
  }
  report.renderer = health.kind;

  const geometry = await readFile(options.geometry, "utf8");
  await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'load_geometry',params:{geometry:${geometry}},correlation_id:null},'*')`);
  await sleep(1800);

  await orbit("workspace_command", {
    command_id: "representation.cartoon", parameters: {}, atoms: [],
  });
  await sleep(1000);

  const view = (yaw, pitch, zoom) =>
    api(`setViewpoint({yaw:${yaw}, pitch:${pitch}, zoom:${zoom}})`);
  await view(options.yaw, options.pitch, options.zoom);

  const shoot = async (name) => {
    await api("drawOnce()");
    await sleep(220);
    const { result } = await send("Page.captureScreenshot", { format: "png" }, S);
    await writeFile(join(options.out, `${name}.png`), Buffer.from(result.data, "base64"));
    report.shots.push(name);
  };

  report.cartoonStats = await api("getCartoonStats()");

  /* --- the camera, framed on the residue and then frozen -------------
   *
   * Both shots must be the *same* frame or "the sticks are not there" and
   * "the sticks are off the side of the viewport" look identical. So: select,
   * let Focus frame it, read the camera back, and pin it for every shot after.
   */
  await api("setSelectionLevel('residue')");
  const found = await api(`findResidueAtomIndex(${JSON.stringify(options.residue)})`);
  report.residueLookup = found;
  if (found === null || found === undefined || found < 0) {
    throw new Error(`no atom index for ${options.residue}`);
  }
  await api(`selectAtomIndex(${found}, {})`);
  await sleep(200);
  const members = (await api("getSelectionState()")).atoms;
  await orbit("workspace_command", {
    command_id: "view.focus", parameters: {}, atoms: members,
  });
  await sleep(1400);            // the focus animation has to land
  const framed = await api("getCameraState()");
  report.camera = { yaw: framed.yaw, pitch: framed.pitch, zoom: framed.zoom };
  const pin = () => api(
    `setViewpoint({yaw:${framed.yaw}, pitch:${framed.pitch}, zoom:${framed.zoom}})`,
  );
  await pin();

  /* --- 1. that exact frame, nothing selected ------------------------- */
  await api("clearSelection()");
  await pin();
  await sleep(200);
  report.beforeSelection = await api("traceFrame()");
  await shoot("01-cartoon-no-selection");

  /* --- 2. the same frame, with the residue selected ------------------ */
  await api(`selectAtomIndex(${found}, {})`);
  await pin();
  await sleep(200);
  report.afterSelection = await api("traceFrame()");
  report.selectionState = await api("getSelectionState()");
  await shoot("02-cartoon-residue-selected");

  /* --- 2b. depth diagnosis. Temporary probes, never a fix ------------
   *
   * If the sticks appear only with the depth test off, they are being
   * occluded rather than never drawn — and the two have completely different
   * causes. Shipping `depthTest=false` would make them visible *through* the
   * protein, so this is a measurement and nothing more.
   */
  for (const probe of ["noDepthTest", "beforeCartoon"]) {
    await api(`setSelectionDepthProbe('${probe}')`);
    await pin();
    await sleep(150);
    await shoot(`02-depth-${probe}`);
  }
  await api("setSelectionDepthProbe('none')");
  await pin();

  /* --- 2c. the zoom a user actually clicks at ------------------------
   *
   * Focus frames one residue and fills the viewport with it, which is the
   * easiest possible case. The reported symptom is at the *other* zoom: the
   * whole protein on screen, one residue clicked, and nothing appearing.
   */
  const wide = (yaw, pitch) => api(`setViewpoint({yaw:${yaw}, pitch:${pitch}, zoom:1})`);
  await wide(framed.yaw, framed.pitch);
  await api("clearSelection()");
  await sleep(200);
  await shoot("05-wide-no-selection");
  await api(`selectAtomIndex(${found}, {})`);
  await wide(framed.yaw, framed.pitch);
  await sleep(200);
  report.wideSelected = await api("traceFrame()");
  await shoot("05-wide-selected");
  for (const probe of ["noDepthTest", "beforeCartoon"]) {
    await api(`setSelectionDepthProbe('${probe}')`);
    await wide(framed.yaw, framed.pitch);
    await sleep(150);
    await shoot(`05-wide-depth-${probe}`);
  }
  await api("setSelectionDepthProbe('none')");

  /* --- 2d. residues whose atoms sit *inside* the ribbon ---------------
   *
   * A side chain that sticks out of the ribbon is the easy case. The one
   * that matters is a residue whose atoms are on or near the centreline —
   * a glycine, a helix residue pointing inward — because those are inside
   * the tube the ribbon draws and the depth buffer is entitled to hide them.
   */
  const others = String(options.residues || "").split(",")
    .map((s) => s.trim()).filter(Boolean);
  report.buried = {};
  for (const label of others) {
    const index = await api(`findResidueAtomIndex(${JSON.stringify(label)})`);
    if (index < 0) { report.buried[label] = { found: false }; continue; }
    const slug = label.replace(/[^A-Za-z0-9]+/g, "");
    await api("clearSelection()");
    await wide(framed.yaw, framed.pitch);
    await sleep(180);
    await shoot(`06-${slug}-off`);
    await api(`selectAtomIndex(${index}, {})`);
    await wide(framed.yaw, framed.pitch);
    await sleep(180);
    await shoot(`06-${slug}-on`);
    const t = await api("traceFrame()");
    report.buried[label] = {
      found: true,
      atoms: t.selection.atomCount,
      bonds: t.selection.bondCount,
      atomsEligible: (t.passes.find((p) => p.pass === "spheres") || {}).eligible,
      bondsEligible: (t.passes.find((p) => p.pass === "bonds") || {}).eligible,
    };
    await api("setSelectionDepthProbe('noDepthTest')");
    await wide(framed.yaw, framed.pitch);
    await sleep(150);
    await shoot(`06-${slug}-nodepth`);
    await api("setSelectionDepthProbe('none')");
  }
  await api("clearSelection()");
  await pin();

  /* --- 3. the ribbon as geometry -------------------------------------
   *
   * The selection is cleared first, and the camera is put on the region the
   * blotch was in. The blotch has to be compared with itself across five
   * views, and a residue drawn in front of it at selection radii covers the
   * region every one of them is about.
   */
  await api("clearSelection()");
  const blotch = () => api(
    `setViewpoint({yaw:${options.blotchYaw}, pitch:${options.blotchPitch}, `
    + `zoom:${options.blotchZoom}})`,
  );
  await blotch();
  await sleep(200);
  await shoot("03-0-shading");
  const modes = { 1: "unlit", 2: "normal-rgb", 3: "tangent-rgb", 4: "ring-id", 5: "winding" };
  for (const [mode, name] of Object.entries(modes)) {
    await api(`setCartoonDebug(${mode})`);
    await blotch();
    await sleep(250);
    await shoot(`03-${mode}-${name}`);
  }
  report.frames = await api("getCartoonFrames({limit: 16})");
  report.triangles = await api("getCartoonTriangles({limit: 16})");
  report.shading = await api("getCartoonShading()");
  await api("setCartoonDebug(0)");
  await blotch();
  await sleep(250);
  report.histogram = await api("getCanvasHistogram()");
  await shoot("04-shading-normal");

  process.stdout.write(JSON.stringify(report, null, 2) + "\n");
} finally {
  try { chrome.kill("SIGTERM"); } catch {}
  await sleep(250);
  try { chrome.kill("SIGKILL"); } catch {}
  await rm(profile, { recursive: true, force: true }).catch(() => {});
}
