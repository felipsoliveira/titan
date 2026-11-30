#!/usr/bin/env node
/**
 * Photograph a residue over the ribbon, through the product's own commands.
 *
 * Every step here is one a user takes: pick the residue, ask for sticks, frame
 * it. Nothing sets a camera angle — that is the point. A capture that sets its
 * own yaw and pitch photographs the *script's* judgement of where to stand and
 * says nothing about whether Frame selection lands anywhere useful, which is
 * exactly the defect these shots were first taken to show: a side chain behind
 * an opaque ribbon, marked by a row of halo rings coming through it.
 *
 *   node tools/shoot_selection.mjs --geometry g.json --residue "TRP A/43" \
 *        --out docs/selection
 *
 * Writes `<out>-marked.png` (selected, which only marks) and `<out>-sticks.png`
 * (revealed and framed), and prints the camera and the molecule's pixel count
 * for each, so a capture that came out empty says so in numbers.
 *
 * The geometry is whatever `build_geometry` writes:
 *
 *   python -c "from titan.structure.snapshot import read_snapshot; \
 *     from titan.workspace.geometry import build_geometry; \
 *     print(build_geometry(read_snapshot('FILE.pdb')).model_dump_json())" > g.json
 */

import { spawn } from "node:child_process";
import { readFile, writeFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function args(argv) {
  const out = {
    geometry: null,
    residue: "TRP A/43",
    out: "/tmp/selection",
    url: "file:///home/girias/projects/MDsimplify/viewer/index.html?titan-test-api=1",
    width: 1400,
    height: 900,
    //: How much wider than Frame selection's own distance the second shot is.
    //: Frame fills the viewport with the residue; the fold it comes out of is
    //: half the picture, so the context shot pulls back rather than re-aiming.
    context: 0.55,
    headed: false,
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--headed") out.headed = true;
    else if (argv[i].startsWith("--")) out[argv[i].slice(2)] = argv[++i];
  }
  if (!out.geometry) throw new Error("--geometry is required");
  return out;
}

const options = args(process.argv.slice(2));
const profile = await mkdtemp(join(tmpdir(), "titan-shot-"));

const chromeArgs = [
  "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--allow-file-access-from-files",
  // SwiftShader, so a capture is the same picture on a machine with no GPU.
  "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
  `--window-size=${options.width},${options.height}`, "about:blank",
];
if (!options.headed) chromeArgs.unshift("--headless=new");
const chrome = spawn("google-chrome", chromeArgs, { stdio: "ignore" });

try {
  let port = 0;
  for (let i = 0; i < 200 && !port; i++) {
    try {
      port = Number((await readFile(join(profile, "DevToolsActivePort"), "utf8")).split("\n")[0]);
    } catch { await sleep(100); }
  }
  if (!port) throw new Error("chrome never reported a debugging port");
  const { webSocketDebuggerUrl } = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();

  const ws = new WebSocket(webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r, { once: true }));
  let id = 0;
  const pending = new Map();
  ws.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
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
  await send("Emulation.setDeviceMetricsOverride", {
    width: Number(options.width), height: Number(options.height),
    deviceScaleFactor: 1, mobile: false,
  }, S);
  await send("Page.navigate", { url: options.url }, S);
  await sleep(2400);

  const ev = async (expression) => {
    const { result } = await send(
      "Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }, S,
    );
    if (result.exceptionDetails) {
      throw new Error(JSON.stringify(result.exceptionDetails).slice(0, 600));
    }
    return result.result.value;
  };
  const api = (call) => ev(`window.__titan_test__.${call}`);
  const command = (id2, atoms) => ev(
    `window.postMessage(${JSON.stringify({
      channel: "titan/orbit", protocol_version: 1,
      command: "workspace_command",
      params: { command_id: id2, parameters: {}, atoms: [] },
      correlation_id: null,
    }).replace('"atoms":[]', `"atoms":${JSON.stringify(atoms || [])}`)}, '*')`,
  );

  const geometry = await readFile(options.geometry, "utf8");
  await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'load_geometry',params:{geometry:${geometry}},correlation_id:null},'*')`);
  await sleep(1800);
  // The chrome around the viewport, out of a picture that is about the viewport.
  await ev("document.querySelectorAll('.rail,.panel,.hud,#levelHud,.legend,.strip,header,.topbar').forEach((e) => { e.style.display = 'none'; })");

  const seed = await api(`findResidueAtomIndex(${JSON.stringify(options.residue)})`);
  const index = typeof seed === "number" ? seed : (seed && seed.index);
  if (!(index >= 0)) throw new Error(`no such residue: ${options.residue}`);

  await api("setSelectionLevel('residue')");
  await api(`selectAtomIndex(${index})`);
  await sleep(500);
  const selection = await api("getSelectionState()");

  const shoot = async (name) => {
    await api("drawOnce()");
    await sleep(400);
    const { result } = await send("Page.captureScreenshot", { format: "png" }, S);
    await writeFile(`${options.out}-${name}.png`, Buffer.from(result.data, "base64"));
    const camera = await api("getCameraState()");
    const histogram = await api("getCanvasHistogram()");
    process.stdout.write(
      `${name}: ${histogram.moleculePixels} molecule px, `
      + `yaw=${camera.yaw} pitch=${camera.pitch} zoom=${camera.zoom}\n`,
    );
  };

  // 1. Selected and nothing more. Under a cartoon this marks the ribbon; it is
  //    deliberately not a picture of a residue.
  await shoot("marked");

  // 2. Sticks, then Frame. In that order, because framing reads the side chain
  //    to decide which side of it to stand on.
  await command("representation.show_sticks", selection.atoms);
  await sleep(500);
  await command("view.focus", selection.atoms);
  // The camera interpolates. Wait for it to arrive rather than for a guess.
  for (let i = 0; i < 60; i++) {
    const camera = await api("getCameraState()");
    if (Math.abs(camera.yaw - camera.target_yaw) < 1e-3
        && Math.abs(camera.zoom - camera.target_zoom) < 1e-3
        && camera.focus_settled) break;
    await sleep(120);
  }
  await shoot("sticks");

  // 3. The same view, further back, so the fold is in the frame with it.
  const camera = await api("getCameraState()");
  await api(`setViewpoint({yaw:${camera.yaw}, pitch:${camera.pitch}, zoom:${
    (camera.zoom * Number(options.context)).toFixed(4)}})`);
  await shoot("context");

  ws.close();
} finally {
  try { chrome.kill("SIGKILL"); } catch {}
  await rm(profile, { recursive: true, force: true }).catch(() => {});
}
