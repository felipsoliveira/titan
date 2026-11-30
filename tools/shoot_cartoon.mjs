#!/usr/bin/env node
/**
 * Capture the cartoon in named states, for looking at.
 *
 * Counters say a mesh has 3856 triangles and no degenerate ones. They say
 * nothing about whether the arrowhead points the right way, whether the ribbon
 * takes a half-turn between two residues, or whether a face is inside out. The
 * only way to know those is to look, and the only way to *keep* knowing is to
 * be able to look again the same way.
 *
 * Every shot is deterministic: the camera is set explicitly, never left where
 * a previous gesture put it.
 *
 *   node tools/shoot_cartoon.mjs --geometry g.json --out /tmp/shots --plan sheet
 */

import { spawn } from "node:child_process";
import { readFile, writeFile, mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function args(argv) {
  const out = {
    geometry: null, out: "/tmp/titan-cartoon", plan: "all",
    url: "file:///home/girias/projects/MDsimplify/viewer/index.html?titan-test-api=1",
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

const profile = await mkdtemp(join(tmpdir(), "titan-shot-"));
const port = 9300 + Math.floor(Math.random() * 200);
const chromeArgs = [
  `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--no-default-browser-check", "--disable-extensions",
  "--window-size=1100,850", "--allow-file-access-from-files",
  "--ignore-gpu-blocklist", "--hide-scrollbars", "about:blank",
];
if (!options.headed) chromeArgs.unshift("--headless=new");
const chrome = spawn("/usr/bin/google-chrome", chromeArgs, { stdio: "ignore" });

const report = { shots: [], stats: {}, console: [] };

try {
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
      throw new Error(JSON.stringify(result.exceptionDetails).slice(0, 600));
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

  // **The renderer must be the one under test.** A silent Canvas 2D fallback
  // produces a picture, and every shot below would be of the wrong renderer.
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
  await sleep(1200);
  report.stats = await api("getCartoonStats()");

  // Explicit and instant. `set_view` is about original/prepared, not the
  // camera; using it produced five identical "different angles".
  const view = (yaw, pitch, zoom) =>
    api(`setViewpoint({yaw:${yaw}, pitch:${pitch}, zoom:${zoom}})`);

  const shoot = async (name) => {
    await sleep(650);
    report.cameras = report.cameras || {};
    const cam = await api("getCameraState()");
    report.cameras[name] = { yaw: cam.yaw, pitch: cam.pitch, zoom: cam.zoom };
    await api("drawOnce()");
    await sleep(250);
    const { result } = await send("Page.captureScreenshot", { format: "png" }, S);
    const file = join(options.out, `${name}.png`);
    await writeFile(file, Buffer.from(result.data, "base64"));
    report.shots.push(name);
  };

  const plans = {
    sheet: async () => {
      await view(0, 0, 1);        await shoot("sheet-front");
      await view(1.57, 0, 1);     await shoot("sheet-side");
      await view(0, 1.4, 1);      await shoot("sheet-top");
      await view(0.6, 0.25, 2.4); await shoot("sheet-arrow-zoom");
      await view(2.6, 0.1, 2.0);  await shoot("sheet-arrow-behind");
    },
    // Selection *over the cartoon* — the flow the whole feature is for.
    // Picking works here now: the id pass renders atoms the representation
    // does not draw, so clicking the ribbon resolves to a residue.
    "selection-cartoon": async () => {
      await view(0, 0, 1.2);
      await api("setSelectionLevel('residue')");
      const targets = await api("getPickTargets(12)");
      if (!targets.length) throw new Error("cartoon mode offers nothing to pick");
      await api(`selectAtomIndex(${targets[3].sceneAtomIndex}, {})`);
      await shoot("cartoon-residue-selected");
      await view(1.2, 0.2, 2.2);
      await shoot("cartoon-residue-zoom");
      await api("clearSelection()");
      await view(0, 0, 1.2);
      await shoot("cartoon-cleared");
    },
    selection: async () => {
      await orbit("workspace_command", {
        command_id: "representation.ball_and_stick", parameters: {}, atoms: [],
      });
      await sleep(700);
      await view(0, 0, 1.2);
      await api("setSelectionLevel('atom')");
      const targets = await api("getPickTargets(12)");
      await api(`selectAtomIndex(${targets[0].sceneAtomIndex}, {})`);
      await shoot("selection-atom");
      await api("setSelectionLevel('residue')");
      await shoot("selection-residue");
      // A second residue, far away, added with the Shift behaviour.
      const other = targets[targets.length - 1];
      await api(`selectAtomIndex(${other.sceneAtomIndex}, {mode:'toggle'})`);
      await shoot("selection-two-residues");
      await api("clearSelection()");
      await shoot("selection-cleared");
    },
    fog: async () => {
      await view(0, 0, 1);
      await orbit("set_fog", { enabled: false });
      await shoot("fog-off");
      await orbit("set_fog", { enabled: true });
      await shoot("fog-on");
      await orbit("set_fog", { enabled: true, near: 5, far: 60 });
      await shoot("fog-strong");
      await view(0, 0, 2.6);
      await shoot("fog-zoomed-in");
      await view(0, 0, 0.5);
      await shoot("fog-zoomed-out");
    },
  };

  const chosen = options.plan === "all" ? Object.keys(plans) : [options.plan];
  for (const name of chosen) {
    if (plans[name]) await plans[name]();
  }

  report.idle = await (async () => {
    await api("resetRendererMetrics()");
    await sleep(2500);
    return api("getRendererMetrics()");
  })();

  process.stdout.write(JSON.stringify(report, null, 2) + "\n");
} finally {
  try { chrome.kill("SIGTERM"); } catch {}
  await sleep(250);
  try { chrome.kill("SIGKILL"); } catch {}
  await rm(profile, { recursive: true, force: true }).catch(() => {});
}
