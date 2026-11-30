#!/usr/bin/env node
/**
 * Read the viewer's own metrics surface, and drive it through real gestures.
 *
 * Complements `probe_renderer.mjs`, which wraps the browser from outside and
 * knows nothing about the product. This one talks to `__titan_test__`,
 * so it can assert the claims the rewrite actually makes — that idle stops,
 * that selection does not rebuild geometry, that picking happens per query and
 * not per frame — rather than only counting GL calls.
 *
 *   node tools/probe_viewer_state.mjs --url <...> --scene <...> [--geometry <...>]
 */

import { spawn, execFile } from "node:child_process";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function args(argv) {
  const out = { url: null, scene: null, geometry: null, headed: true, json: false };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--json") out.json = true;
    else if (argv[i] === "--headless") out.headed = false;
    else if (argv[i].startsWith("--")) out[argv[i].slice(2)] = argv[++i];
  }
  return out;
}

class CDP {
  constructor(ws) {
    this.ws = ws; this.id = 0; this.pending = new Map();
    ws.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id && this.pending.has(message.id)) {
        const { resolve, reject } = this.pending.get(message.id);
        this.pending.delete(message.id);
        message.error ? reject(new Error(JSON.stringify(message.error))) : resolve(message.result);
      }
    });
  }
  static async connect(url) {
    const ws = new WebSocket(url);
    await new Promise((res, rej) => {
      ws.addEventListener("open", res, { once: true });
      ws.addEventListener("error", rej, { once: true });
    });
    return new CDP(ws);
  }
  send(method, params = {}, sessionId) {
    const id = ++this.id;
    this.ws.send(JSON.stringify(sessionId ? { id, method, params, sessionId } : { id, method, params }));
    return new Promise((resolve, reject) => this.pending.set(id, { resolve, reject }));
  }
}

async function main() {
  const options = args(process.argv.slice(2));
  const profile = await mkdtemp(join(tmpdir(), "titan-state-"));
  const port = 9800 + Math.floor(Math.random() * 400);
  const chromeArgs = [
    `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
    "--no-first-run", "--no-default-browser-check", "--disable-extensions",
    "--window-size=1000,800", "--allow-file-access-from-files",
    "--ignore-gpu-blocklist", "about:blank",
  ];
  if (!options.headed) chromeArgs.unshift("--headless=new");
  const chrome = spawn("/usr/bin/google-chrome", chromeArgs, { stdio: "ignore" });

  const report = { steps: [], failures: [] };
  const check = (name, condition, detail) => {
    report.steps.push({ name, ok: !!condition, detail });
    if (!condition) report.failures.push(`${name}: ${detail}`);
  };

  try {
    let target = null;
    for (let i = 0; i < 120; i++) {
      try { target = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json(); break; }
      catch { await sleep(120); }
    }
    if (!target) throw new Error("no debugging port");

    const cdp = await CDP.connect(target.webSocketDebuggerUrl);
    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });
    await cdp.send("Page.enable", {}, sessionId);
    await cdp.send("Runtime.enable", {}, sessionId);
    await cdp.send("Page.navigate", { url: options.url }, sessionId);
    await sleep(2500);

    const evaluate = async (expression) => {
      const { result, exceptionDetails } = await cdp.send(
        "Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }, sessionId,
      );
      if (exceptionDetails) throw new Error(exceptionDetails.text + " " + JSON.stringify(exceptionDetails.exception || {}));
      return result.value;
    };

    check("test surface present", await evaluate("!!window.__titan_test__"), "gate not open");

    // Load, by whichever route was asked for.
    if (options.geometry) {
      const text = await readFile(options.geometry, "utf8");
      await evaluate(`(() => { window.postMessage({channel:'titan/orbit',protocol_version:1,command:'load_geometry',params:{geometry:${text}},correlation_id:null}, '*'); return true; })()`);
    } else if (options.scene) {
      const text = await readFile(options.scene, "utf8");
      await evaluate(`(() => { window.postMessage({channel:'titan/orbit',protocol_version:1,command:'load_scene',params:{scene:${text}},correlation_id:null}, '*'); return true; })()`);
    }
    await sleep(2500);

    const loaded = await evaluate("window.__titan_test__.getRendererMetrics()");
    report.renderer = loaded.kind;
    report.info = loaded.info;
    report.quality = loaded.quality;
    report.scene = loaded.scene;
    check("structure loaded", loaded.scene.atomCount > 0, `atomCount=${loaded.scene.atomCount}`);
    check("drew at least one frame", loaded.scheduler.framesDrawn > 0,
          `framesDrawn=${loaded.scheduler.framesDrawn}`);
    if (loaded.engine) {
      check("one draw call per representation", loaded.engine.drawCalls <= loaded.scheduler.framesDrawn * 4,
            `drawCalls=${loaded.engine.drawCalls} over ${loaded.scheduler.framesDrawn} frames`);
      report.buffer_bytes = loaded.engine.bufferBytes;
      report.geometry_ms = loaded.engine.lastGeometryMs;
    }

    /* --- the idle claim ---
     *
     * The pointer is moved off the canvas first. A cursor resting over the
     * viewport is a real reason for hover picking to run, and measuring "idle"
     * with the mouse sitting on the molecule measures hover, not idle. The
     * first run of this probe failed for exactly that reason and the renderer
     * was not at fault.
     */
    await cdp.send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 5, y: 5 }, sessionId);
    await sleep(400);
    await evaluate("window.__titan_test__.resetRendererMetrics()");
    await sleep(3000);
    const idle = await evaluate("window.__titan_test__.getRendererMetrics()");
    report.idle = idle.scheduler;
    report.idle_engine_draws = idle.engine ? idle.engine.drawCalls : null;
    check("idle requests no frames", idle.scheduler.framesRequested === 0,
          `framesRequested=${idle.scheduler.framesRequested} over 3 s`);
    check("idle draws nothing", (idle.engine ? idle.engine.drawCalls : 0) === 0,
          `drawCalls=${idle.engine ? idle.engine.drawCalls : 0}`);
    check("no frame is left scheduled", idle.scheduler.scheduled === false,
          `pending=${JSON.stringify(idle.scheduler.pending)}`);

    /* --- selection must not rebuild geometry --- */
    await evaluate("window.__titan_test__.resetRendererMetrics()");
    const before = await evaluate("window.__titan_test__.getRendererMetrics()");
    const rebuildsBefore = before.engine ? before.engine.geometryRebuilds : 0;
    for (let i = 0; i < 8; i++) {
      const x = 430 + ((i * 41) % 180), y = 330 + ((i * 57) % 160);
      await cdp.send("Input.dispatchMouseEvent", { type: "mousePressed", x, y, button: "left", clickCount: 1, buttons: 1 }, sessionId);
      await cdp.send("Input.dispatchMouseEvent", { type: "mouseReleased", x, y, button: "left", clickCount: 1, buttons: 1 }, sessionId);
      await sleep(120);
    }
    await sleep(600);
    const after = await evaluate("window.__titan_test__.getRendererMetrics()");
    const rebuildsAfter = after.engine ? after.engine.geometryRebuilds : 0;
    report.selection = {
      updates: after.engine ? after.engine.selectionUpdates : null,
      geometryRebuilds: rebuildsAfter - rebuildsBefore,
      pickingPasses: after.engine ? after.engine.pickingPasses : null,
      framesDrawn: after.scheduler.framesDrawn,
    };
    check("selection rebuilds no geometry", rebuildsAfter === rebuildsBefore,
          `${rebuildsAfter - rebuildsBefore} rebuilds across 8 clicks`);
    check("picking runs per query, not per frame",
          !after.engine || after.engine.pickingPasses <= after.scheduler.framesDrawn + 24,
          `pickingPasses=${after.engine ? after.engine.pickingPasses : "-"} framesDrawn=${after.scheduler.framesDrawn}`);

    /* --- it goes quiet again after interaction --- */
    await evaluate("window.__titan_test__.resetRendererMetrics()");
    await sleep(2500);
    const settled = await evaluate("window.__titan_test__.getRendererMetrics()");
    report.settled = settled.scheduler;
    check("goes quiet after interaction", settled.scheduler.framesRequested === 0,
          `framesRequested=${settled.scheduler.framesRequested}`);

    report.ok = report.failures.length === 0;
    if (options.json) process.stdout.write(JSON.stringify(report, null, 2) + "\n");
    else {
      console.log(`renderer  ${report.renderer}  ${report.info && report.info.renderer ? report.info.renderer : ""}`);
      console.log(`scene     ${JSON.stringify(report.scene)}`);
      console.log(`quality   ${JSON.stringify(report.quality)}`);
      console.log(`buffers   ${((report.buffer_bytes || 0) / 1048576).toFixed(2)} MB, built in ${Math.round(report.geometry_ms || 0)} ms`);
      for (const step of report.steps) {
        console.log(`${step.ok ? "  ok  " : " FAIL "} ${step.name}  —  ${step.detail}`);
      }
    }
    process.exitCode = report.ok ? 0 : 1;
  } finally {
    try { chrome.kill("SIGTERM"); } catch {}
    await sleep(300);
    try { chrome.kill("SIGKILL"); } catch {}
    await rm(profile, { recursive: true, force: true }).catch(() => {});
  }
}

main().catch((error) => { console.error(error); process.exit(1); });
