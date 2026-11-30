#!/usr/bin/env node
/**
 * Measure the real renderer, from outside it.
 *
 * The rule this file exists to keep is the one the work order states first:
 * measure before altering. That is only worth anything if the *same* instrument
 * reads the old renderer and the new one, so nothing here reaches into viewer
 * internals or asks the page for a number it computed about itself. Everything
 * is wrapped from the outside, before the document runs, through the Chrome
 * DevTools Protocol:
 *
 *   - `requestAnimationFrame` is wrapped, so frame *requests* are counted
 *     whether or not the callback draws anything;
 *   - the Canvas 2D and WebGL2 draw entry points are wrapped, so a draw call is
 *     a draw call under either architecture;
 *   - buffer and texture bytes are accumulated at `bufferData`/`texImage2D`;
 *   - GPU load comes from `nvidia-smi pmon`, which reports the *graphics*
 *     engine per process. `nvidia-smi --query-compute-apps` reports CUDA only
 *     and shows a WebGL page as absent, which is how a renderer pinning a card
 *     at 35% can look like it is using no GPU at all.
 *   - RSS comes from `/proc/<pid>/smaps_rollup` per process, because a browser
 *     is not one process and the renderer's heap is not where the buffers live.
 *
 * Usage:
 *   node tools/probe_renderer.mjs --url <file://...> --scene <path.json>
 *                                 --scenario idle|rotate|zoom|select|highlight|represent
 *                                 [--seconds 4] [--json]
 */

import { spawn, execFile } from "node:child_process";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

/* ------------------------------------------------------------------ options */

function parseArgs(argv) {
  const out = {
    url: null,
    scene: null,
    geometry: null,
    scenario: "idle",
    seconds: 4,
    settle: 1.5,
    json: false,
    headed: process.env.DISPLAY ? true : false,
    label: null,
  };
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i];
    if (key === "--json") out.json = true;
    else if (key === "--headless") out.headed = false;
    else if (key === "--headed") out.headed = true;
    else if (key.startsWith("--")) out[key.slice(2)] = argv[++i];
  }
  out.seconds = Number(out.seconds);
  out.settle = Number(out.settle);
  return out;
}

/* --------------------------------------------------------------- CDP client */

class CDP {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    this.handlers = new Map();
    ws.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id && this.pending.has(message.id)) {
        const { resolve, reject } = this.pending.get(message.id);
        this.pending.delete(message.id);
        if (message.error) reject(new Error(JSON.stringify(message.error)));
        else resolve(message.result);
      } else if (message.method) {
        (this.handlers.get(message.method) || []).forEach((fn) => fn(message.params));
      }
    });
  }

  static async connect(url) {
    const ws = new WebSocket(url);
    await new Promise((resolve, reject) => {
      ws.addEventListener("open", resolve, { once: true });
      ws.addEventListener("error", reject, { once: true });
    });
    return new CDP(ws);
  }

  send(method, params = {}, sessionId = undefined) {
    const id = ++this.id;
    const payload = { id, method, params };
    if (sessionId) payload.sessionId = sessionId;
    this.ws.send(JSON.stringify(payload));
    return new Promise((resolve, reject) =>
      this.pending.set(id, { resolve, reject }),
    );
  }

  on(method, handler) {
    if (!this.handlers.has(method)) this.handlers.set(method, []);
    this.handlers.get(method).push(handler);
  }

  close() {
    this.ws.close();
  }
}

/* ------------------------------------------------------- the injected probe */

/**
 * Installed with `Page.addScriptToEvaluateOnNewDocument`, so it is in place
 * before a single line of the viewer runs. It wraps; it never reads viewer
 * state. `__titan_probe__` is only ever created by this file.
 */
const PROBE_SOURCE = String.raw`
(() => {
  const probe = {
    rafRequests: 0,
    framesEntered: 0,
    drawCalls: 0,
    instancedDrawCalls: 0,
    instancesDrawn: 0,
    verticesDrawn: 0,
    arcFills: 0,
    strokes: 0,
    bufferUploads: 0,
    bufferBytes: 0,
    subBufferUploads: 0,
    subBufferBytes: 0,
    textureUploads: 0,
    textureBytes: 0,
    programs: 0,
    readPixels: 0,
    framebufferBinds: 0,
    cpuFrameMsTotal: 0,
    cpuFrameMsMax: 0,
    firstPaintAt: null,
    contexts: [],
    marks: {},
    since: performance.now(),
  };
  window.__titan_probe__ = probe;

  probe.reset = () => {
    for (const key of Object.keys(probe)) {
      if (typeof probe[key] === "number" && key !== "firstPaintAt") probe[key] = 0;
    }
    probe.since = performance.now();
  };

  const raf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (callback) => {
    probe.rafRequests++;
    return raf((now) => {
      probe.framesEntered++;
      const t0 = performance.now();
      try {
        callback(now);
      } finally {
        const dt = performance.now() - t0;
        probe.cpuFrameMsTotal += dt;
        if (dt > probe.cpuFrameMsMax) probe.cpuFrameMsMax = dt;
        if (probe.firstPaintAt === null && probe.drawCalls > 0) {
          probe.firstPaintAt = performance.now();
        }
      }
    });
  };

  /* --- Canvas 2D: a fill or a stroke is one draw call, same as a GL draw. --- */
  const c2d = window.CanvasRenderingContext2D && CanvasRenderingContext2D.prototype;
  if (c2d) {
    for (const name of ["fill", "stroke", "fillRect", "strokeRect", "fillText", "drawImage"]) {
      const original = c2d[name];
      if (!original) continue;
      c2d[name] = function (...args) {
        probe.drawCalls++;
        if (name === "fill") probe.arcFills++;
        if (name === "stroke") probe.strokes++;
        return original.apply(this, args);
      };
    }
  }

  /* --- WebGL / WebGL2 --- */
  function instrumentGL(proto, version) {
    if (!proto) return;
    const draws = [
      "drawArrays", "drawElements",
      "drawArraysInstanced", "drawElementsInstanced",
      "drawRangeElements",
    ];
    for (const name of draws) {
      const original = proto[name];
      if (!original) continue;
      proto[name] = function (...args) {
        probe.drawCalls++;
        if (name.endsWith("Instanced")) {
          probe.instancedDrawCalls++;
          probe.instancesDrawn += Number(args[args.length - 1]) || 0;
          probe.verticesDrawn += (Number(args[2]) || 0) * (Number(args[args.length - 1]) || 0);
        } else {
          probe.verticesDrawn += Number(args[2]) || 0;
        }
        return original.apply(this, args);
      };
    }
    const bufferData = proto.bufferData;
    if (bufferData) {
      proto.bufferData = function (target, source, ...rest) {
        probe.bufferUploads++;
        const bytes = typeof source === "number"
          ? source
          : (source && source.byteLength) || 0;
        probe.bufferBytes += bytes;
        return bufferData.call(this, target, source, ...rest);
      };
    }
    const bufferSubData = proto.bufferSubData;
    if (bufferSubData) {
      proto.bufferSubData = function (target, offset, source, ...rest) {
        probe.subBufferUploads++;
        probe.subBufferBytes += (source && source.byteLength) || 0;
        return bufferSubData.call(this, target, offset, source, ...rest);
      };
    }
    for (const name of ["texImage2D", "texSubImage2D"]) {
      const original = proto[name];
      if (!original) continue;
      proto[name] = function (...args) {
        probe.textureUploads++;
        const last = args[args.length - 1];
        if (last && last.byteLength) probe.textureBytes += last.byteLength;
        return original.apply(this, args);
      };
    }
    const readPixels = proto.readPixels;
    if (readPixels) {
      proto.readPixels = function (...args) {
        probe.readPixels++;
        return readPixels.apply(this, args);
      };
    }
    const bindFramebuffer = proto.bindFramebuffer;
    if (bindFramebuffer) {
      proto.bindFramebuffer = function (target, fb) {
        if (fb) probe.framebufferBinds++;
        return bindFramebuffer.call(this, target, fb);
      };
    }
    const linkProgram = proto.linkProgram;
    if (linkProgram) {
      proto.linkProgram = function (...args) {
        probe.programs++;
        return linkProgram.apply(this, args);
      };
    }
  }
  instrumentGL(window.WebGLRenderingContext && WebGLRenderingContext.prototype, 1);
  instrumentGL(window.WebGL2RenderingContext && WebGL2RenderingContext.prototype, 2);

  /* --- which context the page actually took --- */
  const getContext = HTMLCanvasElement.prototype.getContext;
  HTMLCanvasElement.prototype.getContext = function (type, ...rest) {
    const context = getContext.call(this, type, ...rest);
    if (context) {
      const entry = { type, width: this.width, height: this.height };
      if (type === "webgl2" || type === "webgl") {
        try {
          const info = context.getExtension("WEBGL_debug_renderer_info");
          entry.vendor = info ? context.getParameter(info.UNMASKED_VENDOR_WEBGL)
                              : context.getParameter(context.VENDOR);
          entry.renderer = info ? context.getParameter(info.UNMASKED_RENDERER_WEBGL)
                                : context.getParameter(context.RENDERER);
          entry.glVersion = context.getParameter(context.VERSION);
          entry.shadingLanguage = context.getParameter(context.SHADING_LANGUAGE_VERSION);
          entry.maxTextureSize = context.getParameter(context.MAX_TEXTURE_SIZE);
          entry.timerQuery = !!(context.getExtension("EXT_disjoint_timer_query_webgl2")
                             || context.getExtension("EXT_disjoint_timer_query"));
        } catch (err) { entry.error = String(err); }
      }
      probe.contexts.push(entry);
    }
    return context;
  };
})();
`;

/* ------------------------------------------------------------- host sampling */

/**
 * Every descendant of `rootPid`, from one snapshot of the whole process table.
 *
 * Walking with repeated `ps --ppid` calls missed Chrome's GPU process: it is
 * reparented under a zygote whose own parent is the browser, and each `ps`
 * invocation raced the tree it was trying to describe. One snapshot, then the
 * closure computed in memory, cannot race and cannot miss a generation — and
 * the GPU process is the one whose absence made this probe report `null` for
 * GPU while `nvidia-smi` was listing it by name.
 */
async function processTree(rootPid) {
  const { stdout } = await execFileAsync("ps", ["-eo", "pid=,ppid=,rss=,args="], {
    maxBuffer: 8 * 1024 * 1024,
  }).catch(() => ({ stdout: "" }));

  const all = new Map();
  const children = new Map();
  for (const line of stdout.split("\n")) {
    const match = line.trim().match(/^(\d+)\s+(\d+)\s+(\d+)\s+(.*)$/);
    if (!match) continue;
    const pid = Number(match[1]);
    const ppid = Number(match[2]);
    const args = match[4];
    const typeMatch = args.match(/--type=([\w-]+)/);
    all.set(pid, {
      pid, ppid, rssKb: Number(match[3]),
      kind: typeMatch ? typeMatch[1] : "browser",
    });
    if (!children.has(ppid)) children.set(ppid, []);
    children.get(ppid).push(pid);
  }

  const out = [];
  const queue = [rootPid];
  const seen = new Set();
  while (queue.length) {
    const pid = queue.shift();
    if (seen.has(pid)) continue;
    seen.add(pid);
    if (all.has(pid)) out.push(all.get(pid));
    for (const child of children.get(pid) || []) queue.push(child);
  }
  return out;
}

function smapsRollup(pid) {
  try {
    const text = readFileSync(`/proc/${pid}/smaps_rollup`, "utf8");
    const grab = (key) => {
      const match = text.match(new RegExp(`^${key}:\\s+(\\d+) kB`, "m"));
      return match ? Number(match[1]) : 0;
    };
    return { rssKb: grab("Rss"), pssKb: grab("Pss"), privateKb: grab("Private_Clean") + grab("Private_Dirty") };
  } catch {
    return null;
  }
}

/**
 * Graphics-engine utilisation per process.
 *
 * `-s um` asks for utilisation *and* memory; the `G` rows are graphics clients,
 * which is the only place a WebGL page appears. A probe that reads
 * `--query-compute-apps` instead sees nothing and concludes the renderer is
 * idle while it is not.
 */
async function gpuSample(pids, seconds) {
  const wanted = new Set(pids);
  const count = Math.max(2, Math.round(seconds));

  // `dmon` is the whole device, `pmon` is per process. Both are needed and
  // neither substitutes for the other: a Canvas 2D page rasterises on the CPU
  // and then hands a full-window bitmap to the compositor every frame, so its
  // cost lands in the X server rather than in the page's own GPU process.
  // Reading only the page's process would report that as free.
  const [pmon, dmon] = await Promise.all([
    execFileAsync("nvidia-smi", ["pmon", "-c", String(count), "-s", "um"],
      { timeout: (count + 10) * 1000 }).catch(() => ({ stdout: "" })),
    execFileAsync("nvidia-smi", ["dmon", "-c", String(count), "-s", "u"],
      { timeout: (count + 10) * 1000 }).catch(() => ({ stdout: "" })),
  ]);

  const mine = [];
  const server = [];
  for (const line of pmon.stdout.split("\n")) {
    if (!line.trim() || line.trim().startsWith("#")) continue;
    const parts = line.trim().split(/\s+/);
    const pid = Number(parts[1]);
    const sm = parts[3] === "-" ? 0 : Number(parts[3]);
    const fb = parts[9] === "-" ? 0 : Number(parts[9]);
    const command = parts[parts.length - 1] || "";
    if (wanted.has(pid)) mine.push({ pid, sm, fb });
    else if (/^Xorg|^Xwayland|^gnome-shell/.test(command)) server.push({ pid, sm, fb });
  }

  const device = [];
  for (const line of dmon.stdout.split("\n")) {
    if (!line.trim() || line.trim().startsWith("#")) continue;
    const parts = line.trim().split(/\s+/);
    const sm = parts[1] === "-" ? 0 : Number(parts[1]);
    if (Number.isFinite(sm)) device.push(sm);
  }

  const stat = (values) => values.length
    ? {
        mean: Number((values.reduce((a, b) => a + b, 0) / values.length).toFixed(2)),
        max: Math.max(...values),
      }
    : { mean: null, max: null };

  return {
    process_sm: stat(mine.map((s) => s.sm)),
    process_fb_mb_max: mine.length ? Math.max(...mine.map((s) => s.fb)) : null,
    display_server_sm: stat(server.map((s) => s.sm)),
    device_sm: stat(device),
    process_samples: mine.length,
    // Named so nobody reads a device figure as this renderer's cost. Other
    // clients share the card; `device_sm` includes them.
    note: "process_sm is this browser tree only; device_sm includes every GPU client",
  };
}

/* ------------------------------------------------------------------ scenarios */

/**
 * Every scenario drives the page the way a user would: real input events
 * through `Input.dispatchMouseEvent`, never a call into page code. A scenario
 * that pokes a viewer function measures the function, not the renderer.
 */
const SCENARIOS = {
  async idle(cdp, session) {
    // Nothing. The claim under test is that a still scene stops drawing.
  },
  async rotate(cdp, session, { seconds }) {
    const steps = Math.round(seconds * 40);
    await mouse(cdp, session, "mousePressed", 500, 400);
    for (let i = 0; i < steps; i++) {
      const x = 500 + Math.round(140 * Math.sin((i / steps) * Math.PI * 4));
      const y = 400 + Math.round(70 * Math.cos((i / steps) * Math.PI * 4));
      await mouse(cdp, session, "mouseMoved", x, y);
      await sleep((seconds * 1000) / steps);
    }
    await mouse(cdp, session, "mouseReleased", 500, 400);
  },
  async zoom(cdp, session, { seconds }) {
    const steps = Math.round(seconds * 20);
    for (let i = 0; i < steps; i++) {
      await cdp.send("Input.dispatchMouseEvent", {
        type: "mouseWheel", x: 500, y: 400,
        deltaX: 0, deltaY: i % 2 === 0 ? -120 : 120,
      }, session);
      await sleep((seconds * 1000) / steps);
    }
  },
  async select(cdp, session, { seconds }) {
    const steps = Math.round(seconds * 6);
    for (let i = 0; i < steps; i++) {
      const x = 440 + ((i * 37) % 160);
      const y = 340 + ((i * 53) % 140);
      await mouse(cdp, session, "mousePressed", x, y);
      await mouse(cdp, session, "mouseReleased", x, y);
      await sleep((seconds * 1000) / steps);
    }
  },
  async hover(cdp, session, { seconds }) {
    const steps = Math.round(seconds * 60);
    for (let i = 0; i < steps; i++) {
      await mouse(cdp, session, "mouseMoved", 440 + ((i * 7) % 180), 340 + ((i * 11) % 150));
      await sleep((seconds * 1000) / steps);
    }
  },
};

async function mouse(cdp, session, type, x, y) {
  return cdp.send("Input.dispatchMouseEvent", {
    type, x, y, button: "left", buttons: type === "mouseMoved" ? 1 : 1, clickCount: 1,
  }, session);
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/* ----------------------------------------------------------------- the run */

async function main() {
  const options = parseArgs(process.argv.slice(2));
  if (!options.url) {
    console.error("--url is required");
    process.exit(2);
  }

  const profile = await mkdtemp(join(tmpdir(), "titan-probe-"));
  const port = 9222 + Math.floor(Math.random() * 500);
  const args = [
    `--remote-debugging-port=${port}`,
    `--user-data-dir=${profile}`,
    "--no-first-run", "--no-default-browser-check",
    "--disable-extensions", "--disable-background-networking",
    "--window-size=1000,800",
    "--allow-file-access-from-files",
    "--enable-unsafe-webgpu",
    "--ignore-gpu-blocklist",
    "--enable-gpu-rasterization",
    "about:blank",
  ];
  if (!options.headed) args.unshift("--headless=new", "--use-angle=gl");

  const chrome = spawn("/usr/bin/google-chrome", args, {
    stdio: "ignore",
    detached: false,
    env: { ...process.env },
  });

  const cleanup = async () => {
    try { chrome.kill("SIGTERM"); } catch {}
    await sleep(300);
    try { chrome.kill("SIGKILL"); } catch {}
    await rm(profile, { recursive: true, force: true }).catch(() => {});
  };

  try {
    // Wait for the debugging endpoint.
    let target = null;
    for (let i = 0; i < 100; i++) {
      try {
        const response = await fetch(`http://127.0.0.1:${port}/json/version`);
        target = await response.json();
        break;
      } catch { await sleep(120); }
    }
    if (!target) throw new Error("Chrome did not open a debugging port");

    const cdp = await CDP.connect(target.webSocketDebuggerUrl);
    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true });

    await cdp.send("Page.enable", {}, sessionId);
    await cdp.send("Runtime.enable", {}, sessionId);
    await cdp.send("Performance.enable", {}, sessionId);
    await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: PROBE_SOURCE }, sessionId);

    const navigateStart = Date.now();
    await cdp.send("Page.navigate", { url: options.url }, sessionId);
    await new Promise((resolve) => {
      const timer = setTimeout(resolve, 30000);
      cdp.on("Page.loadEventFired", () => { clearTimeout(timer); resolve(); });
    });

    // Hand the scene over the same way the shell does, then wait for atoms.
    //
    // Two routes, measured identically. `--scene` is the object contract the
    // old renderer took; `--geometry` is the typed-array payload. Same probe,
    // same counters, so the difference between them is the format and not the
    // instrument.
    let sceneBytes = 0;
    let sceneLoadMs = null;
    const payloadPath = options.geometry || options.scene;
    if (payloadPath) {
      const text = await readFile(payloadPath, "utf8");
      sceneBytes = Buffer.byteLength(text);
      const command = options.geometry ? "load_geometry" : "load_scene";
      const key = options.geometry ? "geometry" : "scene";
      const t0 = Date.now();
      await cdp.send("Runtime.evaluate", {
        expression: `(() => {
          window.__titan_payload__ = ${text};
          window.postMessage({
            channel: 'titan/orbit', protocol_version: 1,
            command: '${command}', params: { ${key}: window.__titan_payload__ },
            correlation_id: null,
          }, '*');
          return true;
        })()`,
        awaitPromise: false, returnByValue: true,
      }, sessionId);
      // Wait until something is on screen.
      for (let i = 0; i < 300; i++) {
        const { result } = await cdp.send("Runtime.evaluate", {
          expression: "window.__titan_probe__ ? window.__titan_probe__.drawCalls : 0",
          returnByValue: true,
        }, sessionId);
        if (Number(result.value) > 0) break;
        await sleep(100);
      }
      sceneLoadMs = Date.now() - t0;
    }

    const firstFrame = await cdp.send("Runtime.evaluate", {
      expression: `(() => {
        const p = window.__titan_probe__;
        return JSON.stringify({
          firstPaintAt: p.firstPaintAt,
          contexts: p.contexts,
          navigationStart: performance.timeOrigin,
        });
      })()`,
      returnByValue: true,
    }, sessionId);
    const startup = JSON.parse(firstFrame.result.value);

    await sleep(options.settle * 1000);

    // Zero the counters, then run the scenario and sample the host in parallel.
    await cdp.send("Runtime.evaluate", {
      expression: "window.__titan_probe__.reset(); true", returnByValue: true,
    }, sessionId);

    const tree = await processTree(chrome.pid);
    const pids = tree.map((row) => row.pid);
    const gpuPromise = gpuSample(pids, options.seconds);

    const wall0 = Date.now();
    const scenario = SCENARIOS[options.scenario];
    if (!scenario) throw new Error(`unknown scenario: ${options.scenario}`);
    const driver = scenario(cdp, sessionId, options);
    await Promise.all([driver, sleep(options.seconds * 1000)]);
    const wallMs = Date.now() - wall0;

    const { result } = await cdp.send("Runtime.evaluate", {
      expression: `JSON.stringify(window.__titan_probe__, (k, v) => typeof v === 'function' ? undefined : v)`,
      returnByValue: true,
    }, sessionId);
    const counters = JSON.parse(result.value);
    const gpu = await gpuPromise;

    const metrics = await cdp.send("Performance.getMetrics", {}, sessionId);
    const byName = Object.fromEntries(metrics.metrics.map((m) => [m.name, m.value]));

    const finalTree = await processTree(chrome.pid);
    const memory = finalTree.map((row) => ({
      kind: row.kind,
      pid: row.pid,
      ...(smapsRollup(row.pid) || { rssKb: row.rssKb }),
    }));
    const totalRssMb = Number(
      (memory.reduce((sum, m) => sum + (m.rssKb || 0), 0) / 1024).toFixed(1),
    );

    const seconds = wallMs / 1000;
    const report = {
      label: options.label || `${options.scenario}`,
      scenario: options.scenario,
      url: options.url,
      scene: payloadPath,
      route: options.geometry ? "geometry" : "scene",
      scene_bytes: sceneBytes,
      scene_load_ms: sceneLoadMs,
      first_visible_frame_ms:
        startup.firstPaintAt === null ? null : Math.round(startup.firstPaintAt),
      renderer: startup.contexts,
      seconds: Number(seconds.toFixed(2)),
      raf_requests: counters.rafRequests,
      frames_entered: counters.framesEntered,
      fps: Number((counters.framesEntered / seconds).toFixed(1)),
      draw_calls: counters.drawCalls,
      draw_calls_per_second: Number((counters.drawCalls / seconds).toFixed(1)),
      draw_calls_per_frame: counters.framesEntered
        ? Number((counters.drawCalls / counters.framesEntered).toFixed(1)) : 0,
      instanced_draw_calls: counters.instancedDrawCalls,
      instances_drawn: counters.instancesDrawn,
      arc_fills: counters.arcFills,
      strokes: counters.strokes,
      buffer_uploads: counters.bufferUploads,
      buffer_bytes: counters.bufferBytes,
      sub_buffer_uploads: counters.subBufferUploads,
      sub_buffer_bytes: counters.subBufferBytes,
      texture_uploads: counters.textureUploads,
      texture_bytes: counters.textureBytes,
      readpixels: counters.readPixels,
      framebuffer_binds: counters.framebufferBinds,
      cpu_frame_ms_mean: counters.framesEntered
        ? Number((counters.cpuFrameMsTotal / counters.framesEntered).toFixed(2)) : 0,
      cpu_frame_ms_max: Number(counters.cpuFrameMsMax.toFixed(2)),
      js_heap_mb: Number(((byName.JSHeapUsedSize || 0) / 1048576).toFixed(1)),
      rss_total_mb: totalRssMb,
      rss_by_process: memory,
      gpu,
    };

    cdp.close();
    if (options.json) process.stdout.write(JSON.stringify(report, null, 2) + "\n");
    else printHuman(report);
  } finally {
    await cleanup();
  }
}

function printHuman(report) {
  const gl = report.renderer.find((c) => c.type === "webgl2" || c.type === "webgl");
  const kind = gl ? gl.type : (report.renderer[0] && report.renderer[0].type) || "none";
  console.log(`── ${report.label} ─────────────────────────────`);
  console.log(`renderer            ${kind}${gl ? ` · ${gl.renderer}` : ""}`);
  console.log(`scene bytes         ${(report.scene_bytes / 1048576).toFixed(2)} MB`);
  console.log(`first visible frame ${report.first_visible_frame_ms} ms`);
  console.log(`raf requests        ${report.raf_requests} over ${report.seconds}s`);
  console.log(`fps                 ${report.fps}`);
  console.log(`draw calls          ${report.draw_calls} (${report.draw_calls_per_frame}/frame)`);
  console.log(`cpu frame ms        mean ${report.cpu_frame_ms_mean} · max ${report.cpu_frame_ms_max}`);
  console.log(`buffer bytes        ${(report.buffer_bytes / 1048576).toFixed(2)} MB`);
  console.log(`js heap             ${report.js_heap_mb} MB`);
  console.log(`rss total           ${report.rss_total_mb} MB`);
  console.log(`gpu sm% (browser)   mean ${report.gpu.process_sm.mean} · max ${report.gpu.process_sm.max}`);
  console.log(`gpu sm% (display)   mean ${report.gpu.display_server_sm.mean} · max ${report.gpu.display_server_sm.max}`);
  console.log(`gpu sm% (device)    mean ${report.gpu.device_sm.mean} · max ${report.gpu.device_sm.max}`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
