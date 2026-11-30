#!/usr/bin/env node
/**
 * Screenshot the viewport in a series of states.
 *
 * For looking at the result, which is the only way to judge whether a surface
 * is clean. Counters say it costs 2.44 MB and holds the frame rate; they say
 * nothing about whether it has a stair-stepped silhouette or a bright fringe
 * where the depth derivative crosses an edge.
 *
 *   node tools/shoot_viewer.mjs --geometry <payload.json> --out /tmp/shots
 */

import { spawn } from "node:child_process";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function parse(argv) {
  const out = {
    geometry: null,
    out: "/tmp/titan-shots",
    url: "file:///home/girias/projects/MDsimplify/viewer/index.html?titan-test-api=1",
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith("--")) out[argv[i].slice(2)] = argv[++i];
  }
  return out;
}

async function main() {
  const options = parse(process.argv.slice(2));
  await mkdir(options.out, { recursive: true });
  const profile = await mkdtemp(join(tmpdir(), "titan-shot-"));
  const port = 9600 + Math.floor(Math.random() * 200);

  const chrome = spawn("/usr/bin/google-chrome", [
    `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
    "--no-first-run", "--allow-file-access-from-files", "--ignore-gpu-blocklist",
    "--window-size=1100,850", "--hide-scrollbars", "about:blank",
  ], { stdio: "ignore" });

  try {
    await sleep(2500);
    const version = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
    const ws = new WebSocket(version.webSocketDebuggerUrl);
    await new Promise((r) => ws.addEventListener("open", r, { once: true }));

    let id = 0;
    const pending = new Map();
    ws.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id && pending.has(message.id)) {
        pending.get(message.id)(message.result);
        pending.delete(message.id);
      }
    });
    const send = (method, params = {}, sessionId) => {
      const i = ++id;
      ws.send(JSON.stringify(
        sessionId ? { id: i, method, params, sessionId } : { id: i, method, params },
      ));
      return new Promise((r) => pending.set(i, r));
    };

    const { targetId } = await send("Target.createTarget", { url: "about:blank" });
    const { sessionId } = await send(
      "Target.attachToTarget", { targetId, flatten: true },
    );
    await send("Runtime.enable", {}, sessionId);
    await send("Page.enable", {}, sessionId);
    await send("Page.navigate", { url: options.url }, sessionId);
    await sleep(2500);

    const ev = async (expression) =>
      (await send("Runtime.evaluate", { expression, returnByValue: true }, sessionId)).result;
    const post = (command, params) => ev(
      `window.postMessage({channel:'titan/orbit',protocol_version:1,` +
      `command:'${command}',params:${JSON.stringify(params)},correlation_id:null},'*')`,
    );

    const geometry = await readFile(options.geometry, "utf8");
    await ev(
      `window.postMessage({channel:'titan/orbit',protocol_version:1,` +
      `command:'load_geometry',params:{geometry:${geometry}},correlation_id:null},'*')`,
    );
    await sleep(2500);

    async function shot(name) {
      await ev("window.__titan_test__.drawOnce()");
      await sleep(800);
      const picture = await send("Page.captureScreenshot", { format: "png" }, sessionId);
      await writeFile(join(options.out, `${name}.png`), Buffer.from(picture.data, "base64"));
      console.log("wrote", join(options.out, `${name}.png`));
    }

    await post("workspace_command",
               { command_id: "representation.cartoon", parameters: {}, atoms: [] });
    await post("set_trace_radius", { radius: 0.5 });
    await sleep(500);

    // The real surface: a mesh the backend built. Loaded the way the shell
    // loads it, over the same Orbit command.
    if (process.env.MESH) {
      const mesh = await readFile(process.env.MESH, "utf8");
      await ev(
        `window.postMessage({channel:'titan/orbit',protocol_version:1,` +
        `command:'load_surface_mesh',params:{surface:${mesh}},correlation_id:null},'*')`,
      );
      await sleep(2500);
      await shot("mesh-opaque");
      await post("set_surface", { opacity: 0.55 });
      await sleep(900);
      await shot("mesh-translucent");
      await post("set_surface", { opacity: 1.0 });
    }

    // A sweep over the screen-space preview's parameters.
    const sweep = JSON.parse(process.env.SWEEP || "[]");
    for (const entry of sweep) {
      await post("set_surface", Object.assign({ enabled: true }, entry.options));
      await sleep(1100);
      await shot(entry.name);
    }
    const state = await ev("window.__titan_test__.getSurfaceState()");
    console.log("surface:", JSON.stringify(state.value));
  } finally {
    try { chrome.kill("SIGKILL"); } catch {}
    await rm(profile, { recursive: true, force: true }).catch(() => {});
  }
}

main().catch((error) => { console.error(error); process.exit(1); });
