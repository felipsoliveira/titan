#!/usr/bin/env node
/**
 * Drive the viewport's translation and selection with real input events.
 *
 * Every gesture below is dispatched through `Input.dispatchMouseEvent` or
 * `Input.dispatchKeyEvent`, so it goes through the same handlers a user's mouse
 * does. Nothing calls a viewer function to simulate a drag — a test that pokes
 * `panCamera` directly proves the function works and proves nothing about
 * whether Shift-drag reaches it.
 *
 * **The claim that matters most is the negative one.** "Moving the protein"
 * must move the *camera*: `atomChecksum` is a sum over every coordinate, and it
 * has to be identical before and after every gesture. On screen a translated
 * camera and translated atoms are indistinguishable; in the checksum they are
 * not.
 *
 *   node tools/probe_interaction.mjs --url <...> --geometry <...> [--json]
 */

import { spawn } from "node:child_process";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * The result schema. Bump when a consumer would have to change.
 *
 * 1 — `checks`/`passed`/`failed`/`total`, `idle.frames`, `idle.draw_calls`,
 *     `headless`, and the original `steps` list retained alongside them.
 */
const PROBE_SCHEMA_VERSION = 1;

function args(argv) {
  const out = { url: null, geometry: null, headed: true, json: false };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--json") out.json = true;
    else if (argv[i] === "--headless") out.headed = false;
    else if (argv[i].startsWith("--")) out[argv[i].slice(2)] = argv[++i];
  }
  return out;
}

async function main() {
  const options = args(process.argv.slice(2));
  const profile = await mkdtemp(join(tmpdir(), "titan-interaction-"));
  const port = 9400 + Math.floor(Math.random() * 300);
  const chromeArgs = [
    `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
    "--no-first-run", "--no-default-browser-check", "--disable-extensions",
    "--window-size=1000,800", "--allow-file-access-from-files",
    "--ignore-gpu-blocklist", "about:blank",
  ];
  if (!options.headed) chromeArgs.unshift("--headless=new");
  const chrome = spawn("/usr/bin/google-chrome", chromeArgs, { stdio: "ignore" });

  // `headless` is reported, not inferred by the consumer: the windowed run is
  // the whole point of this probe and a gate has to be able to prove it got
  // one. A headless run measures a different compositor and different picking.
  const report = { steps: [], failures: [], headless: !options.headed };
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

    const ws = new WebSocket(target.webSocketDebuggerUrl);
    await new Promise((r) => ws.addEventListener("open", r, { once: true }));
    let id = 0;
    const pending = new Map();
    const events = [];
    ws.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id && pending.has(message.id)) {
        pending.get(message.id)(message);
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

    const { result: created } = await send("Target.createTarget", { url: "about:blank" });
    const { result: attached } = await send(
      "Target.attachToTarget", { targetId: created.targetId, flatten: true },
    );
    const session = attached.sessionId;
    await send("Runtime.enable", {}, session);
    await send("Page.enable", {}, session);
    await send("Page.navigate", { url: options.url }, session);
    await sleep(2500);

    const ev = async (expression) => {
      const { result } = await send(
        "Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true }, session,
      );
      if (result.exceptionDetails) {
        throw new Error(JSON.stringify(result.exceptionDetails).slice(0, 400));
      }
      return result.result.value;
    };
    const api = (call) => ev(`window.__titan_test__.${call}`);

    const postOrbit = (command, params = {}) => ev(
      `window.postMessage(${JSON.stringify({
        channel: "titan/orbit",
        protocol_version: 1,
        command,
        params,
        correlation_id: null,
      })}, '*')`,
    );

    const sameNumber = (a, b, epsilon = 1e-3) =>
      Math.abs(Number(a) - Number(b)) <= epsilon;
    const sameVector = (a, b, epsilon = 1e-3) =>
      Array.isArray(a) && Array.isArray(b) && a.length === b.length
      && a.every((value, index) => sameNumber(value, b[index], epsilon));
    const movedVector = (a, b, epsilon = 1e-3) =>
      !sameVector(a, b, epsilon);

    async function waitCameraSettled(timeoutMs = 5000) {
      const started = Date.now();
      let camera = await api("getCameraState()");
      while (!(camera.settled && camera.focus_settled)) {
        if (Date.now() - started > timeoutMs) {
          throw new Error(
            `camera did not settle: ${JSON.stringify(camera)}`,
          );
        }
        await sleep(50);
        camera = await api("getCameraState()");
      }
      return camera;
    }

    async function resetView() {
      await postOrbit("workspace_command", {
        command_id: "view.reset",
        parameters: {},
        atoms: [],
      });
      return waitCameraSettled();
    }

    const text = await readFile(options.geometry, "utf8");
    await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'load_geometry',params:{geometry:${text}},correlation_id:null},'*')`);
    await sleep(2500);

    const scene = await api("getRendererMetrics()");
    check("structure loaded", scene.scene.atomCount > 0, `${scene.scene.atomCount} atoms`);
    report.renderer = scene.kind;

    // The coordinates, before anything moves.
    const checksumBefore = await api("atomChecksum()");
    report.checksum_before = checksumBefore;

    const mouse = (
      type, x, y, button = "left", buttons = 1, modifiers = 0, clickCount = 1,
    ) => send("Input.dispatchMouseEvent", {
      type, x, y, button, buttons, clickCount, modifiers,
    }, session);

    /**
     * Click, but only at a point a real pointer could reach.
     *
     * **Every click is hit-tested first.** A point taken from the WebGL ID
     * buffer says an atom is *drawn* there; it says nothing about whether the
     * scene title, the tooltip or a panel is in front of it. A click
     * dispatched under one of those lands on that element, the viewer sees a
     * click that hit no atom, and it clears the selection — which is
     * indistinguishable, from here, from a broken selection grammar. That is
     * how nine of these checks came to fail while the product was correct.
     *
     * So an unreachable target fails *as itself*, naming the element in the
     * way, instead of producing a misleading selection failure further down.
     */
    async function click(point, modifiers = 0, clickCount = 1) {
      const reach = await api(`pointHitsCanvas(${point.x}, ${point.y})`);
      if (!reach.reachable) {
        check(
          `click target (${point.x}, ${point.y}) reaches the canvas`,
          false,
          `${reach.reason} — the click never reached the viewport, so any ` +
          `selection result after this measures the DOM, not the renderer`,
        );
        return false;
      }
      await mouse(
        "mousePressed", point.x, point.y,
        "left", 1, modifiers, clickCount,
      );
      await mouse(
        "mouseReleased", point.x, point.y,
        "left", 0, modifiers, clickCount,
      );
      await sleep(300);
      return true;
    }

    async function drag(from, to, { button = "left", buttons = 1, modifiers = 0 } = {}) {
      await mouse("mousePressed", from.x, from.y, button, buttons, modifiers);
      const steps = 12;
      for (let k = 1; k <= steps; k++) {
        await mouse(
          "mouseMoved",
          from.x + ((to.x - from.x) * k) / steps,
          from.y + ((to.y - from.y) * k) / steps,
          button, buttons, modifiers,
        );
        await sleep(16);
      }
      await mouse("mouseReleased", to.x, to.y, button, buttons, modifiers);
      await sleep(250);
    }

    /* ---------------------------------------------------- 1. left = orbit */
    await api("resetRendererMetrics()");
    const beforeOrbit = await api("getCameraState()");
    await drag({ x: 500, y: 400 }, { x: 620, y: 430 });
    await sleep(500);
    const afterOrbit = await api("getCameraState()");
    check("left drag rotates",
      Math.abs(afterOrbit.target_yaw - beforeOrbit.target_yaw) > 0.05,
      `yaw ${beforeOrbit.target_yaw} → ${afterOrbit.target_yaw}`);
    check("left drag does not translate",
      JSON.stringify(afterOrbit.pan) === JSON.stringify(beforeOrbit.pan),
      `pan ${JSON.stringify(afterOrbit.pan)}`);

    /* ------------------------------------------- 2. Shift + left = pan XY */
    const beforeShift = await api("getCameraState()");
    // modifiers bit 8 is Shift in CDP.
    await drag({ x: 500, y: 400 }, { x: 600, y: 460 }, { modifiers: 8 });
    await sleep(500);
    const afterShift = await api("getCameraState()");
    const shiftMoved = afterShift.pan.some(
      (value, index) => Math.abs(value - beforeShift.pan[index]) > 1e-3,
    );
    check("shift + left drag translates", shiftMoved,
      `pan ${JSON.stringify(beforeShift.pan)} → ${JSON.stringify(afterShift.pan)}`);
    check("shift + left drag does not rotate",
      Math.abs(afterShift.target_yaw - beforeShift.target_yaw) < 1e-3,
      `yaw ${beforeShift.target_yaw} → ${afterShift.target_yaw}`);

    /* --------------------------------------------- 3. middle drag = pan XY */
    const beforeMiddle = await api("getCameraState()");
    await drag({ x: 500, y: 400 }, { x: 430, y: 350 }, { button: "middle", buttons: 4 });
    await sleep(500);
    const afterMiddle = await api("getCameraState()");
    check("middle drag translates",
      afterMiddle.pan.some((v, i) => Math.abs(v - beforeMiddle.pan[i]) > 1e-3),
      `pan ${JSON.stringify(beforeMiddle.pan)} → ${JSON.stringify(afterMiddle.pan)}`);
    check("middle drag does not rotate",
      Math.abs(afterMiddle.target_yaw - beforeMiddle.target_yaw) < 1e-3, "yaw unchanged");

    /* ---------------------------------------------- 4. right drag = pan XY */
    const beforeRight = await api("getCameraState()");
    await drag({ x: 500, y: 400 }, { x: 560, y: 470 }, { button: "right", buttons: 2 });
    await sleep(500);
    const afterRight = await api("getCameraState()");
    check("right drag translates",
      afterRight.pan.some((v, i) => Math.abs(v - beforeRight.pan[i]) > 1e-3),
      `pan ${JSON.stringify(beforeRight.pan)} → ${JSON.stringify(afterRight.pan)}`);

    /* ------------------------- 5. right click without moving = menu, no pan */
    const beforeMenu = await api("getCameraState()");
    await mouse("mousePressed", 500, 400, "right", 2);
    await mouse("mouseReleased", 500, 400, "right", 2);
    await sleep(400);
    const afterMenu = await api("getCameraState()");
    check("a still right click does not translate",
      JSON.stringify(afterMenu.pan) === JSON.stringify(beforeMenu.pan),
      `pan ${JSON.stringify(afterMenu.pan)}`);

    /* ------------------------------------------------------ 6. wheel = Z */
    const beforeWheel = await api("getCameraState()");
    for (let k = 0; k < 4; k++) {
      await send("Input.dispatchMouseEvent", {
        type: "mouseWheel", x: 500, y: 400, deltaX: 0, deltaY: -120,
      }, session);
      await sleep(60);
    }
    await sleep(600);
    const afterWheel = await api("getCameraState()");
    check("wheel moves along z",
      Math.abs(afterWheel.target_zoom - beforeWheel.target_zoom) > 1e-3,
      `zoom ${beforeWheel.target_zoom} → ${afterWheel.target_zoom}`);
    check("wheel does not rotate",
      Math.abs(afterWheel.target_yaw - beforeWheel.target_yaw) < 1e-3, "yaw unchanged");

    /* ------------------------------------------------- 7. keyboard A/D/W/S/Q/E */
    const keyed = {};
    for (const [code, key] of [["KeyA", "a"], ["KeyD", "d"], ["KeyW", "w"],
                               ["KeyS", "s"], ["KeyQ", "q"], ["KeyE", "e"]]) {
      const before = await api("getCameraState()");
      await send("Input.dispatchKeyEvent", {
        type: "keyDown", code, key, windowsVirtualKeyCode: key.toUpperCase().charCodeAt(0),
      }, session);
      await send("Input.dispatchKeyEvent", { type: "keyUp", code, key }, session);
      await sleep(300);
      const after = await api("getCameraState()");
      keyed[key] = after.pan.some((v, i) => Math.abs(v - before.pan[i]) > 1e-4);
    }
    report.keyboard = keyed;
    check("keyboard translates on every axis",
      Object.values(keyed).every(Boolean),
      JSON.stringify(keyed));

    /* -------------------------- 8. the negative claim: atoms never moved */
    const checksumAfter = await api("atomChecksum()");
    report.checksum_after = checksumAfter;
    check("no coordinate was written by any gesture",
      checksumAfter === checksumBefore,
      `${checksumBefore} → ${checksumAfter}`);

    /* ------------------------ 9. real pointer modifiers select correctly */
    await waitCameraSettled();
    const pickTargets = await api("getPickTargets(10)");
    check("the ID buffer exposes two pickable residues",
      pickTargets.length >= 2
      && pickTargets[0].residueId !== pickTargets[1].residueId,
      JSON.stringify(pickTargets));

    // Every target the scan handed back must survive the same hit test the
    // click will apply. If this passes and a selection check below fails, the
    // failure is genuinely the renderer's.
    const reachability = [];
    for (const target of pickTargets) {
      reachability.push({
        target,
        reach: await api(`pointHitsCanvas(${target.x}, ${target.y})`),
      });
    }
    const unreachable = reachability.filter((entry) => !entry.reach.reachable);
    report.pick_target_rejections = await api("getPickTargetRejections()");
    check("every pick target is reachable by a real pointer",
      unreachable.length === 0,
      unreachable.length
        ? unreachable.map((e) => `(${e.target.x},${e.target.y}) ${e.reach.reason}`).join("; ")
        : `${pickTargets.length} targets, all resolving to the canvas`);

    // The guard's negative half, and the actual regression. `#sceneTitle` sits
    // over the top-left of the viewport; the ID buffer happily reports atoms
    // under it. The scan must refuse those points rather than return one and
    // let the click land on the title.
    const titleProbe = await ev(`
      (() => {
        const title = document.getElementById('sceneTitle');
        const canvas = document.getElementById('canvas');
        if (!title || !canvas) return null;
        const t = title.getBoundingClientRect();
        const c = canvas.getBoundingClientRect();
        if (t.width < 1 || t.height < 1) return null;
        return {
          x: Math.round(t.left + t.width / 2 - c.left),
          y: Math.round(t.top + t.height / 2 - c.top),
          rect: [t.left - c.left, t.top - c.top, t.width, t.height],
        };
      })()`);

    if (titleProbe) {
      const covered = await api(`pointHitsCanvas(${titleProbe.x}, ${titleProbe.y})`);
      check("a point under the scene title is refused, not offered as a target",
        covered.reachable === false && /sceneTitle/.test(covered.element || ""),
        `at (${titleProbe.x},${titleProbe.y}) reachable=${covered.reachable} ` +
        `element=${covered.element}`);

      const [tx, ty, tw, th] = titleProbe.rect;
      const inside = pickTargets.filter(
        (t) => t.x >= tx && t.x <= tx + tw && t.y >= ty && t.y <= ty + th,
      );
      check("no pick target was returned from under the scene title",
        inside.length === 0,
        inside.length
          ? `${inside.length} target(s) under the title: ${JSON.stringify(inside)}`
          : `title covers [${tw.toFixed(0)}×${th.toFixed(0)}] and no target came from it`);
    } else {
      check("a point under the scene title is refused, not offered as a target",
        true, "scene title is not laid out in this configuration");
      check("no pick target was returned from under the scene title",
        true, "scene title is not laid out in this configuration");
    }

    const first = pickTargets[0];
    const second = pickTargets.find(
      (target) => target.residueId !== first.residueId,
    ) || pickTargets[1];

    await api("clearSelection()");
    const beforeSelection = await api("getCameraState()");
    await click(first);
    const atomicSelection = await api("getSelectionState()");
    const afterSelection = await api("getCameraState()");

    check("plain mouse click selects exactly one atom",
      atomicSelection.atomCount === 1
      && atomicSelection.level === "atom"
      && atomicSelection.focusAtom === first.sceneAtomIndex,
      `${atomicSelection.atomCount} atoms, level ${atomicSelection.level}, ` +
      `focus ${atomicSelection.focusAtom}`);
    check("plain mouse click does not move the camera",
      sameVector(afterSelection.effective_focus, beforeSelection.effective_focus)
      && sameNumber(afterSelection.target_zoom, beforeSelection.target_zoom),
      `focus ${JSON.stringify(beforeSelection.effective_focus)} → ` +
      `${JSON.stringify(afterSelection.effective_focus)}, ` +
      `zoom ${beforeSelection.target_zoom} → ${afterSelection.target_zoom}`);
    check("labels remain off after a real click",
      atomicSelection.labelsEnabled === false && atomicSelection.labelsShown === 0,
      `${atomicSelection.labelsShown} labels`);

    // CDP modifiers: Shift = 8.
    await click(second, 8);
    const multiAtomSelection = await api("getSelectionState()");
    check("Shift-click adds one atom, not a residue",
      multiAtomSelection.atomCount === 2
      && multiAtomSelection.level === "atom",
      `${multiAtomSelection.atomCount} atoms, level ${multiAtomSelection.level}`);

    await click(second, 8);
    const toggledAtomSelection = await api("getSelectionState()");
    check("Shift-click toggles that atom back out",
      toggledAtomSelection.atomCount === 1,
      `${toggledAtomSelection.atomCount} atoms`);

    // The level is a *mode* now, not a held key. Ctrl-click no longer promotes
    // to the residue — that grammar put the meaning of a click inside a key
    // nobody could see. The level is set once and every click obeys it.
    await api(`setSelectionLevel('residue')`);
    await click(first);
    const selection = await api("getSelectionState()");
    report.selection = selection;
    check("in Residue mode a plain click takes the whole residue",
      selection.atomCount > 1
      && selection.level === "residue"
      && selection.focusAtom === first.sceneAtomIndex,
      `${selection.atomCount} atoms, level ${selection.level}, ` +
      `focus ${selection.focusAtom}`);

    // Shift = 8, and at residue level it acts on the whole entity.
    await click(second, 8);
    const multiResidueSelection = await api("getSelectionState()");
    check("Shift-click adds another whole residue",
      multiResidueSelection.atomCount > selection.atomCount
      && multiResidueSelection.level === "residue",
      `${selection.atomCount} → ${multiResidueSelection.atomCount} atoms`);

    // And back, so the rest of the run measures the default mode.
    await api(`setSelectionLevel('atom')`);

    report.atomic_selection = atomicSelection;
    report.multi_atom_selection = multiAtomSelection;
    report.multi_residue_selection = multiResidueSelection;

    /* ----------------------- 10. camera commands have distinct semantics */
    const cameraAtoms = selection.atoms;
    check("camera proof has a molecular entity",
      cameraAtoms.length > 1,
      `${cameraAtoms.length} atoms available`);

    const beforeCenter = await resetView();
    await postOrbit("workspace_command", {
      command_id: "view.center",
      parameters: {},
      atoms: cameraAtoms,
    });
    const afterCenter = await waitCameraSettled();

    check("Center changes the effective camera focus",
      movedVector(afterCenter.effective_focus, beforeCenter.effective_focus),
      `${JSON.stringify(beforeCenter.effective_focus)} → ` +
      `${JSON.stringify(afterCenter.effective_focus)}`);
    check("Center preserves zoom",
      sameNumber(afterCenter.target_zoom, beforeCenter.target_zoom),
      `${beforeCenter.target_zoom} → ${afterCenter.target_zoom}`);
    check("Center preserves orientation",
      sameNumber(afterCenter.target_yaw, beforeCenter.target_yaw)
      && sameNumber(afterCenter.target_pitch, beforeCenter.target_pitch),
      `yaw ${beforeCenter.target_yaw} → ${afterCenter.target_yaw}, ` +
      `pitch ${beforeCenter.target_pitch} → ${afterCenter.target_pitch}`);
    check("Center reaches its complete target",
      afterCenter.focus_settled
      && sameVector(
        afterCenter.effective_focus,
        afterCenter.target_effective_focus,
      ),
      JSON.stringify(afterCenter));

    const beforeZoom = await resetView();
    await postOrbit("workspace_command", {
      command_id: "view.zoom_to",
      parameters: {},
      atoms: cameraAtoms,
    });
    const afterZoom = await waitCameraSettled();

    check("Zoom to changes only distance",
      !sameNumber(afterZoom.target_zoom, beforeZoom.target_zoom),
      `${beforeZoom.target_zoom} → ${afterZoom.target_zoom}`);
    check("Zoom to preserves effective camera focus",
      sameVector(afterZoom.effective_focus, beforeZoom.effective_focus),
      `${JSON.stringify(beforeZoom.effective_focus)} → ` +
      `${JSON.stringify(afterZoom.effective_focus)}`);
    check("Zoom to preserves orientation",
      sameNumber(afterZoom.target_yaw, beforeZoom.target_yaw)
      && sameNumber(afterZoom.target_pitch, beforeZoom.target_pitch),
      `yaw ${beforeZoom.target_yaw} → ${afterZoom.target_yaw}, ` +
      `pitch ${beforeZoom.target_pitch} → ${afterZoom.target_pitch}`);

    const beforeFocus = await resetView();
    await postOrbit("workspace_command", {
      command_id: "view.focus",
      parameters: {},
      atoms: cameraAtoms,
    });
    const afterFocus = await waitCameraSettled();

    check("Focus changes effective camera focus",
      movedVector(afterFocus.effective_focus, beforeFocus.effective_focus),
      `${JSON.stringify(beforeFocus.effective_focus)} → ` +
      `${JSON.stringify(afterFocus.effective_focus)}`);
    check("Focus changes framing distance",
      !sameNumber(afterFocus.target_zoom, beforeFocus.target_zoom),
      `${beforeFocus.target_zoom} → ${afterFocus.target_zoom}`);
    check("Focus preserves orientation",
      sameNumber(afterFocus.target_yaw, beforeFocus.target_yaw)
      && sameNumber(afterFocus.target_pitch, beforeFocus.target_pitch),
      `yaw ${beforeFocus.target_yaw} → ${afterFocus.target_yaw}, ` +
      `pitch ${beforeFocus.target_pitch} → ${afterFocus.target_pitch}`);
    check("Focus reaches its complete target",
      afterFocus.focus_settled
      && sameVector(
        afterFocus.effective_focus,
        afterFocus.target_effective_focus,
      ),
      JSON.stringify(afterFocus));

    report.camera_commands = {
      center: { before: beforeCenter, after: afterCenter },
      zoom_to: { before: beforeZoom, after: afterZoom },
      focus: { before: beforeFocus, after: afterFocus },
    };

    /* ------------------------------- 11. selection survives representation */
    // The baseline is read here, immediately before the representation
    // changes, and never carried down from an earlier step. Reusing the
    // single-residue selection from step 9 made this compare 18 atoms against
    // 9 and call a preserved selection a regression, because step 9 grew a
    // Ctrl+Shift case between them. What is asserted is that this number does
    // not change across the command — not what the number happens to be.
    const beforeCartoon = await api("getSelectionState()");
    await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'workspace_command',params:{command_id:'representation.cartoon',parameters:{},atoms:[]},correlation_id:null},'*')`);
    await sleep(700);
    const underCartoon = await api("getSelectionState()");
    report.under_cartoon = underCartoon;
    check("a representation change preserves the selection",
      underCartoon.atomCount === beforeCartoon.atomCount
      && beforeCartoon.atomCount > 0,
      `${beforeCartoon.atomCount} → ${underCartoon.atomCount} atoms still selected`);
    check("the selected residue stays drawn under a cartoon",
      underCartoon.drawnAsSelection === beforeCartoon.atomCount,
      `${underCartoon.drawnAsSelection} drawn as selection ` +
      `of ${beforeCartoon.atomCount}`);
    check("the cartoon hid the polymer atoms around it",
      underCartoon.hiddenAtoms > 0,
      `${underCartoon.hiddenAtoms} atoms hidden by the representation`);

    /* --------------------------------------- 12. labels are opt-in */
    await postOrbit("set_labels", { enabled: true });
    await sleep(500);
    await api("drawOnce()");
    const withLabels = await api("getSelectionState()");
    check("labels appear only after explicit activation",
      withLabels.labelsEnabled === true && withLabels.labelsShown > 0,
      `${withLabels.labelsShown} labels`);

    await postOrbit("set_labels", { enabled: false });
    await sleep(300);
    const noLabels = await api("getSelectionState()");
    check("labels can be turned off", noLabels.labelsShown === 0,
      `${noLabels.labelsShown} labels`);

    await api("clearSelection()");
    await sleep(500);
    const cleared = await api("getSelectionState()");
    check("clearing removes the selection and its override",
      cleared.atomCount === 0 && cleared.drawnAsSelection === 0,
      `${cleared.atomCount} atoms, ${cleared.drawnAsSelection} overridden`);

    /* --------------- 13. the residue path and the click path are one path */
    //
    // ADR 0022 requires findings to use the same selection state as direct
    // picking. The two are compared here on the *same residue*: once by
    // Ctrl-clicking it in the viewport, once by asking for it by id the way a
    // finding, the sequence list and a `?select=` deep link all do.
    //
    // `drawnAsSelection` is the check that matters. It counts atoms carrying
    // the selection draw byte — the Selection Lens. The residue path used to
    // write only `state.selected` and a second level field, so this was 0 for
    // a residue reached from a finding and non-zero for the identical residue
    // clicked in the scene: the same entity, lit in one route and not the
    // other.
    // Back to an all-atom scene first: the cartoon from step 11 hides the
    // polymer, and a hidden atom is not pickable, so a click would have
    // nothing to compare the id path against.
    await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'workspace_command',params:{command_id:'representation.clear',parameters:{},atoms:[]},correlation_id:null},'*')`);
    await sleep(400);

    const viaClickTargets = await api("getPickTargets(4)");
    const residueTarget = viaClickTargets[0];
    await api(`setSelectionLevel('residue')`);
    await click(residueTarget);
    const viaClick = await api("getSelectionState()");

    await api("clearSelection()");
    await sleep(200);
    await postOrbit("select_residue", {
      residue_id: viaClick.residueId, level: "residue",
    });
    await sleep(400);
    const viaResidueId = await api("getSelectionState()");
    report.selection_paths = { click: viaClick, residue_id: viaResidueId };

    check("selecting a residue by id lights the same atoms as clicking it",
      viaResidueId.atomCount === viaClick.atomCount && viaClick.atomCount > 1,
      `click ${viaClick.atomCount} atoms, by id ${viaResidueId.atomCount}`);
    check("a residue reached by id gets the Selection Lens",
      viaResidueId.drawnAsSelection === viaResidueId.atomCount
      && viaResidueId.atomCount > 1,
      `${viaResidueId.drawnAsSelection} of ${viaResidueId.atomCount} drawn as selection`);
    check("both paths report the same selection level",
      viaResidueId.level === viaClick.level && viaResidueId.level === "residue",
      `click ${viaClick.level}, by id ${viaResidueId.level}`);
    check("both paths agree on the primary atom's residue",
      viaResidueId.residueId === viaClick.residueId,
      `${viaClick.residueId} vs ${viaResidueId.residueId}`);

    // A residue asked for by id is the whole residue whatever mode the user is
    // in — a finding about a residue is not a request to select one of its
    // atoms — and asking for it must not move the visible mode either.
    await api(`setSelectionLevel('atom')`);
    await postOrbit("select_residue", {
      residue_id: viaClick.residueId, level: "residue",
    });
    await sleep(400);
    const viaIdInAtomMode = await api("getSelectionState()");
    check("a residue asked for by id is whole even in Atom mode",
      viaIdInAtomMode.atomCount === viaResidueId.atomCount
      && viaIdInAtomMode.drawnAsSelection === viaIdInAtomMode.atomCount,
      `${viaIdInAtomMode.atomCount} atoms, ${viaIdInAtomMode.drawnAsSelection} drawn`);
    check("asking for a residue by id does not move the user's mode",
      viaIdInAtomMode.level === "atom",
      `level is ${viaIdInAtomMode.level}`);

    // And the shape the Inspect workspace actually sends: a finding names its
    // atoms by scene index, not by residue. The renderer read only
    // `residue_ids`, so this cleared the highlight and lit nothing — the exact
    // opposite of what a finding click is for.
    await api("clearSelection()");
    await sleep(200);
    await postOrbit("highlight_atoms", {
      atoms: [4, 5, 6, 7], finding_id: "probe:set",
    });
    await sleep(400);
    const viaAtomSet = await api("getSelectionState()");
    check("a finding's atom set is lit by index, not silently dropped",
      viaAtomSet.atomCount === 4 && viaAtomSet.drawnAsSelection === 4,
      `${viaAtomSet.atomCount} atoms, ${viaAtomSet.drawnAsSelection} drawn`);
    // An explicit set is a result handed to the user, not a mode they chose.
    // It must not move the Atom/Residue control out from under them.
    check("a handed-over set leaves the user's mode alone",
      viaAtomSet.level === "atom",
      `level is ${viaAtomSet.level}`);

    /* ------------- 14. a malformed payload is refused, and changes nothing */
    //
    // The historical defect in its exact shape: the shell sent a field the
    // renderer did not read, the renderer defaulted it to an empty list, and
    // the highlight was cleared while the command reported success. Every case
    // below must now be refused *and* must leave the standing selection alone,
    // because a rejected command that still wipes state is the same bug with a
    // better error message.
    await postOrbit("highlight_atoms", { atoms: [4, 5, 6, 7] });
    await sleep(300);
    const standing = await api("getSelectionState()");
    await api("clearProtocolRejections()");

    const malformed = [
      { name: "the obsolete field name",
        params: { atom_indices: [1, 2, 3] }, field: "atom_indices" },
      { name: "an unknown extra field",
        params: { atoms: [1, 2], colour: "red" }, field: "colour" },
      { name: "neither atoms nor residue_ids",
        params: { finding_id: "x" }, field: null },
      { name: "both atoms and residue_ids",
        params: { atoms: [1], residue_ids: ["1/A/1#1"] }, field: null },
      { name: "an empty atom list",
        params: { atoms: [] }, field: "atoms" },
      { name: "a non-integer atom index",
        params: { atoms: [1.5] }, field: "atoms" },
      { name: "a negative atom index",
        params: { atoms: [-1] }, field: "atoms" },
      { name: "an out-of-range atom index",
        params: { atoms: [10_000_000] }, field: "atoms" },
      { name: "a string where an atom list belongs",
        params: { atoms: "1,2,3" }, field: "atoms" },
    ];

    for (const item of malformed) {
      await postOrbit("highlight_atoms", item.params);
    }
    await postOrbit("no_such_command", {});
    await sleep(500);

    const rejections = await api("getProtocolRejections()");
    report.protocol_rejections = rejections;
    check("every malformed highlight_atoms payload is refused",
      rejections.length === malformed.length + 1,
      `${rejections.length} rejections for ${malformed.length + 1} bad commands: ` +
      JSON.stringify(rejections.map((r) => r.message)));

    const named = malformed.every((item, index) => {
      const record = rejections[index];
      if (!record || record.command !== "highlight_atoms") return false;
      return item.field === null ? true : record.field === item.field;
    });
    check("each rejection names its command and its field",
      named,
      JSON.stringify(rejections.map((r) => `${r.command}.${r.field}`)));

    check("an unknown Orbit command is refused",
      rejections.some((r) => r.command === "no_such_command"
        && /unknown command/.test(r.reason)),
      JSON.stringify(rejections[rejections.length - 1] || null));

    const afterMalformed = await api("getSelectionState()");
    check("a refused payload does not clear the standing selection",
      afterMalformed.atomCount === standing.atomCount
      && afterMalformed.drawnAsSelection === standing.drawnAsSelection
      && standing.atomCount > 0,
      `${standing.atomCount} atoms before, ${afterMalformed.atomCount} after`);

    // And the valid payload still works, with no backend anywhere in reach.
    await postOrbit("highlight_atoms", { atoms: [1, 2] });
    await sleep(300);
    const stillWorks = await api("getSelectionState()");
    check("a valid payload still applies without a backend round trip",
      stillWorks.atomCount === 2 && stillWorks.drawnAsSelection === 2,
      `${stillWorks.atomCount} atoms, ${stillWorks.drawnAsSelection} drawn`);

    await api("clearSelection()");
    await sleep(300);

    /* ------------------------------------------------ 15. it goes quiet */
    await mouse("mouseMoved", 5, 5);
    await sleep(400);
    await api("resetRendererMetrics()");
    await sleep(2500);
    const idle = await api("getRendererMetrics()");
    check("idle returns to zero after all of it",
      idle.scheduler.framesRequested === 0 && idle.engine.drawCalls === 0,
      `frames ${idle.scheduler.framesRequested}, draws ${idle.engine.drawCalls}, ` +
      `pending ${JSON.stringify(idle.scheduler.pending)}, ` +
      `lastReason ${idle.scheduler.lastReason}, ` +
      `camera ${JSON.stringify(await api("getCameraState()"))}`);

    /* ---------------------------------------------------- the result
     *
     * One object, written once, on stdout and nowhere else. Diagnostics go to
     * stderr, so `--json` can be piped into a parser without a filter.
     *
     * `checks`, `passed`, `failed` and `total` are the contract; `steps` is the
     * same list under its original key and is what the human mode prints.
     * A consumer asserts `failed === 0` and `passed + failed === total` rather
     * than a fixed count, so adding a check does not break the gate.
     */
    report.schema_version = PROBE_SCHEMA_VERSION;
    report.checks = report.steps.map((step) => ({
      name: step.name, passed: step.ok, detail: step.detail,
    }));
    report.passed = report.checks.filter((c) => c.passed).length;
    report.failed = report.checks.length - report.passed;
    report.total = report.checks.length;
    report.idle = {
      ...idle.scheduler,
      frames: idle.scheduler.framesRequested,
      draw_calls: idle.engine.drawCalls,
    };
    report.ok = report.failed === 0;

    if (options.json) process.stdout.write(JSON.stringify(report, null, 2) + "\n");
    else {
      console.log(`renderer  ${report.renderer}`);
      console.log(`checksum  ${report.checksum_before} → ${report.checksum_after}`);
      for (const step of report.steps) {
        console.log(`${step.ok ? "  ok  " : " FAIL "} ${step.name}  —  ${step.detail}`);
      }
      console.log(`\n${report.passed}/${report.total} checks passed`);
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
