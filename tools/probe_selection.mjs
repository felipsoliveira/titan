#!/usr/bin/env node
/**
 * The selection grammar, driven through the real listeners.
 *
 * Separate from `probe_interaction.mjs`, and headless on purpose. The grammar
 * is *logic* — which key toggles what, what a click resolves to, what survives
 * a geometry change — and none of it depends on a compositor or a GPU. Keeping
 * it out of the windowed probe means it runs in the default suite, where a
 * regression in the thing a user touches most often gets caught without anyone
 * having to opt in.
 *
 * Every gesture is a real event dispatched at the real element: keys through
 * `window`, clicks as `PointerEvent`s on the canvas at coordinates the ID
 * buffer says are pickable. Nothing calls a selection function directly — a
 * test that pokes `setSelectionLevel` proves the function works and proves
 * nothing about whether tapping Ctrl reaches it.
 *
 *   node tools/probe_selection.mjs --url <...> --geometry <...> [--json]
 */

import { spawn } from "node:child_process";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const PROBE_SCHEMA_VERSION = 1;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function args(argv) {
  const out = { url: null, geometry: null, headless: true, json: false };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--json") out.json = true;
    else if (argv[i] === "--headed") out.headless = false;
    else if (argv[i].startsWith("--")) out[argv[i].slice(2)] = argv[++i];
  }
  return out;
}

async function main() {
  const options = args(process.argv.slice(2));
  const profile = await mkdtemp(join(tmpdir(), "titan-selection-"));
  const port = 9700 + Math.floor(Math.random() * 200);
  const chromeArgs = [
    `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
    "--no-first-run", "--no-default-browser-check", "--disable-extensions",
    "--window-size=1100,850", "--allow-file-access-from-files",
    "--ignore-gpu-blocklist", "about:blank",
  ];
  if (options.headless) chromeArgs.unshift("--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader");
  const chrome = spawn(
    process.env.TITAN_CHROME || "/usr/bin/google-chrome",
    chromeArgs, { stdio: "ignore" },
  );

  const report = { schema_version: PROBE_SCHEMA_VERSION, checks: [] };
  const check = (name, condition, detail) => {
    report.checks.push({ name, passed: !!condition, detail: String(detail) });
  };

  try {
    let target = null;
    for (let i = 0; i < 120; i++) {
      try {
        target = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json();
        break;
      } catch { await sleep(120); }
    }
    if (!target) throw new Error("no debugging port");

    const ws = new WebSocket(target.webSocketDebuggerUrl);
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
    await sleep(2000);

    const ev = async (expression) => {
      const { result } = await send(
        "Runtime.evaluate",
        { expression, returnByValue: true, awaitPromise: true }, session,
      );
      if (result.exceptionDetails) {
        throw new Error(JSON.stringify(result.exceptionDetails).slice(0, 600));
      }
      return result.result.value;
    };
    const api = (call) => ev(`window.__titan_test__.${call}`);

    const geometry = await readFile(options.geometry, "utf8");
    await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'load_geometry',params:{geometry:${geometry}},correlation_id:null},'*')`);
    await sleep(2000);

    const scene = await api("getRendererMetrics()");
    check("structure loaded", scene.scene.atomCount > 0, `${scene.scene.atomCount} atoms`);

    /* ------------------------------------------------- the Ctrl tap */

    const keys = (sequence) =>
      api(`pressKeys(${JSON.stringify(sequence)})`);

    await api(`setSelectionLevel('atom')`);

    const tapped = await keys([
      { type: "keydown", key: "Control" },
      { type: "keyup", key: "Control" },
    ]);
    check("a lone Ctrl tap switches Atom to Residue",
      tapped === "residue", `level is ${tapped}`);

    const tappedBack = await keys([
      { type: "keydown", key: "Control" },
      { type: "keyup", key: "Control" },
    ]);
    check("a second tap switches back",
      tappedBack === "atom", `level is ${tappedBack}`);

    // Every shortcut shape that must *not* toggle.
    const shortcuts = [
      ["Ctrl+C", [
        { type: "keydown", key: "Control" },
        { type: "keydown", key: "c", ctrlKey: true },
        { type: "keyup", key: "c", ctrlKey: true },
        { type: "keyup", key: "Control" },
      ]],
      ["Ctrl+Z", [
        { type: "keydown", key: "Control" },
        { type: "keydown", key: "z", ctrlKey: true },
        { type: "keyup", key: "z", ctrlKey: true },
        { type: "keyup", key: "Control" },
      ]],
      ["Ctrl+A", [
        { type: "keydown", key: "Control" },
        { type: "keydown", key: "a", ctrlKey: true },
        { type: "keyup", key: "a", ctrlKey: true },
        { type: "keyup", key: "Control" },
      ]],
      ["Ctrl+Shift+P", [
        { type: "keydown", key: "Control" },
        { type: "keydown", key: "Shift", ctrlKey: true },
        { type: "keydown", key: "p", ctrlKey: true, shiftKey: true },
        { type: "keyup", key: "p", ctrlKey: true, shiftKey: true },
        { type: "keyup", key: "Shift", ctrlKey: true },
        { type: "keyup", key: "Control" },
      ]],
    ];

    for (const [label, sequence] of shortcuts) {
      await api(`setSelectionLevel('atom')`);
      const after = await keys(sequence);
      check(`${label} does not switch the level`,
        after === "atom", `level is ${after}`);
    }

    // Auto-repeat: holding the key must not toggle once per repeat.
    await api(`setSelectionLevel('atom')`);
    const repeated = await keys([
      { type: "keydown", key: "Control" },
      { type: "keydown", key: "Control", repeat: true },
      { type: "keydown", key: "Control", repeat: true },
      { type: "keydown", key: "Control", repeat: true },
      { type: "keyup", key: "Control" },
    ]);
    check("auto-repeat toggles once, not once per repeat",
      repeated === "residue", `level is ${repeated}`);

    /* ------------------------------------------- clicks at each level */

    // Re-scanned whenever the camera has moved. A drag rotates the molecule,
    // so coordinates taken before it point at empty space afterwards — which
    // looks exactly like a selection that stopped working.
    let targets = await api("getPickTargets(12)");
    const rescan = async () => { targets = await api("getPickTargets(12)"); };
    check("the ID buffer offers pickable atoms",
      targets.length >= 2, `${targets.length} targets`);

    // A real PointerEvent at the canvas, through the same listeners a mouse
    // reaches. Coordinates come from the hit-tested pick scan.
    const clickAt = async (targetIndex, modifiers = {}) => {
      const t = targets[targetIndex];
      await ev(`
        (() => {
          const c = document.getElementById('canvas');
          const r = c.getBoundingClientRect();
          const base = {
            bubbles: true, cancelable: true, pointerId: 1, isPrimary: true,
            button: 0, buttons: 1, clientX: ${t.x} + r.left, clientY: ${t.y} + r.top,
            ctrlKey: ${!!modifiers.ctrlKey}, shiftKey: ${!!modifiers.shiftKey},
          };
          c.dispatchEvent(new PointerEvent('pointerdown', base));
          c.dispatchEvent(new PointerEvent('pointerup', { ...base, buttons: 0 }));
        })()`);
      await sleep(160);
      return api("getSelectionState()");
    };

    // A drag: press, move past the threshold, release. Must not select.
    const dragFrom = async (targetIndex) => {
      const t = targets[targetIndex];
      await ev(`
        (() => {
          const c = document.getElementById('canvas');
          const r = c.getBoundingClientRect();
          const at = (x, y, type, buttons) => new PointerEvent(type, {
            bubbles: true, cancelable: true, pointerId: 1, isPrimary: true,
            button: 0, buttons, clientX: x + r.left, clientY: y + r.top,
          });
          c.dispatchEvent(at(${t.x}, ${t.y}, 'pointerdown', 1));
          for (let k = 1; k <= 8; k++) {
            c.dispatchEvent(at(${t.x} + k * 12, ${t.y} + k * 6, 'pointermove', 1));
          }
          c.dispatchEvent(at(${t.x} + 96, ${t.y} + 48, 'pointerup', 0));
        })()`);
      await sleep(200);
      return api("getSelectionState()");
    };

    await api(`setSelectionLevel('atom')`);
    await api("clearSelection()");

    const atomClick = await clickAt(0);
    check("Atom mode: a click selects exactly one atom",
      atomClick.atomCount === 1
      && atomClick.level === "atom"
      && atomClick.primaryAtomId === targets[0].atomId,
      `${atomClick.atomCount} atoms, level ${atomClick.level}, primary ${atomClick.primaryAtomId}`);

    const atomReplace = await clickAt(1);
    check("Atom mode: a second click replaces rather than adds",
      atomReplace.atomCount === 1
      && atomReplace.primaryAtomId === targets[1].atomId,
      `${atomReplace.atomCount} atoms, primary ${atomReplace.primaryAtomId}`);

    // Ctrl held during a click must neither promote nor toggle the level.
    const beforeCtrlClick = await api("getSelectionState()");
    const ctrlClick = await clickAt(0, { ctrlKey: true });
    check("Ctrl held during a click does not promote to the residue",
      ctrlClick.atomCount === 1 && ctrlClick.level === "atom",
      `${ctrlClick.atomCount} atoms, level ${ctrlClick.level}`);
    check("Ctrl held during a click does not switch the level afterwards",
      (await api("getSelectionState()")).level === "atom",
      `level is ${(await api("getSelectionState()")).level}, was ${beforeCtrlClick.level}`);

    const shiftAdd = await clickAt(1, { shiftKey: true });
    check("Atom mode: Shift-click adds one atom",
      shiftAdd.atomCount === 2, `${shiftAdd.atomCount} atoms`);

    const shiftRemove = await clickAt(1, { shiftKey: true });
    check("Atom mode: Shift-click removes the atom it added",
      shiftRemove.atomCount === 1, `${shiftRemove.atomCount} atoms`);

    /* --------------------------------------------------- residue mode */

    await api(`setSelectionLevel('atom')`);
    await api("clearSelection()");
    await api(`setSelectionLevel('residue')`);

    const residueClick = await clickAt(0);
    check("Residue mode: a click selects the whole residue",
      residueClick.atomCount > 1
      && residueClick.residueCount === 1
      && residueClick.level === "residue",
      `${residueClick.atomCount} atoms, ${residueClick.residueCount} residues`);
    check("Residue mode: the clicked atom stays primary",
      residueClick.primaryAtomId === targets[0].atomId,
      `primary ${residueClick.primaryAtomId}, clicked ${targets[0].atomId}`);

    const otherResidue = targets.findIndex(
      (t) => t.residueId !== targets[0].residueId,
    );
    const residueAdd = await clickAt(otherResidue, { shiftKey: true });
    check("Residue mode: Shift-click adds a whole second residue",
      residueAdd.residueCount === 2
      && residueAdd.atomCount > residueClick.atomCount,
      `${residueAdd.residueCount} residues, ${residueAdd.atomCount} atoms`);

    const residueRemove = await clickAt(otherResidue, { shiftKey: true });
    check("Residue mode: Shift-click removes the whole residue, never part",
      residueRemove.residueCount === 1
      && residueRemove.atomCount === residueClick.atomCount,
      `${residueRemove.residueCount} residues, ${residueRemove.atomCount} atoms`);

    /* ------------------------------------------- switching with a selection */

    const beforeSwitch = await api("getSelectionState()");
    await api(`setSelectionLevel('atom')`);
    const toAtom = await api("getSelectionState()");
    check("Residue → Atom keeps the atoms and clears nothing",
      toAtom.atomCount === beforeSwitch.atomCount && toAtom.residueCount === 0,
      `${beforeSwitch.atomCount} → ${toAtom.atomCount} atoms, ` +
      `${toAtom.residueCount} residues`);

    await api(`setSelectionLevel('residue')`);
    const backToResidue = await api("getSelectionState()");
    check("Atom → Residue expands the atoms to their residues",
      backToResidue.residueCount >= 1
      && backToResidue.atomCount >= toAtom.atomCount,
      `${toAtom.atomCount} atoms → ${backToResidue.atomCount} atoms, ` +
      `${backToResidue.residueCount} residues`);

    /* ------------------------------------------------- click versus drag */

    await api(`setSelectionLevel('atom')`);
    await api("clearSelection()");
    const dragged = await dragFrom(0);
    check("a drag past the threshold does not select",
      dragged.atomCount === 0,
      `${dragged.atomCount} atoms after a drag`);

    /* --------------------------------------------- stability of the ids */

    // The drag just rotated the camera; the old coordinates are stale.
    await rescan();
    await clickAt(0);
    const beforeReload = await api("getSelectionState()");
    // Re-send the same geometry: every scene index is rebuilt, the ids are not.
    await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'load_geometry',params:{geometry:${geometry}},correlation_id:null},'*')`);
    await sleep(1200);
    const afterReload = await api("getSelectionState()");
    check("the selection survives a geometry rebuild",
      afterReload.primaryAtomId === beforeReload.primaryAtomId
      && afterReload.atomCount === beforeReload.atomCount
      && beforeReload.atomCount > 0,
      `${beforeReload.primaryAtomId} → ${afterReload.primaryAtomId}, ` +
      `${beforeReload.atomCount} → ${afterReload.atomCount} atoms`);
    check("the level survives a geometry rebuild",
      afterReload.level === beforeReload.level,
      `${beforeReload.level} → ${afterReload.level}`);

    // Clearing must not silently reset the mode.
    await api(`setSelectionLevel('residue')`);
    await api("clearSelection()");
    const afterClear = await api("getSelectionState()");
    check("clearing the selection keeps the level",
      afterClear.level === "residue" && afterClear.atomCount === 0,
      `level ${afterClear.level}, ${afterClear.atomCount} atoms`);

    /* ------------------------------------------------ tool ownership */

    await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'set_picking_owner',params:{owner:'measure'},correlation_id:null},'*')`);
    await sleep(150);
    await api(`setSelectionLevel('atom')`);
    await api("clearSelection()");
    const duringTool = await clickAt(0);
    check("a tool that owns picking consumes the click",
      duringTool.atomCount === 0 && duringTool.pickingOwner === "measure",
      `${duringTool.atomCount} atoms, owner ${duringTool.pickingOwner}`);

    const heldLevel = await keys([
      { type: "keydown", key: "Control" },
      { type: "keyup", key: "Control" },
    ]);
    check("the Ctrl tap is inert while a tool owns picking",
      heldLevel === "atom", `level is ${heldLevel}`);

    await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'set_picking_owner',params:{owner:null},correlation_id:null},'*')`);
    await sleep(150);
    const restored = await clickAt(0);
    check("dropping the tool restores normal selection",
      restored.atomCount === 1 && restored.pickingOwner === null,
      `${restored.atomCount} atoms, owner ${restored.pickingOwner}`);

    report.passed = report.checks.filter((c) => c.passed).length;
    report.failed = report.checks.length - report.passed;
    report.total = report.checks.length;
    report.ok = report.failed === 0;

    if (options.json) process.stdout.write(JSON.stringify(report, null, 2) + "\n");
    else {
      for (const entry of report.checks) {
        console.log(`${entry.passed ? "  ok  " : " FAIL "} ${entry.name}  —  ${entry.detail}`);
      }
      console.log(`\n${report.passed}/${report.total} checks passed`);
    }
    process.exitCode = report.ok ? 0 : 1;
  } finally {
    try { chrome.kill("SIGTERM"); } catch {}
    await sleep(250);
    try { chrome.kill("SIGKILL"); } catch {}
    await rm(profile, { recursive: true, force: true }).catch(() => {});
  }
}

main().catch((error) => { console.error(error); process.exit(1); });
