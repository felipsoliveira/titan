#!/usr/bin/env node
/**
 * The selection-over-representation policy, checked in a real renderer.
 *
 * The rule under test is one line:
 *
 *     visibleAtom = representationAllowsAtom OR atomIsSelected
 *
 * and the same for bonds. It is here rather than in a source-reading test
 * because the defect it exists to catch — a cartoon returning from the atom
 * and bond passes before either issued a draw call — is invisible to every
 * counter the viewer exposes and to any amount of reading. The only way to
 * know is to trace the frame and count the instances the shader kept.
 *
 * Emits one JSON report of named steps, each ok or not, with the numbers.
 *
 *   node tools/probe_selection_over_cartoon.mjs --geometry g.json [--headed]
 */

import { spawn } from "node:child_process";
import { readFile, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

function args(argv) {
  const out = {
    geometry: null,
    url: "file:///home/girias/projects/MDsimplify/viewer/index.html?titan-test-api=1",
    residue: "THR A/2",
    other: "LYS A/50",
    headed: false,
  };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--headed") out.headed = true;
    else if (argv[i].startsWith("--")) out[argv[i].slice(2)] = argv[++i];
  }
  return out;
}

const options = args(process.argv.slice(2));
const profile = await mkdtemp(join(tmpdir(), "titan-selrep-"));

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
if (!options.headed) chromeArgs.unshift("--headless=new", "--use-angle=swiftshader", "--enable-unsafe-swiftshader");
const chrome = spawn("/usr/bin/google-chrome", chromeArgs, { stdio: "ignore" });

const report = { steps: [], console: [] };
const step = (name, ok, detail, data) => {
  report.steps.push({ name, ok: !!ok, detail: detail || "", data: data || null });
};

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
      if (text) report.console.push(text.slice(0, 300));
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
      throw new Error(JSON.stringify(result.exceptionDetails).slice(0, 800));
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
  const represent = async (name) => {
    await orbit("workspace_command", {
      command_id: `representation.${name}`, parameters: {}, atoms: [],
    });
    await sleep(700);
  };
  //: The command the context menu sends. Selecting marks; *this* draws — so
  //: every step below that expects sticks has to ask for them.
  const reveal = async (atoms, hide) => {
    await orbit("workspace_command", {
      command_id: `representation.${hide ? "hide" : "show"}_sticks`,
      parameters: {}, atoms,
    });
    await sleep(400);
  };
  const passOf = (trace, name) => trace.passes.find((p) => p.pass === name) || {};

  /* **The radii of what is drawn, not of the scene.**
   *
   * `spheres.radiusScale` is the *scene's*, which under a cartoon with one
   * residue in sticks describes atoms the pass is culling — it reported
   * `max(r*0.32, 0.18)` for four atoms drawn at `max(r*0, 0.16)`. `radii` is
   * keyed by representation slot and holds only the slots something eligible
   * carries, so this reads the picture. A stick model is one radius for every
   * element (zero scale) and a joint the width of the rod. */
  const isAStickModel = (spheres, bonds) => {
    const drawn = Object.values(spheres.radii || {});
    const rods = Object.values(bonds.radii || {});
    if (!drawn.length || !rods.length) return false;
    return drawn.every((r) => r.radiusScale === 0)
      && rods.every((b) => drawn.every((r) => r.minRadius === b.bondRadius));
  };
  const describeRadii = (spheres, bonds) =>
    Object.entries(spheres.radii || {}).map(
      ([slot, r]) => `slot ${slot}: max(r*${r.radiusScale}, ${r.minRadius})`,
    ).join("; ")
    + " | bonds " + Object.entries(bonds.radii || {}).map(
      ([slot, b]) => `slot ${slot}: ${b.bondRadius}`,
    ).join("; ");

  /* The atoms of a selection a reveal draws under a cartoon: its side chain.
   * The ribbon is already drawing N, C and O, and drawing them again puts
   * sticks inside an opaque surface where the halo rings them through it. */
  const SUPPRESSED = new Set([
    "N", "C", "O", "OXT",
    "P", "OP1", "OP2", "O5'", "C5'", "C4'", "C3'", "O3'", "O4'", "C2'",
  ]);
  const sideChain = (atomIds) => atomIds.filter(
    (id) => !SUPPRESSED.has(String(id).split(":").pop().trim()),
  );

  /* --- the renderer under test must be the one drawing ---------------- */
  const health = await api("getRendererHealth()");
  report.renderer = health.kind;
  step(
    "webgl2 is the renderer", health.webgl2,
    `renderer is ${health.kind}; ${JSON.stringify(health.fallback)}`,
    health,
  );
  if (!health.webgl2) throw new Error("WebGL2 did not start");

  const geometry = await readFile(options.geometry, "utf8");
  await ev(`window.postMessage({channel:'titan/orbit',protocol_version:1,command:'load_geometry',params:{geometry:${geometry}},correlation_id:null},'*')`);
  await sleep(1800);

  const primary = await api(`findResidueAtomIndex(${JSON.stringify(options.residue)})`);
  const other = await api(`findResidueAtomIndex(${JSON.stringify(options.other)})`);
  if (primary < 0) throw new Error(`fixture has no ${options.residue}`);

  /* --- 1. cartoon with nothing selected -------------------------------- */
  await represent("cartoon");
  await api("clearSelection()");
  let trace = await api("traceFrame()");
  step(
    "cartoon draws no polymer atoms when nothing is selected",
    passOf(trace, "spheres").requested === false
      && passOf(trace, "bonds").requested === false,
    `spheres=${JSON.stringify(passOf(trace, "spheres").requested)} `
      + `bonds=${JSON.stringify(passOf(trace, "bonds").requested)}`,
    { spheres: passOf(trace, "spheres"), bonds: passOf(trace, "bonds") },
  );
  step(
    "cartoon itself is drawn",
    passOf(trace, "cartoon").requested === true
      && passOf(trace, "cartoon").indexCount > 0,
    JSON.stringify(passOf(trace, "cartoon")),
  );

  /* --- 2. cartoon + one atom ------------------------------------------- */
  await api("setSelectionLevel('atom')");
  await api(`selectAtomIndex(${primary}, {})`);
  await sleep(150);
  trace = await api("traceFrame()");
  step(
    "selecting an atom under a cartoon draws no sticks by itself",
    passOf(trace, "spheres").requested === false
      && trace.representation.drawSelection === 0,
    `spheres=${JSON.stringify(passOf(trace, "spheres").requested)} `
      + `drawSelection=${trace.representation.drawSelection}`,
    { selection: trace.selection, representation: trace.representation },
  );
  await reveal([primary]);
  trace = await api("traceFrame()");
  const atomSpheres = passOf(trace, "spheres");
  const atomBonds = passOf(trace, "bonds");
  /* **One atom asked for, the residue's side chain drawn.**
   *
   * A bond is drawn when *either* end carries the byte, and the sphere only at
   * the revealed atom — so revealing one atom drew rods to atoms nobody drew,
   * ending in open cylinders hanging in space. It was reported from a picture
   * of a leucine: a Y of three hollow tubes. One step out along the bonds does
   * not fix it and no fixed number does, because each step makes a new fringe;
   * the residue terminates it, and it is what the user means by "sticks on
   * this leucine".
   *
   * The check is the *shape*, not a count: every rod ends at a drawn atom, or
   * inside the ribbon at a backbone atom the ribbon is already drawing. That
   * leaves exactly the one stub the residue-level reveal has always had. */
  step(
    "revealing one atom draws its side chain, with no rod ending in mid-air",
    atomSpheres.requested === true
      && atomSpheres.eligible > 1
      && atomBonds.eligible - atomSpheres.eligible <= 2,
    `spheres=${atomSpheres.eligible} bonds=${atomBonds.eligible} `
      + `selection=${trace.selection.atomCount}`,
    { selection: trace.selection, spheres: atomSpheres, bonds: atomBonds },
  );
  /* `drawScene` is the reveal's own atoms now, not zero: a reveal promotes the
   * side chain it draws, and that is the whole of what is promoted. The
   * property is that everything *else* stays present-but-undrawn under the
   * ribbon — which is the count that was being asserted through `=== 0` back
   * when a reveal was a single atom. */
  step(
    "unrevealed atoms stay hidden under the cartoon",
    trace.representation.drawPresent > 0
      && trace.representation.drawScene === passOf(trace, "spheres").eligible
      && trace.representation.drawPresent
         > trace.representation.drawScene * 10,
    JSON.stringify(trace.representation),
  );
  await reveal([], true);

  /* --- 3. cartoon + a whole residue ------------------------------------ */
  await api("setSelectionLevel('residue')");
  await api(`selectAtomIndex(${primary}, {})`);
  await sleep(150);
  const selected = await api("getSelectionState()");
  const expected = sideChain(selected.atomIds).length;
  await reveal(selected.atoms);
  trace = await api("traceFrame()");
  const resSpheres = passOf(trace, "spheres");
  const resBonds = passOf(trace, "bonds");
  step(
    "the residue's side chain is drawn, and the backbone the ribbon has is not",
    resSpheres.eligible === expected
      && expected > 1 && expected < trace.selection.atomCount,
    `eligible=${resSpheres.eligible} sideChain=${expected} `
      + `selected=${trace.selection.atomCount}`,
    { selection: trace.selection, spheres: resSpheres, sideChain: expected },
  );
  /* A bond is drawn when *either* end is, so the side chain arrives with the
   * two stubs that join it to the backbone — which is the joint, and is inside
   * the ribbon where nothing can see it. The renderer and the report have to
   * agree about the count; that they do is the check. */
  step(
    "the side chain's own bonds are drawn",
    resBonds.requested === true && resBonds.eligible > 0
      && resBonds.eligible === trace.selection.bondCount,
    `eligible=${resBonds.eligible} bonds=${trace.selection.bondCount}`,
    { bonds: resBonds },
  );
  step(
    "and it is drawn as sticks, not as beads",
    isAStickModel(resSpheres, resBonds),
    describeRadii(resSpheres, resBonds),
    { spheres: resSpheres.radii, bonds: resBonds.radii },
  );
  step(
    "the rest of the polymer stays a cartoon",
    passOf(trace, "cartoon").requested === true
      && trace.representation.drawScene === 0
      && trace.representation.name === "cartoon",
    `representation=${trace.representation.name} `
      + `drawScene=${trace.representation.drawScene}`,
  );

  /* --- 4. two residues, far apart -------------------------------------- */
  if (other >= 0) {
    await api(`selectAtomIndex(${other}, {mode:'toggle'})`);
    await sleep(150);
    const both = await api("getSelectionState()");
    await reveal(both.atoms);
    trace = await api("traceFrame()");
    const bothExpected = sideChain(both.atomIds).length;
    step(
      "a second, distant residue adds to the pass rather than replacing it",
      passOf(trace, "spheres").eligible === bothExpected
        && bothExpected > expected,
      `eligible=${passOf(trace, "spheres").eligible} sideChains=${bothExpected} `
        + `was=${expected}`,
      { residues: trace.selection.residueUid, selection: trace.selection },
    );
  }
  await reveal([], true);

  /* --- 5. cartoon -> sticks -> cartoon --------------------------------- */
  await api("setSelectionLevel('residue')");
  await api(`selectAtomIndex(${primary}, {})`);
  await sleep(150);
  const before = await api("getSelectionState()");
  await reveal(before.atoms);
  await represent("sticks");
  const during = await api("getSelectionState()");
  await represent("cartoon");
  await sleep(150);
  trace = await api("traceFrame()");
  const after = await api("getSelectionState()");
  step(
    "the selection survives cartoon -> sticks -> cartoon",
    JSON.stringify(before.atomIds.slice().sort())
      === JSON.stringify(after.atomIds.slice().sort())
      && JSON.stringify(during.atomIds.slice().sort())
        === JSON.stringify(after.atomIds.slice().sort()),
    `before=${before.atomIds.length} during=${during.atomIds.length} `
      + `after=${after.atomIds.length}`,
    { before: before.atomIds, during: during.atomIds, after: after.atomIds },
  );
  /* The reveal used to be a style as well as a set of draw bytes, and
   * `setQuality` takes the whole style at once — so a representation installed
   * over it put the residue back at the quality tier's radii, a row of beads
   * where the sticks had been. The residue now carries its representation
   * itself, which is out of that call's reach; the round trip is still driven
   * because "out of reach" is the claim under test. */
  step(
    "and reappears, still as sticks, after the round trip",
    passOf(trace, "spheres").eligible === expected
      && passOf(trace, "bonds").eligible > 0
      && isAStickModel(passOf(trace, "spheres"), passOf(trace, "bonds")),
    `spheres=${passOf(trace, "spheres").eligible} `
      + `bonds=${passOf(trace, "bonds").eligible} sideChain=${expected} | `
      + describeRadii(passOf(trace, "spheres"), passOf(trace, "bonds")),
  );
  await reveal([], true);

  /* --- 5b. a representation acts on the selection ----------------------
   *
   * The complaint this section exists for, in the user's words: the six
   * representation commands sat in a *selection* menu and restyled the whole
   * protein. They "parecem agir e mudam a proteína toda". So the property is
   * not "the selection changed" — it is "and nothing else did", which needs
   * the rest of the structure measured before and after, not just the part
   * that was asked about.
   */
  const representOn = async (name, atoms) => {
    await orbit("workspace_command", {
      command_id: `representation.${name}`, parameters: {}, atoms,
    });
    await sleep(600);
  };

  await represent("ball_and_stick");
  await api("setSelectionLevel('residue')");
  await api(`selectAtomIndex(${primary}, {})`);
  await sleep(150);
  const restyled = await api("getSelectionState()");
  let sceneBefore = await api("traceFrame()");
  const sceneAtomsBefore = passOf(sceneBefore, "spheres").eligible;

  await representOn("spheres", restyled.atoms);
  trace = await api("traceFrame()");
  const mixed = passOf(trace, "spheres");
  /* Two representations on screen at once, which is the whole point: the
   * selection at the van der Waals radius and everything else at
   * ball-and-stick's. One slot in `radii` means one representation, which is
   * the old behaviour whichever one it is. */
  step(
    "a representation asked for on a selection draws two representations",
    Object.keys(mixed.radii || {}).length === 2
      && mixed.eligible === sceneAtomsBefore
      && trace.representation.overrides.spheres === restyled.atoms.length,
    `slots=${JSON.stringify(mixed.radii)} eligible=${mixed.eligible} `
      + `was=${sceneAtomsBefore} overrides=${JSON.stringify(trace.representation.overrides)}`,
    { radii: mixed.radii, representation: trace.representation },
  );
  //: Float32, so the uniform that comes back is 0.2800000011920929. Comparing
  //: it to 0.28 exactly is a test of the upload precision, not of the policy.
  const near = (a, b) => Math.abs(a - b) < 1e-6;
  step(
    "and the scene keeps the representation it had",
    trace.representation.scene === "ball_and_stick"
      && (mixed.radii || {})["0"]
      && near(mixed.radii["0"].radiusScale, 0.28)
      && mixed.radii["4"] && near(mixed.radii["4"].radiusScale, 1),
    `scene=${trace.representation.scene} ${JSON.stringify(mixed.radii)}`,
  );

  /* And the ribbon, which is the case the user could not express at all:
   * "cartoon não funciona pra pôr a seleção em cartoon". It was disabled below
   * a chain because a ribbon was all-or-nothing.
   *
   * A *stretch*, not one residue: a sweep needs a tangent and one alpha carbon
   * has none, which is why the catalogue refuses a one-residue cartoon with
   * that reason rather than accepting it and drawing nothing. Six consecutive
   * residues from the fixture's own residue table. */
  await representOn("clear", restyled.atoms);
  const stretch = await api(`atomsOfResidueRun(${primary}, 6)`);
  await representOn("cartoon", stretch);
  trace = await api("traceFrame()");
  const ribbon = await api("getCartoonStats()");
  step(
    "cartoon asked for on a stretch draws a ribbon over that stretch only",
    passOf(trace, "cartoon").requested === true
      && ribbon.residues > 1
      && ribbon.residues < trace.structure.residueCount
      && trace.representation.scene === "ball_and_stick",
    `ribbonResidues=${ribbon.residues} of ${trace.structure.residueCount} `
      + `scene=${trace.representation.scene} `
      + `cartoon=${JSON.stringify(passOf(trace, "cartoon").requested)}`,
    { cartoon: ribbon, representation: trace.representation },
  );
  step(
    "and the rest of the structure is still drawn as atoms",
    passOf(trace, "spheres").requested === true
      && passOf(trace, "spheres").eligible > 0,
    `spheres=${JSON.stringify(passOf(trace, "spheres").requested)} `
      + `eligible=${passOf(trace, "spheres").eligible}`,
  );

  await representOn("clear", []);
  await represent("cartoon");

  /* --- 6. picking does not depend on the visual sphere pass ------------- */
  await api("clearSelection()");
  await sleep(120);
  trace = await api("traceFrame()");
  const visualOff = passOf(trace, "spheres").requested === false;
  const targets = await api("getPickTargets(8)");
  step(
    "the id buffer resolves over the cartoon with the visual pass off",
    visualOff && targets.length > 0 && targets.every((t) => t.residueId),
    `visual sphere pass requested=${passOf(trace, "spheres").requested}; `
      + `${targets.length} pick targets`,
    { targets: targets.slice(0, 4) },
  );
  if (targets.length) {
    await ev(`(() => {
      const c = document.getElementById('canvas').getBoundingClientRect();
      for (const type of ['pointerdown','pointerup','click']) {
        document.getElementById('canvas').dispatchEvent(new PointerEvent(type, {
          clientX: c.left + ${targets[0].x}, clientY: c.top + ${targets[0].y},
          bubbles: true, cancelable: true, pointerId: 1, isPrimary: true,
        }));
      }
      return true;
    })()`);
    await sleep(250);
    const clicked = await api("getSelectionState()");
    step(
      "a click on the ribbon selects the residue under it",
      !!clicked.residueId,
      `residue=${clicked.residueId} atoms=${clicked.atomCount}`,
      clicked,
    );
  }

  /* --- 7. every pass gets its own state -------------------------------- */
  await api("setSelectionLevel('residue')");
  await api(`selectAtomIndex(${primary}, {})`);
  await ev("window.__titan_test__.getPickTargets(2)");   // a pick pass, first
  await sleep(150);
  trace = await api("traceFrame()");
  const wanted = {
    cartoon: { framebuffer: "default", depthTest: true, depthMask: true, cullFace: true },
    bonds: { framebuffer: "default", depthTest: true, depthMask: true, cullFace: false },
    spheres: { framebuffer: "default", depthTest: true, depthMask: true, cullFace: false },
  };
  const wrong = [];
  for (const [name, want] of Object.entries(wanted)) {
    const got = passOf(trace, name).state;
    if (!got) { wrong.push(`${name}: never ran`); continue; }
    for (const [key, value] of Object.entries(want)) {
      if (got[key] !== value) wrong.push(`${name}.${key}=${got[key]} want ${value}`);
    }
    if (got.depthFunc !== "LEQUAL") wrong.push(`${name}.depthFunc=${got.depthFunc}`);
    if (String(got.colorMask) !== "true,true,true,true") {
      wrong.push(`${name}.colorMask=${got.colorMask}`);
    }
    if (got.error !== 0) wrong.push(`${name}.glError=${got.error}`);
  }
  step(
    "each pass runs under the state it needs, after a pick pass",
    wrong.length === 0, wrong.join("; "),
    { passes: trace.passes.map((p) => ({ pass: p.pass, state: p.state })) },
  );

  /* --- 8. an invalid shader is loud ------------------------------------ */
  for (const stage of ["vertex", "fragment"]) {
    const broken = stage === "vertex"
      ? "#version 300 es\nvoid main(){ gl_Position = not_a_thing; }"
      : "#version 300 es\nprecision highp float;\nout vec4 c;\nvoid main(){ c = nope; }";
    const probe = await api(
      `probeInvalidShader({stage:'${stage}', source:${JSON.stringify(broken)}})`,
    );
    step(
      `an invalid ${stage} shader fails loudly`,
      probe.available && probe.compiled === false
        && !!probe.threw
        && !!probe.failure
        && probe.failure.stage === stage
        && probe.failure.log.length > 0
        && probe.renderer === "webgl2",
      JSON.stringify(probe).slice(0, 400),
      probe,
    );
  }
  const healthAfter = await api("getRendererHealth()");
  step(
    "probing a broken shader leaves the live renderer alone",
    healthAfter.webgl2 && healthAfter.kind === "webgl2"
      && healthAfter.shaderFailure === null,
    JSON.stringify(healthAfter),
    healthAfter,
  );

  /* --- 9. the ribbon's own geometry ------------------------------------ */
  await api("setCartoonDebug(1)");
  await sleep(200);
  const triangles = await api("getCartoonTriangles({limit: 4})");
  const frames = await api("getCartoonFrames({limit: 4})");
  const shading = await api("getCartoonShading()");
  await api("setCartoonDebug(0)");
  step(
    "the ribbon is wound so its outward face is the front face",
    triangles.available && triangles.windingReversed === 0,
    `${triangles.windingReversed} of ${triangles.total} triangles inverted`,
    { windingReversed: triangles.windingReversed, total: triangles.total },
  );
  step(
    "the transported frame never flips or turns left-handed",
    frames.available && frames.flipped === 0 && frames.leftHanded === 0,
    `flipped=${frames.flipped} kinked=${frames.kinked} `
      + `leftHanded=${frames.leftHanded} of ${frames.total}`,
    frames,
  );
  step(
    "no part of the ribbon is left unlit",
    shading.available && shading.unlitFraction < 0.05,
    `${shading.unlit} of ${shading.vertices} vertices at flat ambient `
      + `(${(shading.unlitFraction * 100).toFixed(1)}%)`,
    shading,
  );

  /* --- 10. and the same claim, read off the framebuffer ----------------
   *
   * The check above recomputes the shader's arithmetic in JavaScript. It is
   * useful for saying *why*, and it is worthless as a guard: change the
   * shader and it keeps reporting what the model says. This one reads the
   * pixels that were actually drawn, so it fails whatever the reason.
   */
  await api("clearSelection()");
  await api("setViewpoint({yaw:0.9, pitch:0.35, zoom:1.6})");
  await sleep(250);
  const histogram = await api("getCanvasHistogram()");
  step(
    "the drawn ribbon has no flat dark patch",
    histogram.available
      && histogram.moleculePixels > 20000
      && histogram.darkFraction < 0.06,
    `${histogram.darkPixels} of ${histogram.moleculePixels} molecule pixels in `
      + `the darkest fifth (${(histogram.darkFraction * 100).toFixed(1)}%)`,
    histogram,
  );

  report.ok = report.steps.every((s) => s.ok);
  process.stdout.write(JSON.stringify(report, null, 2) + "\n");
  process.exitCode = report.ok ? 0 : 1;
} catch (error) {
  report.error = String(error && error.message || error);
  report.ok = false;
  process.stdout.write(JSON.stringify(report, null, 2) + "\n");
  process.exitCode = 1;
} finally {
  try { chrome.kill("SIGTERM"); } catch {}
  await sleep(250);
  try { chrome.kill("SIGKILL"); } catch {}
  await rm(profile, { recursive: true, force: true }).catch(() => {});
}
