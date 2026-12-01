/**
 * The TITAN window.
 *
 * One header, one pipeline, one contextual rail, one findings panel, and the
 * molecule in the middle. The viewport is a renderer, not a page: the shell
 * owns the chrome and talks to it over a versioned contract.
 *
 * Nothing here concludes that a step succeeded. Every state arrives on a
 * `RunRecord` the backend settled from the diagnostics it produced.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { CSSProperties } from "react";
import { invoke } from "@tauri-apps/api/core";
import { open as openDialog, save as saveDialog } from "@tauri-apps/plugin-dialog";

import { backend, onBackendEvent, onBackendLog, startBackend } from "./lib/backend";
import { OrbitClient, type OrbitEvent } from "./lib/orbit";
import type {
  BackendEvent, ComponentView, DiagnosticRecord, ProjectView, RunRecord, StepId,
} from "./lib/protocol";
import {
  ARTIFACT_KINDS, STEP_LABELS, consumable, resolveKind,
} from "./lib/protocol";
import { PipelineStrip } from "./components/PipelineStrip";
import { ToolBar, tools, type ToolId } from "./components/ToolBar";
import { ScenePanel } from "./components/ScenePanel";
import { SelectionLevelControl } from "./components/SelectionLevelControl";
import { Splitter } from "./components/Splitter";
import { useLevelTap } from "./lib/useLevelTap";
import { useResizableRail } from "./lib/useResizableRail";
import { SelectionsPanel } from "./components/SelectionsPanel";
import { TrajectoryTimeline } from "./components/TrajectoryTimeline";
import type { SelectionLevel } from "./lib/orbit";
import { ContextMenu } from "./components/ContextMenu";
import { Fold, InspectorTabs, type InspectorTab } from "./components/InspectorTabs";
import {
  AtomInspector, ChainInspector, ComponentInspector, DepictionPanel, ResidueInspector,
} from "./components/Inspector";
import { HierarchyPanel, SequencePanel } from "./components/SequencePanel";
import {
  AnalysisResultPanel, FindingPanel, MeasurementPanel, WorkspaceStatus,
} from "./components/AnalysisPanel";
import { useWorkspace } from "./lib/useWorkspace";
import { MEASUREMENT_ARITY, workspace } from "./lib/workspace";
import { ComponentPanel } from "./components/ComponentPanel";
import { StepPanel } from "./components/StepPanel";
import { DiagnosticList } from "./components/DiagnosticList";
import { Orbit } from "./components/Orbit";
import { ConfirmDialog } from "./components/ConfirmDialog";
import { EmptyState } from "./components/EmptyState";
import { FetchControl } from "./components/FetchControl";
import { explainFetchError, parseFetchRequest } from "./lib/exploration";
import { ExplorationPanel } from "./components/ExplorationPanel";
import { ConfidenceLegend } from "./components/ConfidenceLegend";
import { UnitSwitch } from "./components/UnitSwitch";
import { CommandLine, type CommandResult } from "./components/CommandLine";
import { SeriesChart } from "./components/SeriesChart";
import { LogDrawer } from "./components/LogDrawer";
import { CopilotPanel } from "./components/CopilotPanel";
import { announceBackend } from "./components/Splash";
import { firstMatching, installHarness, present } from "./lib/harness";
import { ProtocolStrip } from "./components/ProtocolStrip";
import { StagePanel } from "./components/StagePanel";
import { TrackingPanel, type TrackingState } from "./components/TrackingPanel";
import type {
  ProtocolEntry, ProtocolView, StageView, TrajectoryEntry, TrajectoryManifest,
} from "./lib/science";

/**
 * Where the backend lives. Configuration rather than discovery: this machine
 * has five MD toolkit installations and several Python environments, and searching
 * `PATH` finds whichever came first. ADR 0001.
 */
const BACKEND = {
  python: "/home/girias/miniforge3/envs/titan/bin/python",
  backendSrc: "/home/girias/projects/MDsimplify/backend/src",
};

const STEPS: StepId[] = ["inspect", "prepare", "parameterize", "build", "protocol"];

/** Scene artifacts, newest-wins. See the `sceneRun` comment. */
const SCENE_KINDS = new Set<string>([
  ARTIFACT_KINDS.inspectionScene,
  ARTIFACT_KINDS.preparedScene,
]);

/** The pipeline's shape, for the empty screen. Inert, with nothing claimed. */
const OUTLINE: ProjectView = {
  protocol_version: 1, project_id: "", name: "", root: "",
  structure_path: null, runs: [], created_at: "", updated_at: "",
  steps: STEPS.map((step) => ({
    step, label: STEP_LABELS[step], state: "pending" as const,
    depends_on: [], latest_run_id: null, available: true, unavailable_reason: "",
  })),
};

/** One observation of the live interface, taken while a run is in flight. */
interface Probe {
  at: number;
  runningStep: string | null;
  progress: number;
  label: string;
  cancelVisible: boolean;
  greenGlyphs: string[];
  /**
   * Steps rendering as `passed` whose run holds no artifacts.
   *
   * The precise form of the claim, and it took a real run to find the imprecise
   * one. The first version flagged "green while `progress < 1`", which fires on
   * the sample taken *after* the run finished — nothing is running then, so
   * `progress` falls back to 0 and a correctly-finished step looks like a
   * violation. This is checkable at any instant, including that one.
   */
  greenWithoutArtifacts: string[];
}

/**
 * Watch the interface while `work` runs, sampling every 40 ms.
 *
 * The claims this exists to test cannot be made after the fact: that Cancel was
 * reachable, and — the one that matters — that no step wore a green tick before
 * its artifacts existed. A report assembled from the final state would show a
 * finished run and prove nothing about the seconds in between.
 *
 * Progress is *not* sampled here; it is accumulated from `run.progress` events,
 * because a step can finish inside one sampling interval. Prepare on an
 * 11-residue peptide does: two samples, both outside the run, and a poll-based
 * check would have reported "progress never moved" for a run that emitted six
 * progress events.
 */
async function observing<T>(
  work: Promise<T>, probe: () => Probe, into: Probe[],
): Promise<T> {
  let done = false;
  const watch = (async () => {
    while (!done) {
      into.push(probe());
      await new Promise((r) => setTimeout(r, 40));
    }
  })();
  try {
    return await work;
  } finally {
    done = true;
    await watch;
    into.push(probe());
  }
}

/**
 * Drive the Inspect workspace end to end, before any tool has run.
 *
 * Every call goes through the same methods a click produces. Nothing here
 * addresses a pixel and nothing reconstructs a result: the selections, the
 * panels, the analyses and the drawing all come back from the backend, and this
 * function records what it was given so the checker can refuse a run where any
 * of them came back empty.
 */
async function exerciseWorkspace(
  push: (line: string) => void,
): Promise<Record<string, unknown>> {
  const out: Record<string, unknown> = {};
  try {
    const opened = await workspace.open();
    out.open = {
      atoms: opened.geometry.atom_count,
      bonds: opened.geometry.bond_count,
      tier: opened.geometry.detail.tier,
      drawn: opened.geometry.detail.atoms_drawn,
      total: opened.geometry.detail.atoms_total,
      timing: opened.timing,
    };
    push(`structure.open ${opened.geometry.atom_count} atoms, ${opened.geometry.bond_count} bonds`);

    // Selection, at three levels, on an atom the backend chose rather than one
    // this function guessed at.
    const atomSelection = await workspace.select({ level: "atom", atom_index: 0 });
    out.select_atom = {
      atoms: atomSelection.selection.atom_indices.length,
      level: atomSelection.selection.level,
      anchored: atomSelection.selection.anchors.length,
      menu_items: atomSelection.menu.commands.length,
      menu_available: atomSelection.menu.commands.filter(
        (c) => c.availability.available,
      ).length,
      menu_disabled_with_reason: atomSelection.menu.commands.filter(
        (c) => !c.availability.available && c.availability.reason.length > 0,
      ).length,
      header: atomSelection.menu.header,
    };

    const residueSelection = await workspace.select({ level: "residue", atom_index: 0 });
    out.select_residue = {
      atoms: residueSelection.selection.atom_indices.length,
      residues: residueSelection.selection.residue_ids.length,
    };
    const chainSelection = await workspace.select({ level: "chain", atom_index: 0 });
    out.select_chain = { atoms: chainSelection.selection.atom_indices.length };
    await workspace.select({ level: "atom", atom_index: 0 });

    // The panels.
    const atomPanel = await workspace.panel({ level: "atom", atom_index: 0 });
    const residuePanel = await workspace.panel({ level: "residue" });
    out.panels = {
      atom_id: (atomPanel.panel as { canonical_id: string }).canonical_id,
      atom_bonded: (atomPanel.panel as { bonded: unknown[] }).bonded.length,
      // The unknowns must say *why*, not be blank. A panel that shows a zero
      // charge where the charge is unknown is a claim nobody made.
      atom_unknowns_explained: [
        (atomPanel.panel as { formal_charge: { reason: string } }).formal_charge.reason,
        (atomPanel.panel as { partial_charge: { reason: string } }).partial_charge.reason,
      ].filter((reason) => reason.length > 0).length,
      residue_atoms: (residuePanel.panel as { atom_count: number }).atom_count,
    };

    // The hierarchy and the sequence.
    const tree = await workspace.hierarchy();
    const tracks = await workspace.sequence();
    out.hierarchy = { root: tree.tree.label, children: tree.tree.children.length };
    out.sequence = {
      tracks: tracks.tracks.length,
      residues: tracks.tracks.reduce((n, t) => n + t.residues.length, 0),
      gaps: tracks.tracks.reduce((n, t) => n + t.gaps.length, 0),
    };

    // An analysis, with its method and parameters.
    const contacts = await workspace.analyse("hydrogen_bonds");
    out.analysis = {
      kind: contacts.analysis.kind,
      hits: contacts.analysis.hits.length,
      has_method: contacts.analysis.method.length > 0,
      limitations: contacts.analysis.limitations.length,
    };

    // A measurement, completed with a second atom.
    const started = await workspace.startMeasurement("distance");
    const extended = await workspace.extendMeasurement(started.measurement.id, 1);
    out.measurement = {
      kind: extended.measurement.kind,
      value: extended.value.value,
      unit: extended.value.unit,
      text: extended.value.text,
      // Anchored, so it survives a reload. A cached number would not.
      anchors: extended.measurement.atoms.length,
    };

    // The 2D drawing, and its mapping back into the scene.
    const drawing = await workspace.depiction({ atom_index: 0 });
    out.depiction = {
      ok: drawing.depiction.svg.length > 0,
      unavailable: drawing.depiction.unavailable,
      style: drawing.depiction.style,
      mapped_atoms: (drawing.depiction.svg.match(/data-scene-atom=/g) ?? []).length,
      orders_known: drawing.depiction.bond_orders_known,
    };

    // A proposal. Inspect's only route to changing anything, and it changes
    // nothing now.
    await workspace.propose("protonation_review", "smoke", "smoke", "workflow.propose");
    await workspace.nameSelection("smoke-site", "", "smoke");
    const state = await workspace.state();
    out.workflow = {
      proposals: state.state.proposals.length,
      named: state.state.named_selections.length,
      inspect_complete: state.state.inspect_complete,
    };

    out.ok = true;
    push("workspace exercised ok");
  } catch (error) {
    out.ok = false;
    out.error = String(error);
    push(`workspace FAILED ${String(error)}`);
  }
  return out;
}

async function runSmoke(
  plan: { root: string; structure: string; report: string; hold?: boolean },
  push: (line: string) => void,
  probe: () => Probe,
  readScene: () => Record<string, unknown> | null,
  showStructure: (which: "original" | "prepared") => void,
  readProgressLog: () => { run_id: string; fraction: number; label: string }[],
): Promise<void> {
  const steps: Record<string, unknown> = {};
  try {
    steps.hello = await backend.hello();
    push("hello ok");
    steps.project = (await backend.createProject(plan.root, "smoke")).project;
    push("project.create ok");
    steps.structure = (await backend.setStructure(plan.structure)).project;
    push("project.set_structure ok");

    // The workspace, before Inspect has run.
    //
    // Everything below this comment happens with no tool having executed. If
    // any of it needed a completed inspection the sequence would fail here,
    // which is exactly the dependency the step was reorganised to remove.
    steps.workspace = await exerciseWorkspace(push);

    const inspectProbes: Probe[] = [];
    const { run } = await observing(
      backend.runInspect({ ph: 7.4 }), probe, inspectProbes,
    );
    steps.run = run;
    steps.inspect_probes = inspectProbes;
    push(`run.inspect ${run.state}`);

    // Prepare must have *become* available, rather than having been available
    // all along: the step depends on an inspection, and a control that is live
    // before its dependency has run is a control that can only fail.
    const afterInspect = (await backend.viewProject()).project;
    steps.prepare_available_after_inspect = afterInspect.steps.find(
      (s) => s.step === "prepare",
    )?.available;

    const prepareProbes: Probe[] = [];
    const proposals =
      ((readScene()?.proposals as { id: string; origin: string }[]) ?? [])
        .filter((p) => p.origin === "suggested")
        .map((p) => p.id);
    steps.proposed_operation_ids = proposals;

    const prepared = await observing(
      backend.runPrepare(proposals), probe, prepareProbes,
    );
    steps.prepare = prepared.run;
    steps.prepare_probes = prepareProbes;
    push(`run.prepare ${prepared.run.state}`);

    // Read every artifact back through the shell, so the report carries what a
    // user would actually be shown rather than what the record claims.
    const contents: Record<string, unknown> = {};
    for (const artifact of prepared.run.artifacts) {
      const kind = resolveKind(artifact.kind);
      if (kind === ARTIFACT_KINDS.preparedStructure) {
        const { content } = await backend.readArtifact(artifact.path);
        contents[kind] = {
          bytes: content.length,
          atom_lines: content.split("\n").filter((l) => l.startsWith("ATOM") ||
                                                        l.startsWith("HETATM")).length,
        };
      } else if (kind !== ARTIFACT_KINDS.preparedScene) {
        const { content } = await backend.readArtifact(artifact.path);
        contents[kind] = JSON.parse(content);
      }
    }
    steps.prepare_artifact_contents = contents;

    // The toggle, driven for real. The scene the viewport now holds is the
    // prepared one, and switching to it must not be a no-op.
    const scene = readScene();
    steps.scene_has_prepared = Boolean(scene?.prepared);
    if (scene?.prepared) {
      showStructure("prepared");
      await new Promise((r) => setTimeout(r, 400));
      steps.prepared_view = {
        original_atoms: (scene.original as { atoms: unknown[] }).atoms.length,
        prepared_atoms: (scene.prepared as { atoms: unknown[] }).atoms.length,
        mapping_entries: (scene.mapping as unknown[]).length,
      };
      showStructure("original");
    }

    // Parameterise. The step this slice exists for, driven the same way: real
    // progress, real Cancel, and the artifacts read back through the shell.
    const afterPrepare = (await backend.viewProject()).project;
    steps.parameterize_available_after_prepare = afterPrepare.steps.find(
      (s) => s.step === "parameterize",
    )?.available;

    const parameterizeProbes: Probe[] = [];
    const parameterized = await observing(
      backend.runParameterize({}), probe, parameterizeProbes,
    );
    steps.parameterize = parameterized.run;
    steps.parameterize_probes = parameterizeProbes;
    push(`run.parameterize ${parameterized.run.state}`);

    const parameterizeContents: Record<string, unknown> = {};
    for (const artifact of parameterized.run.artifacts) {
      const { content } = await backend.readArtifact(artifact.path);
      parameterizeContents[resolveKind(artifact.kind)] = JSON.parse(content);
    }
    steps.parameterize_artifact_contents = parameterizeContents;

    // The manifest, as the backend would hand it to a fresh window. The harness
    // compares this against the reply: two views of one run that disagree is a
    // failure regardless of what either of them says.
    steps.manifest = (await backend.refreshProject()).project;
    steps.progress_log = readProgressLog();
    steps.ok = true;
  } catch (error) {
    steps.ok = false;
    steps.error = String(error);
    push(`FAILED ${String(error)}`);
  }
  await invoke("smoke_report", { path: plan.report, body: JSON.stringify(steps) });
}

/**
 * Run a scripted sequence of *semantic* actions and pause after each one so an
 * external recorder can capture it.
 *
 * Coordinates were the previous mechanism and they lied: a step chip moved when
 * the pipeline grew from five entries to six, and the demo went on clicking
 * confidently in the wrong place. Here every action names what it wants, and a
 * missing target stops the run rather than being skipped.
 *
 * The handshake with the recorder is a file: the app writes the step it has
 * just completed, the shell script sees it, screenshots, and writes back.
 */
async function runScript(
  plan: {
    script: {
      action: string; target?: string; value?: number; text?: string; label: string;
      command?: string; params?: Record<string, unknown>;
    }[];
    marker: string; report: string;
  },
  push: (line: string) => void,
  sendToOrbit: (command: string, params: Record<string, unknown>) => void,
): Promise<void> {
  const api = (window as unknown as { __titan_test__?: Record<string, Function> })
    .__titan_test__;
  const done: Record<string, unknown>[] = [];
  if (!api) {
    await invoke("smoke_report", {
      path: plan.report,
      body: JSON.stringify({ ok: false, error: "the harness is not installed" }),
    });
    return;
  }

  for (const step of plan.script) {
    try {
      if (step.action === "wait") {
        await new Promise((r) => setTimeout(r, step.value ?? 1000));
      } else if (step.action === "click") {
        api.click(step.target!);
      } else if (step.action === "hover") {
        api.hover(step.target!);
      } else if (step.action === "range") {
        api.setRange(step.target!, step.value!);
      } else if (step.action === "fill") {
        api.fill(step.target!, step.text ?? "");
      } else if (step.action === "submit") {
        api.submit(step.target!);
      } else if (step.action === "click_first") {
        // "the first finding", not "finding-STRUCTURE.MISSING_HYDROGENS":
        // the demo should name the role, and fail when the role is empty.
        const testid = firstMatching(step.target!);
        if (!testid) throw new Error(`nothing matches ${step.target}*`);
        api.click(testid);
      } else if (step.action === "orbit") {
        // An atom inside a rendered viewport has no DOM node to name, so this
        // addresses it the way the renderer does: by topology index, over the
        // same Orbit command a click produces. That is more specific than a
        // pixel, not less — the pixel was only ever a guess at this index.
        sendToOrbit(step.command!, step.params ?? {});
        await new Promise((r) => setTimeout(r, 1200));
      } else if (step.action === "refresh") {
        // The reply is ignored: refreshing emits `project.updated`, and the
        // event listener is the single path by which project state changes.
        await backend.refreshProject();
      } else if (step.action === "require") {
        if (!api.exists(step.target!)) {
          throw new Error(`expected ${step.target} to be present`);
        }
      }
      await new Promise((r) => setTimeout(r, 600));
      done.push({ label: step.label, ok: true, state: api.getState() });
      push(`${step.label} ok`);
    } catch (error) {
      done.push({ label: step.label, ok: false, error: String(error) });
      push(`${step.label} FAILED ${String(error)}`);
      await invoke("smoke_report", {
        path: plan.report, body: JSON.stringify({ ok: false, steps: done }),
      });
      return;
    }
    // Tell the recorder which step just finished, and wait for its acknowledgement.
    await invoke("smoke_report", { path: plan.marker, body: step.label });
    for (let i = 0; i < 60; i++) {
      const seen = (await invoke("smoke_marker", { path: plan.marker })) as string;
      if (seen === "") break;
      await new Promise((r) => setTimeout(r, 200));
    }
  }
  await invoke("smoke_report", {
    path: plan.report, body: JSON.stringify({ ok: true, steps: done }),
  });
}

type Connection = "starting" | "ready" | "failed";

interface SceneDiagnostic { id: string; code: string; residue_ids: string[] }

const INITIAL_TRACKING: TrackingState = {
  camera: null, representation: null, temporal: null,
  inputSpace: null, outputSpace: null, targetLabel: null, targetIndices: [],
  alignment: null, rmsd: null, checkpoint: null, framesReplayed: null,
  environment: null, radius: null, measurement: null,
};

export default function App() {
  const [connection, setConnection] = useState<Connection>("starting");
  const [connectionError, setConnectionError] = useState("");
  const [project, setProject] = useState<ProjectView | null>(null);
  const [selectedStep, setSelectedStep] = useState<StepId>("inspect");
  const [logs, setLogs] = useState<string[]>([]);
  const [notice, setNotice] = useState("");
  /** The "Deseja salvar seu projeto?" question, shown when the brand is clicked on a temporary project. */
  const [confirmHome, setConfirmHome] = useState(false);
  const [closing, setClosing] = useState(false);
  const [scene, setScene] = useState<Record<string, unknown> | null>(null);
  const [activeFinding, setActiveFinding] = useState<string | null>(null);
  const [selection, setSelection] =
    useState<{ atom: string | null; residue: string | null }>({ atom: null, residue: null });
  const [recents, setRecents] = useState<{ name: string; root: string }[]>([]);
  const [structureView, setStructureView] =
    useState<"original" | "prepared">("original");
  const [components, setComponents] = useState<ComponentView[]>([]);
  const [selectedComponent, setSelectedComponent] = useState<string | null>(null);
  const [excludedComponents] = useState<string[]>([]);

  // Protocol and trajectory, read-only. Both are discovered in the project and
  // loaded from artifacts the backend produced; neither is computed here.
  const [protocols, setProtocols] = useState<ProtocolEntry[]>([]);
  const [protocol, setProtocol] = useState<ProtocolView | null>(null);
  const [stageId, setStageId] = useState<string | null>(null);
  const [pinnedStage, setPinnedStage] = useState<string | null>(null);
  const [trajectories, setTrajectories] = useState<TrajectoryEntry[]>([]);
  const [manifest, setManifest] = useState<TrajectoryManifest | null>(null);
  const [playback, setPlayback] = useState({ frame: 0, playing: false, speed: 1 });
  const [neighbours, setNeighbours] =
    useState<{ index: number; label: string; distance: number }[]>([]);
  const [tracking, setTracking] = useState<TrackingState>(INITIAL_TRACKING);
  const unlisten = useRef<(() => void)[]>([]);
  const orbit = useRef(new OrbitClient()).current;

  /**
   * The Inspect workspace.
   *
   * Opening a structure fills this; running Inspect only *adds findings* to
   * what it already holds. That is the split the whole step was reorganised
   * around: the viewport is live from the moment the file is parsed, and no
   * part of it waits for `reduce`, `propka3` or a detector pass.
   */
  const ws = useWorkspace(orbit, (line) => setLogs((c) => [...c.slice(-400), line]));
  const [runStartedAt, setRunStartedAt] = useState<number | null>(null);
  const [elapsed, setElapsed] = useState(0);
  const [inspectPhase, setInspectPhase] =
    useState<{ label: string; determinate: boolean } | null>(null);

  /**
   * Which inspector tab is open. The toolbar's Sequence, Tree (Hierarchy), 2D and Measure tools open their
   * tab, and read as pressed while it is the open one; pressing the open one goes back to Explore.
   */
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("about");

  /** Scene appearance floats over the viewport; it is not part of the rail. */
  const [scenePanelOpen, setScenePanelOpen] = useState(false);

  /**
   * The selection level, mirrored from the renderer, which owns it.
   *
   * Mirrored rather than owned: the renderer is where a click is interpreted,
   * so it must be the one place the level lives. This copy exists only so the
   * control can be drawn, and it is corrected by `selection_level_changed`
   * whenever the renderer's own Ctrl tap fires.
   */
  const [selectionLevel, setSelectionLevel] = useState<SelectionLevel>("residue");

  /**
   * The same level, readable from the Orbit handler.
   *
   * `onOrbitEvent` is deliberately stable — an empty dependency list — so it
   * cannot read `selectionLevel` from the closure: it would forever see the
   * value from the first render, which is `"atom"`. That is precisely how a
   * click at Residue level came to select a single atom in the desktop app
   * while the same click in a browser selected the whole residue. The ref is
   * written wherever the state is, never separately.
   */
  const selectionLevelRef = useRef<SelectionLevel>("atom");
  const applySelectionLevel = useCallback((level: SelectionLevel) => {
    selectionLevelRef.current = level;
    setSelectionLevel(level);
  }, []);

  /**
   * What is selected right now, readable from the Orbit handler.
   *
   * Same reason as `selectionLevelRef`: `onOrbitEvent` has an empty dependency
   * list, so anything it reads from the closure is frozen at the first render —
   * and "is anything selected" read as `false` forever is exactly the bug that
   * would reintroduce right-click stealing the selection. Mirrored from the
   * backend's own `selection`, so it is in the same index space the menu's
   * commands act in.
   */
  const selectionAtomsRef = useRef<Set<number>>(new Set());
  useEffect(() => {
    selectionAtomsRef.current = new Set(ws.ui.selection?.atom_indices ?? []);
  }, [ws.ui.selection]);

  // Both rails are the user's to size. The defaults stay compact so the molecule gets
  // the dominant area; a drag still lets a detailed inspector breathe when needed.
  const pipelineRail = useResizableRail("titan.rail.pipeline.v2", {
    initial: 150, min: 132, max: 300, edge: "left",
  });
  const inspectorRail = useResizableRail("titan.rail.inspector.v2", {
    // ~320 px at the normal 1440 px window: enough for tab labels and facts,
    // without taking a quarter of the molecule's horizontal field.
    initial: Math.min(320, Math.max(260, Math.round(window.innerWidth * 0.23))), min: 260, max: 560, edge: "right",
  });

  // Refs, not state, because the smoke sequence runs inside one effect and a
  // closure over `project` would sample the value it had when that effect
  // started — which is `null`, for the whole run.
  const projectRef = useRef<ProjectView | null>(null);
  const sceneRef = useRef<Record<string, unknown> | null>(null);

  /**
   * What the interface looks like right now, for the release harness.
   *
   * `greenGlyphs` is the important field: it names every step currently
   * rendering as `passed`. The harness fails if a step appears in it before its
   * artifacts exist, which is the exact defect this whole slice removes — a
   * green tick that meant "nothing complained" rather than "the output was read
   * back". It is read off the DOM, because that is what a user sees.
   */
  const probe = useCallback((): Probe => {
    const current = projectRef.current;
    const running = current?.steps.find((s) => s.state === "running") ?? null;
    const run = current?.runs.find((r) => r.run_id === running?.latest_run_id);
    const green = (current?.steps ?? []).filter((s) => s.state === "passed");
    return {
      at: Date.now(),
      runningStep: running?.step ?? null,
      progress: run?.progress ?? 0,
      label: run?.progress_label ?? "",
      cancelVisible: present("cancel-run"),
      greenGlyphs: green.map((s) => s.step),
      greenWithoutArtifacts: green
        .filter((s) => {
          const record = current?.runs.find((r) => r.run_id === s.latest_run_id);
          return !record || record.artifacts.length === 0;
        })
        .map((s) => s.step),
    };
  }, []);

  /**
   * Every `run.progress` the backend emitted, in order.
   *
   * The release harness reads this rather than polling, because a step can
   * finish inside one sampling interval — Prepare on a small peptide does — and
   * a poll-based check then reports "progress never moved" for a run that
   * emitted six events. This is the work's own account of itself.
   */
  const progressLog = useRef<
    { at: number; run_id: string; fraction: number; label: string }[]
  >([]);

  const handleEvent = useCallback((event: BackendEvent) => {
    if (event.type === "run.progress" && event.run_id) {
      progressLog.current.push({
        at: Date.now(),
        run_id: event.run_id,
        fraction: Number(event.payload.fraction ?? 0),
        label: String(event.payload.label ?? ""),
      });
    }
    switch (event.type) {
      case "project.opened":
      case "project.updated":
        setProject(event.payload.project as ProjectView);
        break;
      case "run.started":
        setRunStartedAt(Date.now());
        if ((event.payload.run as RunRecord | undefined)?.step === "inspect") {
          ws.setPhase("inspect_running");
        }
        setProject((c) => patchRun(c, event.payload.run as RunRecord));
        break;
      case "run.progress":
        setProject((c) =>
          c && event.run_id
            ? {
                ...c,
                runs: c.runs.map((run) =>
                  run.run_id === event.run_id
                    ? {
                        ...run,
                        progress: Number(event.payload.fraction ?? run.progress),
                        progress_label: String(event.payload.label ?? ""),
                      }
                    : run,
                ),
              }
            : c,
        );
        break;
      // Which phase of the run is executing, in the backend's own words, and
      // whether it has numeric progress at all. `reduce` and `propka3` do not,
      // so the interface shows activity rather than a percentage nobody
      // computed.
      case "run.phase":
        setInspectPhase({
          label: String(event.payload.label ?? ""),
          determinate: Boolean(event.payload.determinate),
        });
        break;
      case "run.finished": {
        const record = event.payload.run as RunRecord;
        setProject((c) => patchRun(c, record));
        setRunStartedAt(null);
        setInspectPhase(null);
        if (record.step === "inspect") {
          if (record.state === "cancelled") ws.setPhase("inspect_cancelled");
          else if (record.state === "failed") ws.setPhase("inspect_failed");
          else void ws.attachFindings();
        }
        break;
      }
      case "run.cancelled":
        setNotice(
          event.payload.signalled === false
            ? "The run had already finished; there was nothing left to stop."
            : "Run cancelled. The tools it had started were stopped.",
        );
        break;
      // A structure is on screen. Not a run, and never rendered as one.
      case "structure.opened":
        setLogs((c) => [
          ...c.slice(-400),
          `[structure] ${Number(event.payload.atom_count).toLocaleString()} atoms, ` +
            `${Number(event.payload.bond_count).toLocaleString()} bonds, ` +
            `tier ${String(event.payload.tier)} ` +
            `(parse ${event.payload.parse_ms} ms, geometry ${event.payload.geometry_ms} ms)`,
        ]);
        break;
      case "run.invalidated":
        setNotice(
          `${String(event.payload.step)} is out of date: ${String(event.payload.reason)}`,
        );
        break;
      case "run.log":
        setLogs((c) => [...c.slice(-400), String(event.payload.line)]);
        break;
      case "error":
        setLogs((c) => [...c.slice(-400), String(event.payload.detail)]);
        break;
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        // Listeners first. Registered after the backend starts, they miss every
        // event the opening sequence emits and the interface sits on its empty
        // state while the run has already finished.
        unlisten.current.push(await onBackendEvent(handleEvent));
        unlisten.current.push(
          await onBackendLog((line) => setLogs((c) => [...c.slice(-400), line])),
        );

        await startBackend(BACKEND);
        const hello = await backend.hello();
        if (cancelled) return;
        if (hello.protocol_version !== 1) {
          throw new Error(`backend speaks protocol v${hello.protocol_version}`);
        }
        setConnection("ready");
        announceBackend("ready");

        const plan = (await invoke("smoke_plan")) as
          | { root: string; structure: string; report: string; hold?: boolean }
          | null;
        if (plan) {
          await runSmoke(
            plan,
            (line) => setLogs((c) => [...c, `[smoke] ${line}`]),
            probe,
            () => sceneRef.current,
            (which) => {
              setStructureView(which);
              orbit.send("set_view", { which });
            },
            () => progressLog.current,
          );
          const scripted = plan as unknown as {
            script?: { action: string; target?: string; value?: number; label: string }[];
            marker?: string; report: string;
          };
          if (scripted.script && scripted.marker) {
            // A scripted launch is an explicit opt-in to the automation surface,
            // exactly as `?titan-test-api=1` is in the browser. The Tauri
            // window has no query string to carry that flag, so the plan itself
            // is the gate — and a normal launch, which has no plan, still has
            // no harness.
            document.documentElement.dataset.titanTestApi = "1";
            installHarness(new URLSearchParams("titan-test-api=1"),
                           () => snapshot.current);
            await runScript(
              { script: scripted.script, marker: scripted.marker,
                report: scripted.report.replace(".json", ".script.json") },
              (line) => setLogs((c) => [...c, `[script] ${line}`]),
              (command, params) =>
                orbit.send(command as Parameters<typeof orbit.send>[0], params),
            );
          }
          if (!plan.hold) await invoke("smoke_finish");
        }
      } catch (error) {
        if (cancelled) return;
        setConnection("failed");
        announceBackend("failed");
        setConnectionError(String(error));
      }
    })();

    return () => {
      cancelled = true;
      unlisten.current.forEach((fn) => fn());
      unlisten.current = [];
    };
  }, [handleEvent]);

  projectRef.current = project;
  sceneRef.current = scene;

  // The automation surface reads through this ref, so it always sees the
  // current render rather than the closure it was installed with.
  const snapshot = useRef<Record<string, unknown>>({});
  snapshot.current = {
    connection, projectName: project?.name ?? null,
    structure: project?.structure_path ?? null,
    selectedStep,
    steps: project?.steps.map((s) => ({
      step: s.step, state: s.state, available: s.available,
    })) ?? [],
    findings: (project?.runs.find((r) => r.step === selectedStep)?.diagnostics ?? [])
      .map((d) => ({ code: d.code, severity: d.severity })),
    activeFinding,
    selection,
    hasScene: Boolean(scene),
    // For the automation surface only: whether the exploration side of
    // Inspect actually populated after a selection, and with what — not just
    // that the panel exists, but that it carries real chemistry.
    focusOnSelection: ws.ui.focusOnSelection,
    depiction: ws.ui.depiction
      ? { style: ws.ui.depiction.style, atoms: ws.ui.depiction.atoms?.length ?? 0 }
      : null,
    environment: ws.ui.environment.map((r) => ({ kind: r.kind, hits: r.hits.length })),
    protocol: protocol
      ? {
          name: protocol.name, stages: protocol.stages.map((s) => s.id),
          selectedStage: stageId, pinnedStage,
          restraint: (() => {
            const current = protocol.stages.find((s) => s.id === stageId);
            const projection = current?.restraint?.projection;
            return projection
              ? {
                  semantic: projection.semantic,
                  mask: projection.tool_mask,
                  topology: projection.topology_atom_count,
                  drawn: projection.scene_atom_count,
                  omitted: projection.omitted_by_detail,
                }
              : null;
          })(),
        }
      : null,
    // The selection's make-up and what it excludes that touches it. Read from
    // the panel's own data so automation asserts what is on screen.
    composition: (() => {
      const current = protocol?.stages.find((s) => s.id === stageId);
      const c = current?.restraint?.projection?.composition;
      return c
        ? {
            included: c.included.map((x) => [x.category, x.atoms]),
            contacts: c.contacts.map((x) => [
              x.residue_name, x.category, Number(x.distance_angstrom.toFixed(2)),
            ]),
            searched: c.contacts_searched,
          }
        : null;
    })(),
    protocolsAvailable: protocols.map((p) => p.name),
    trajectory: manifest
      ? {
          frames: manifest.frame_count, atoms: manifest.atom_count,
          total_time: manifest.total_time, space: manifest.coordinate_space,
        }
      : null,
    trajectoriesAvailable: trajectories.map((t) => t.name),
    playback, tracking, neighbours: neighbours.length,
    // Failures that arrive asynchronously — a checksum mismatch, an artifact
    // over the transport limit, a manifest that disagrees with its buffer —
    // land in the notice and the log, not in any control's state. Without them
    // here, automation sees only that a control was clicked and a panel never
    // appeared, and has to guess why.
    notice,
    lastLogs: logs.slice(-6),
  };

  useEffect(() => {
    installHarness(new URLSearchParams(window.location.search),
                   () => snapshot.current);
  }, []);

  const runs = project?.runs ?? [];
  const latestRun = useMemo(
    () => [...runs].reverse().find((r) => r.step === selectedStep) ?? null,
    [runs, selectedStep],
  );
  const diagnostics: DiagnosticRecord[] = latestRun?.diagnostics ?? [];

  /**
   * The scene stays while the selection moves.
   *
   * The molecule is the permanent centre, so it is taken from the most recent
   * run that produced one — not from whichever step happens to be selected.
   * Tying it to the selection blanked the viewport the moment a user clicked
   * Prepare to read why it was unavailable.
   *
   * A stale run's picture is still withdrawn: it describes a different input.
   */
  const sceneRun = useMemo(
    () =>
      [...runs]
        .reverse()
        .find(
          (r) =>
            // A run whose result nothing may consume is a run whose picture
            // nothing should show. `stale` describes a different input;
            // `failed` describes nothing at all, and its artifacts may be the
            // half of a set that got written.
            consumable(r.state) &&
            r.artifacts.some((a) => SCENE_KINDS.has(resolveKind(a.kind))),
        ) ?? null,
    [runs],
  );

  /* A boolean, not the payload: this decides *whether* a scene may replace the
   * structure, and re-running that on every new geometry object identity would
   * reload the scene for a reason that is not a change of answer. */
  const hasGeometry = Boolean(ws.ui.geometry);

  useEffect(() => {
    // The prepared scene wins when there is one: it carries both structures
    // and the mapping between them, which is what makes the toggle possible.
    // The inspection's scene carries the original only.
    const prepared = sceneRun?.artifacts.find(
      (a) => resolveKind(a.kind) === ARTIFACT_KINDS.preparedScene,
    );
    const inspection = sceneRun?.artifacts.find(
      (a) => resolveKind(a.kind) === ARTIFACT_KINDS.inspectionScene,
    );

    /* **An inspection scene does not replace a structure that is already there.**
     *
     * It is the *same* structure the geometry route loaded, re-encoded by the
     * older presentation layer, and re-encoded poorer. Measured on the charged
     * peptide, same file, same 161 atoms:
     *
     *     geometry route   161 atoms, 169 bonds, residues carry `role`
     *     scene route      161 atoms,   0 bonds, residues carry no `role`
     *
     * So loading it over a live viewport threw away every bond in the molecule
     * — Sticks, Lines and Ball-and-stick draw nothing, Select whole molecule
     * and the bonded analyses go unavailable with "no connectivity is
     * available" — and broke By component role, which reads a field the scene
     * does not have. All of it the moment Inspect finished, and none of it
     * anything Inspect decided: `sidecar.py` says in as many words that the
     * findings attach to the structure the user has been navigating and "do
     * not replace it". The backend kept that promise. The shell did not.
     *
     * The prepared scene still replaces, and must: it carries a *different*
     * structure and the mapping to it, which is the whole point of the toggle.
     * Findings reach the panels through `attach_findings`, not through here.
     */
    const artifact = prepared ?? (hasGeometry ? undefined : inspection);
    if (!artifact) {
      setScene(null);
      setStructureView("original");
      return;
    }
    let dropped = false;
    backend
      .readArtifact(artifact.path)
      .then(({ content }) => {
        if (!dropped) {
          setScene(JSON.parse(content));
          setStructureView("original");
        }
      })
      .catch((error) => setLogs((c) => [...c, String(error)]));
    return () => { dropped = true; };
  }, [sceneRun, hasGeometry]);

  /**
   * Which structure the viewport is showing.
   *
   * The renderer owns both and swaps between them; this is the label and the
   * command, never a second copy of the geometry. `scene.prepared` being null
   * is what makes the control absent rather than disabled — there is nothing to
   * switch to, and a dead toggle invites the reading that preparation produced
   * an identical structure.
   */
  const hasPrepared = Boolean(scene?.prepared);
  const showStructure = useCallback(
    (which: "original" | "prepared") => {
      setStructureView(which);
      orbit.send("set_view", { which });
    },
    [orbit],
  );

  /**
   * The operation ids Prepare may be sent, taken from the scene the backend
   * produced. Nothing here constructs an operation, and nothing invents an id:
   * an id this list does not contain is one the backend will refuse.
   */
  const proposedOperationIds = useMemo(
    () =>
      ((scene?.proposals as { id: string; origin: string }[] | undefined) ?? [])
        .filter((p) => p.origin === "suggested")
        .map((p) => p.id),
    [scene],
  );

  /**
   * The components, merged from the two artifacts that describe them.
   *
   * The inventory says what each component *is* and the evidence for it; the
   * manifest says what happened to it. Both are read as written — nothing here
   * recomputes a category, a route or a charge, because all three are
   * statements about a bond graph this process has never seen.
   */
  const parameterizeRun = useMemo(
    () => [...runs].reverse().find((r) => r.step === "parameterize") ?? null,
    [runs],
  );

  useEffect(() => {
    const find = (kind: string) =>
      parameterizeRun?.artifacts.find((a) => resolveKind(a.kind) === kind);
    const inventoryArtifact = find(ARTIFACT_KINDS.componentInventory);
    const manifestArtifact = find(ARTIFACT_KINDS.parameterizationManifest);
    const routesArtifact = find(ARTIFACT_KINDS.routeDecisions);
    if (!inventoryArtifact) {
      setComponents([]);
      setSelectedComponent(null);
      return;
    }
    let dropped = false;
    (async () => {
      try {
        const inventory = JSON.parse(
          (await backend.readArtifact(inventoryArtifact.path)).content,
        );
        const manifest = manifestArtifact
          ? JSON.parse((await backend.readArtifact(manifestArtifact.path)).content)
          : { components: [] };
        const routes = routesArtifact
          ? JSON.parse((await backend.readArtifact(routesArtifact.path)).content)
          : { decisions: [] };

        const byId = new Map<string, Record<string, unknown>>(
          (manifest.components ?? []).map((c: { component_id: string }) => [
            c.component_id, c,
          ]),
        );
        const routeById = new Map<string, Record<string, unknown>>(
          (routes.decisions ?? []).map((d: { component_id: string }) => [
            d.component_id, d,
          ]),
        );
        const merged: ComponentView[] = (inventory.components ?? []).map(
          (entry: ComponentView) => ({
            ...entry,
            ...(byId.get(entry.component_id) ?? {}),
            route:
              (byId.get(entry.component_id)?.route as string | undefined) ??
              (routeById.get(entry.component_id)?.route as string | undefined),
            executable: routeById.get(entry.component_id)?.executable as
              | boolean
              | undefined,
            reason: routeById.get(entry.component_id)?.reason as string | undefined,
          }),
        );
        if (!dropped) setComponents(merged);
      } catch (error) {
        setLogs((c) => [...c, String(error)]);
      }
    })();
    return () => { dropped = true; };
  }, [parameterizeRun]);

  useEffect(() => {
    if (!project) return;
    backend.listProtocols()
      .then(({ protocols: found }) => setProtocols(found))
      .catch((error) => setLogs((c) => [...c, String(error)]));
    backend.listTrajectories()
      .then(({ trajectories: found }) => setTrajectories(found))
      .catch((error) => setLogs((c) => [...c, String(error)]));
  }, [project?.project_id, project?.updated_at]);

  /**
   * Reconcile whenever the window regains focus.
   *
   * Files are edited outside this application — that is the normal way to work.
   * A run that consumed a structure since replaced still reports `passed`, and
   * that report is now about a file that no longer exists in that form. Asking
   * the backend to re-hash the inputs on focus is what surfaces it as `stale`
   * at the moment the user comes back to look.
   */
  useEffect(() => {
    if (!project) return;
    const reconcile = () => {
      backend
        .refreshProject()
        .then(({ project: fresh }) => setProject(fresh))
        .catch((error) => setLogs((c) => [...c, String(error)]));
    };
    window.addEventListener("focus", reconcile);
    return () => window.removeEventListener("focus", reconcile);
  }, [project?.project_id]);

  /** Which residues a finding touches, from the scene the renderer drew. */
  const residuesFor = useCallback(
    (finding: DiagnosticRecord): string[] => {
      const bound = (scene?.diagnostics as SceneDiagnostic[] | undefined) ?? [];
      return bound.find((d) => d.code === finding.code)?.residue_ids ?? [];
    },
    [scene],
  );

  const selectFinding = useCallback(
    (finding: DiagnosticRecord | null) => {
      setActiveFinding(finding?.code ?? null);
      if (!finding) {
        orbit.send("clear_highlight");
        return;
      }
      orbit.send("highlight_atoms", {
        residue_ids: residuesFor(finding),
        finding_id: finding.code,
      });
    },
    [orbit, residuesFor],
  );

  /**
   * Light exactly the atoms a restraint holds.
   *
   * The ranges come from the projection the backend resolved against the real
   * topology — scene indices, already joined through the canonical lineage. The
   * camera is not moved: a highlight answers "which atoms", not "look here".
   */
  const highlightRestraint = useCallback(
    (stageView: StageView | null) => {
      if (!stageView?.restraint) {
        orbit.send("clear_highlight");
        return;
      }
      orbit.send("highlight_atoms", {
        residue_ids: stageView.restraint.projection.residue_ids,
        finding_id: `restraint:${stageView.id}`,
      });
    },
    [orbit],
  );

  const onOrbitEvent = useCallback((event: OrbitEvent) => {
    if (event.type === "atom_selected") {
      setSelection({
        atom: (event.payload.atom_id as string) ?? null,
        residue: (event.payload.residue_id as string) ?? null,
      });
      // A click in the viewport opens the panels and asks for the drawing. The
      // renderer resolved the entity and promoted its representation already;
      // this is the half that needs the backend.
      //
      // **At the level the session is in, not always `atom`.** Hard-coding it
      // made Residue mode do nothing outside the viewport: the backend
      // resolved one atom, the panel drew the Atom inspector, and the single
      // atom it returned was pushed back as the highlight — which overwrote
      // the residue the renderer had just promoted. The mode was visible in
      // two places and honoured in neither.
      /* **The topology index, never the scene index.**
        *
        * A scene index addresses whatever the viewer is currently holding, and
        * that moves with the detail tier: at `backbone` a 202-atom structure is
        * 100 atoms in the viewport, so scene 52 is one atom there and a
        * different atom in the file. The backend indexes the file. Sending the
        * scene index made every click name the wrong atom the moment the tier
        * was not `all` — silently, because both indices are valid and neither
        * side can tell it was handed the other one's.
        *
        * `topology_index` is the file's own ordering and is what the payload
        * carries for exactly this crossing. The fallback keeps a viewer too old
        * to send one working, which is also the case where the two are equal.
        */
      const topology = Number(event.payload.topology_atom_index);
      const index = Number.isFinite(topology) && topology >= 0
        ? topology
        : Number(event.payload.scene_atom_index);
      if (Number.isFinite(index) && index >= 0) {
        const mode = event.payload.selection_mode;
        void ws.select({ level: selectionLevelRef.current, atom_index: index,
          mode: mode === "toggle" || mode === "add" || mode === "remove" ? mode : "replace" });
      }
    } else if (event.type === "context_menu_requested") {
      // Events inside the iframe do not reach this document, so the renderer
      // reports the gesture and the shell draws the menu. Without this the
      // right-click menu only ever appeared over the chrome around the
      // viewport, never over the molecule.
      const frame = document.querySelector<HTMLIFrameElement>(".orbit-frame");
      const rect = frame?.getBoundingClientRect();
      const x = (rect?.left ?? 0) + Number(event.payload.x ?? 0);
      const y = (rect?.top ?? 0) + Number(event.payload.y ?? 0);
      const menuTopology = Number(event.payload.topology_atom_index);
      const index = Number.isFinite(menuTopology) && menuTopology >= 0
        ? menuTopology
        : Number(event.payload.scene_atom_index);
      void (async () => {
        /* **The right button acts on the selection. It does not make one.**
         *
         * This selected whatever was under the cursor first and opened the menu
         * second, so the menu could never be about the selection you had — you
         * built one up over several Shift-clicks, right-clicked it to do
         * something with it, and the right-click replaced it with the single
         * entity under the pointer. Every command in the menu then ran on that
         * one instead.
         *
         * Neither reference does this. In ChimeraX selection is Ctrl-click and
         * Shift-Ctrl-click; the right button is a *mouse mode*, zoom by
         * default, and the selection context menu acts on what is already
         * selected. In Mol* the right button is centre-and-zoom and nothing
         * else. PyMOL's menus hang off `(sele)` — the selection you made — not
         * off the pointer.
         *
         * The one case where it still selects is the one where not selecting
         * leaves nothing to act on: no selection at all, and the click landed
         * on an atom. That is the ordinary desktop convention — right-clicking
         * an unselected thing targets it — and it is confined here to "there
         * was nothing", so a selection that exists is never touched, whether
         * the click was inside it, outside it, or on the background.
         */
        const hasSelection = selectionAtomsRef.current.size > 0;
        if (!hasSelection && Number.isFinite(index) && index >= 0) {
          // Same index as a left click: the menu's commands act on the
          // backend's selection, so a scene index here mis-targets them too.
          await ws.select({ level: selectionLevelRef.current, atom_index: index });
        }
        await ws.openMenu(x, y);
      })();
    } else if (event.type === "surface_changed") {
      ws.noteSurface({
        enabled: Boolean(event.payload.enabled),
        megabytes: Number(event.payload.megabytes ?? 0),
        reason: String(event.payload.reason ?? ""),
      });
    } else if (event.type === "atom_hovered") {
      const index = Number(event.payload.scene_atom_index);
      ws.noteHover(Number.isFinite(index) ? index : -1);
    } else if (event.type === "selection_cleared") {
      setSelection({ atom: null, residue: null });
      void ws.clearSelection();
    } else if (event.type === "residue_selected") {
      setSelection((c) => ({
        ...c, residue: (event.payload.residue_id as string) ?? null,
      }));
    } else if (event.type === "tool_pick") {
      // A click the renderer routed to whichever tool owns picking. Measure is
      // the only owner today; the event carries the owner so a second tool
      // cannot silently consume the first one's clicks.
      if (event.payload.owner === "measure") {
        // Two spaces, and they are not interchangeable. The measurement is
        // stored by the backend, which indexes the file; the highlight goes
        // back to the renderer, which indexes what it is holding. They differ
        // whenever the viewer is not at the full detail tier.
        const scene = Number(event.payload.scene_atom_index);
        const pickTopology = Number(event.payload.topology_atom_index);
        const index = Number.isFinite(pickTopology) && pickTopology >= 0
          ? pickTopology : scene;
        if (Number.isFinite(index) && index >= 0) {
          void ws.extendFromPick(index);
          // The points collected so far are lit while the measurement is
          // being built, so the user can see what they have picked.
          if (Number.isFinite(scene) && scene >= 0) {
            orbit.send("highlight_atoms", { atoms: [scene] });
          }
        }
      }
    } else if (event.type === "selection_level_changed") {
      // The renderer is the authority; this is the mirror catching up. It
      // fires for the shell's own control too, so there is one path and the
      // control cannot show a mode the viewport is not in.
      const level = event.payload.level;
      if (level === "atom" || level === "residue") applySelectionLevel(level);
    } else if (event.type === "frame_changed") {
      // The renderer owns the animation loop; React is told, never polling and
      // never running a second clock.
      setPlayback({
        frame: Number(event.payload.frame ?? 0),
        playing: Boolean(event.payload.playing),
        speed: Number(event.payload.speed ?? 1),
      });
    } else if (
      event.type === "tracking_changed" || event.type === "trajectory_loaded" ||
      event.type === "playback_changed" || event.type === "local_environment_changed"
    ) {
      const p = event.payload as Record<string, unknown>;
      setTracking((current) => ({
        ...current,
        camera: (p.camera as string) ?? current.camera,
        representation:
          (p.coordinate_representation as string) ?? current.representation,
        inputSpace:
          ((p.spaces as { input?: string })?.input) ?? current.inputSpace,
        outputSpace:
          ((p.spaces as { output?: string })?.output) ?? current.outputSpace,
        // Taken as sent, never merged. `??` kept the previous counts when the
        // renderer reported `environment: null`, so switching the shell off
        // left the panel showing "51 selected · 16 drawn" for a shell that was
        // no longer on screen — a number describing something the user could
        // not see. Absent means off.
        environment:
          event.type === "local_environment_changed"
            ? ((p.environment as Record<string, number> | null) ?? null)
            : ((p.environment as Record<string, number>) ?? current.environment),
      }));
      if (typeof p.frame_index === "number") {
        setPlayback((c) => ({ ...c, frame: p.frame_index as number }));
      }
      if (event.type === "local_environment_changed") {
        // The neighbour list the shell offers for measurement comes from the
        // shell the backend computed; the interface never searches for one.
        setNeighbours(
          (p.neighbours as { index: number; label: string; distance: number }[]) ?? [],
        );
        setTracking((c) => ({ ...c, radius: (p.radius as string) ?? c.radius }));
      }
    } else if (event.type === "measurement_changed") {
      const m = event.payload.measurement as Record<string, unknown> | null;
      setTracking((c) => ({
        ...c,
        measurement: m
          ? {
              first: Number(m.first_topology_atom_index),
              second: Number(m.second_topology_atom_index),
              distance: m.out_of_shell ? null : Number(m.distance_angstrom),
              space: String(m.displayed_space),
              outOfShell: Boolean(m.out_of_shell),
            }
          : null,
      }));
    } else if (event.type === "render_error") {
      setLogs((c) => [...c, `[orbit] ${String(event.payload.reason)}`]);
    }
  }, []);

  /** Load a protocol view. Nothing is recomputed; the backend resolved it. */
  const openProtocol = useCallback(async (path: string) => {
    try {
      const { protocol: view } = await backend.openProtocol(path);
      setProtocol(view);
      setStageId(view.stages[0]?.id ?? null);
    } catch (error) { setNotice(String(error)); }
  }, []);

  /**
   * Load a trajectory. The coordinates cross as bytes, never as JSON numbers —
   * a frame of 12,225 atoms is 147 kB of float32 and megabytes of text.
   */
  const openTrajectory = useCallback(async (entry: TrajectoryEntry) => {
    try {
      const opened = await backend.openTrajectory(entry.path);
      const buffer = await backend.readBytes(
        `${opened.directory}/${opened.manifest.binary}`,
      );
      setManifest(opened.manifest);
      orbit.send("load_trajectory", {
        manifest: opened.manifest,
        buffer,
        follow: opened.follow,
        environment: opened.environment,
        continuous: opened.continuous,
        continuity: opened.continuity,
      });
      if (opened.follow) {
        const plan = opened.follow as Record<string, unknown>;
        const target = plan.target as { label: string; topology_atom_indices: number[] };
        setTracking((c) => ({
          ...c,
          camera: String(plan.camera ?? ""),
          representation: String(plan.representation ?? ""),
          temporal: "seekable",
          inputSpace: String(plan.input_space ?? ""),
          outputSpace: String(plan.output_space ?? ""),
          targetLabel: target?.label ?? null,
          targetIndices: target?.topology_atom_indices ?? [],
          alignment: (plan.alignment as TrackingState["alignment"]) ?? null,
        }));
      }
    } catch (error) { setNotice(String(error)); }
  }, [orbit]);

  const rememberRecent = (view: ProjectView) =>
    setRecents((current) =>
      [{ name: view.name, root: view.root },
       ...current.filter((r) => r.root !== view.root)].slice(0, 5),
    );

  const openProject = async () => {
    const path = await openDialog({ directory: true, title: "Open project" });
    if (!path || Array.isArray(path)) return;
    try {
      const { project: view } = await backend.openProject(path);
      setProject(view); rememberRecent(view); setNotice("");
    } catch (error) { setNotice(String(error)); }
  };

  const openRecent = async (root: string) => {
    try {
      const { project: view } = await backend.openProject(root);
      setProject(view); setNotice("");
    } catch (error) { setNotice(String(error)); }
  };

  /** "New project" opens straight away in a scratch project; saving is a later, optional step. */
  const newProject = async () => {
    try {
      const { project: view } = await backend.createScratchProject();
      setProject(view); setNotice("");
    } catch (error) { setNotice(String(error)); }
  };

  /** Give the scratch project a real name and place. Nothing is lost if this is cancelled. */
  const saveProject = async (): Promise<boolean> => {
    const path = await saveDialog({ title: "Save TITAN project", defaultPath: project?.name === "Untitled" ? undefined : project?.name });
    if (!path) return false;
    try {
      const { project: view } = await backend.saveProjectAs(path);
      setProject(view); rememberRecent(view); setNotice("");
      return true;
    } catch (error) { setNotice(String(error)); return false; }
  };

  /** Everything that belongs to the open project, back to how the application is at launch. */
  const resetToStart = () => {
    ws.reset();
    setProject(null); setScene(null); setNotice("");
    setSelection({ atom: null, residue: null }); setActiveFinding(null);
    setComponents([]); setSelectedComponent(null);
    setProtocols([]); setProtocol(null); setStageId(null); setPinnedStage(null);
    setTrajectories([]); setManifest(null); setPlayback({ frame: 0, playing: false, speed: 1 }); setNeighbours([]);
    setTracking(INITIAL_TRACKING);
    setInspectorTab("about"); setScenePanelOpen(false); setSelectedStep("inspect");
    setRunStartedAt(null); setInspectPhase(null);
  };

  /** Back to the start screen. `discard` also deletes a temporary project; the backend refuses while a run is going. */
  const goHome = async (discard: boolean) => {
    setClosing(true);
    try {
      await backend.closeProject(discard);
      setConfirmHome(false);
      resetToStart();
    } catch (error) {
      setConfirmHome(false);
      setNotice(String(error));      // e.g. a run is in progress: the project stays open, as it was
    } finally { setClosing(false); }
  };

  /** The brand in the top bar. A saved project just closes; a temporary one asks first. */
  const requestHome = () => {
    if (project?.temporary) setConfirmHome(true);
    else void goHome(false);
  };

  const saveThenHome = async () => {
    if (await saveProject()) await goHome(false);      // cancelled or failed: the question stays open
  };

  const fetchStructure = async (pdbId: string, assembly?: number | null) => {
    const opened = await workspace.fetch(pdbId, assembly);
    // Exploration does not run Inspect or any preparation tools.
    let view = project;
    if (!view) {
      view = (await backend.createProject(`${opened.path}.titan`, pdbId)).project;
      rememberRecent(view);
    }
    view = (await backend.setStructure(opened.path)).project;
    setProject(view); setScene(null); setNotice(""); setSelectedStep("inspect");
    const geometry = await ws.open(opened.path, opened);
    if (!geometry) throw new Error("The downloaded structure could not be displayed. See the workspace error.");
  };

  /**
   * One line from the command line. Opening a structure is the shell's job (it creates the project and
   * draws the geometry); everything else is a sentence for the backend, whose effects are applied exactly
   * as a Knot turn's are.
   */
  const runCommand = async (text: string): Promise<CommandResult> => {
    const verb = text.trim().split(/\s+/)[0]?.toLowerCase() ?? "";
    let request: ReturnType<typeof parseFetchRequest> | null = null;
    if (/^(fetch|open|alphafold|af)$/.test(verb) || /^[1-9][a-z0-9]{3}$/i.test(verb) || /^[a-z][0-9][a-z0-9]{3}[0-9]/i.test(verb)) {
      try { request = parseFetchRequest(text); }
      catch (error) {
        if (/^(fetch|open|alphafold|af)$/.test(verb)) return { ok: false, lines: [error instanceof Error ? error.message : String(error)] };
      }
    }
    if (request) {
      try {
        await fetchStructure(request.id, request.assembly);
        return { ok: true, lines: [`Opened ${request.id.toUpperCase()}${request.assembly ? ` (assembly ${request.assembly})` : ""}.`] };
      } catch (error) {
        return { ok: false, lines: [explainFetchError(error instanceof Error ? error.message : String(error), request.id)] };
      }
    }
    const reply = await workspace.command(text);
    if (reply.ui.length) await ws.applyCopilotEffects(reply.ui);
    return { ok: reply.ok, lines: reply.lines };
  };

  /** A structure opens into a project, creating one beside it if needed. */
  const openStructure = async () => {
    const path = await openDialog({
      title: "Open structure",
      filters: [{ name: "Structure", extensions: ["pdb", "cif", "mmcif"] }],
    });
    if (!path || Array.isArray(path)) return;
    try {
      let view = project;
      if (!view) {
        const name = (path.split("/").pop() ?? "project").replace(/\.[^.]+$/, "");
        view = (await backend.createProject(`${path}.titan`, name)).project;
        rememberRecent(view);
      }
      view = (await backend.setStructure(path)).project;
      setProject(view); setNotice("");

      // Draw it now. `structure.open` runs no tool and starts no run: it reads
      // the file and works out connectivity, which is a fraction of a second
      // for a protein and a couple of seconds for a solvated box. The viewport
      // is navigable from here, and Inspect runs against what is already on
      // screen rather than being the thing that puts it there.
      await ws.open(path);
    } catch (error) { setNotice(String(error)); }
  };

  /**
   * A toolbar press.
   *
   * Panels toggle here; anything that acts on the structure is routed through
   * the command catalogue, so the toolbar cannot do something the context menu
   * cannot. There is deliberately no branch here that computes chemistry.
   */

  /**
   * Ask the renderer to change level. The local mirror is not written here —
   * it is written when `selection_level_changed` comes back, so the control
   * can never show a mode the renderer is not actually in.
   */
  const requestSelectionLevel = useCallback((level: SelectionLevel) => {
    orbit.send("set_selection_level", { level });
  }, [orbit]);

  // The shell's half of the Ctrl tap, for when focus is not in the viewport.
  // Suppressed while a tool owns picking: changing the mode underneath Measure
  // would be a mode change nobody asked for.
  useLevelTap(() => {
    requestSelectionLevel(selectionLevel === "atom" ? "residue" : "atom");
  }, Boolean(ws.ui.geometry) && !ws.ui.pendingMeasurement);

  /**
   * Backspace and Escape, while a measurement is being collected.
   *
   * Bound here rather than in the viewport because a measurement can be
   * driven from either document and the keys must work in both. Escape also
   * reaches the renderer's own handler, which releases the picking owner —
   * the two are idempotent and either order leaves the same state.
   */
  useEffect(() => {
    if (!ws.ui.pendingMeasurement) return;
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA"
                     || target.isContentEditable)) return;
      if (event.key === "Backspace") {
        event.preventDefault();
        void ws.retractMeasurement();
      } else if (event.key === "Escape") {
        event.preventDefault();
        void ws.cancelMeasurement();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [ws.ui.pendingMeasurement, ws]);

  /**
   * ↑ broadens the selection, ↓ narrows it back.
   *
   * **This is the interaction that replaced five menu entries.** Select atom,
   * Select residue, Select observed segment, Select chain and Select component
   * were the same question asked five times, and no reference offers that
   * list: ChimeraX puts the whole cascade on these two keys, PyMOL and Mol*
   * make the level a global picking mode. TITAN has the mode already — Atom /
   * Residue on a Ctrl tap — and this is the other half.
   *
   * Bound to the catalogue rather than to the RPCs, so the keys and the menu
   * items cannot mean different things, and so a key press obeys the same
   * availability the menu shows: pressing ↑ on a model selection reports "a
   * model selection has no enclosing level" instead of silently doing nothing.
   *
   * Suppressed while a measurement is collecting, for the reason Escape is:
   * the arrows would change the selection underneath a tool that owns the
   * click stream.
   */
  useEffect(() => {
    if (!ws.ui.geometry || ws.ui.pendingMeasurement) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
      // Not while typing, and not while a modifier makes it something else —
      // Shift+↑ is a range selection in every list in the application.
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA"
                     || target.isContentEditable)) return;
      if (event.ctrlKey || event.metaKey || event.altKey || event.shiftKey) return;

      const id = event.key === "ArrowUp" ? "select.expand" : "select.narrow";
      const command = ws.ui.menu?.commands.find((c) => c.command_id === id);
      if (!command) return;
      event.preventDefault();
      if (!command.availability.available) {
        ws.setError(command.availability.reason);
        return;
      }
      void ws.run(command);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [ws.ui.geometry, ws.ui.pendingMeasurement, ws.ui.menu, ws]);

  const onTool = useCallback((id: ToolId) => {
    const TAB_OF: Partial<Record<ToolId, InspectorTab>> = {
      sequence: "sequence", hierarchy: "hierarchy", depiction: "depiction", measure: "measure",
    };
    const tab = TAB_OF[id];
    if (tab && (id === "sequence" || id === "hierarchy" || id === "depiction")) {
      const opening = inspectorTab !== tab;
      setInspectorTab(opening ? tab : "about");
      if (id === "depiction" && opening) {
        const command = ws.ui.menu?.commands.find((c) => c.command_id === "analysis.depiction");
        if (command) void ws.run(command);
      }
      return;
    }
    if (id === "labels") {
      ws.setLabels(!ws.ui.labelsOn);
      return;
    }
    if (id === "surface") {
      // Opens the appearance panel rather than building immediately. Building
      // straight from the toolbar meant the only way to reach opacity, detail
      // or tube thickness was the right rail — which is what made them
      // unusable. The build button is inside, one click further and next to
      // the controls that qualify it.
      //
      // The catalogue is fetched on the way in: the panel now offers the
      // commands that act on the scene, and it can be opened before anything
      // has ever been selected, which is exactly when `ui.menu` is still null.
      setScenePanelOpen((open) => !open);
      void ws.loadMenu();
      return;
    }
    const commandId: string | undefined = {
      representation: "representation.ball_and_stick",
      measure: "measure.distance",
      analysis: "analysis.local_environment",
      propose: "workflow.propose",
    }[id as "representation" | "measure" | "analysis" | "propose"];
    const command = ws.ui.menu?.commands.find((c) => c.command_id === commandId);
    if (command) {
      void ws.run(command);
      // the result lands in a tab: show it
      if (id === "measure") setInspectorTab("measure");
      if (id === "analysis") setInspectorTab("about");
    } else setNotice(`${id} needs a selection first.`);
  }, [ws, inspectorTab]);

  /** Elapsed time for a running step, from the clock rather than from progress. */
  useEffect(() => {
    if (runStartedAt === null) { setElapsed(0); return; }
    const timer = window.setInterval(
      () => setElapsed((Date.now() - runStartedAt) / 1000),
      250,
    );
    return () => window.clearInterval(timer);
  }, [runStartedAt]);

  /**
   * Cancel whatever is running — the workspace's own status button and the
   * pipeline's Cancel are the same action against the same run.
   */
  const cancelRunning = useCallback(async () => {
    const running = projectRef.current?.runs.find((r) => r.state === "running");
    if (running) await backend.cancelRun(running.run_id);
  }, []);

  const runStep = async (step: StepId) => {
    try {
      setNotice("");
      if (step === "inspect") {
        await backend.runInspect({ ph: 7.4 });
        return;
      }
      if (step === "parameterize") {
        await backend.runParameterize({ excluded: excludedComponents });
        return;
      }
      if (step === "prepare") {
        // Every optional operation the inspection proposed, accepted. That is
        // this slice's review model — the plan is already visible in the
        // findings list and the strip, and a per-operation review surface is a
        // separate piece of work. What matters here is that the *ids* are the
        // vocabulary: they come from the report the backend produced, and
        // nothing is reconstructed on this side.
        await backend.runPrepare(proposedOperationIds);
        return;
      }
      setNotice(`${STEP_LABELS[step]} is not driven from the desktop yet.`);
    } catch (error) { setNotice(String(error)); }
  };

  const cancel = async () => {
    const running = project?.runs.find((r) => r.state === "running");
    if (running) await backend.cancelRun(running.run_id);
  };

  const openArtifact = async (path: string) => {
    try {
      const { content } = await backend.readArtifact(path);
      setLogs((c) => [
        ...c, `--- ${path} (${content.length} bytes) ---`, content.slice(0, 2000),
      ]);
    } catch (error) { setNotice(String(error)); }
  };

  if (connection !== "ready") {
    // While starting, the splash (outside App) covers the screen; an empty
    // surface of the same colour sits behind it so nothing flashes through.
    if (connection === "starting") return <div className="boot" />;
    return (
      <div className="boot" role="status" aria-live="polite">
        <div className="boot-card">
          <h1>TITAN</h1>
          <p className="boot-error">The backend did not start.</p>
          <pre>{connectionError}</pre>
          <p className="boot-hint">
            The interface never runs MD toolkit itself, so it cannot continue
            without the backend.
          </p>
        </div>
      </div>
    );
  }

  if (!project) {
    return (
      <div className="app app-enter" key="start">
        <main className="empty-state">
          <EmptyState
            fetchControl={<FetchControl variant="hero" onFetch={fetchStructure} />}
            onOpenProject={openProject}
            onOpenStructure={openStructure}
            onNewProject={newProject}
            recents={recents}
            onOpenRecent={openRecent}
            outline={OUTLINE}
            selected={selectedStep}
          />
        </main>
        <aside className="bottom-drawer collapsed">
          <LogDrawer lines={logs} />
        </aside>
        {/* Available before any structure is open: connect a model here, then fetch. */}
        <CopilotPanel apply={ws.applyCopilotEffects} hasStructure={Boolean(ws.ui.geometry)} />
      </div>
    );
  }

  const structureName = project.structure_path?.split("/").pop() ?? null;
  const stage = protocol?.stages.find((s) => s.id === stageId) ?? null;

  // One element each, used by the Run tab (Inspect) or below the step's own panel (every other step).
  const stepPanel = (
    <StepPanel run={latestRun} step={selectedStep} project={project} onOpenArtifact={openArtifact} />
  );
  const diagnosticList = (
    <DiagnosticList
      diagnostics={diagnostics}
      residuesFor={residuesFor}
      activeCode={activeFinding}
      onSelect={selectFinding}
    />
  );

  return (
    <div className="app app-enter" key="workspace">
      <header className="topbar">
        <button type="button" className="brand" onClick={requestHome} disabled={closing}
                title="Voltar à tela inicial" aria-label={`${project.name} — voltar à tela inicial`} data-testid="brand-home">
          <img className="brand-mark" src="/titan-mark.png" alt="" aria-hidden="true" />
          <span className="brand-text">
            <strong>{project.name}</strong>
            <span className="brand-sub">
              {structureName ?? "No structure selected"}
              {project.temporary && <em className="temp-tag" title="Stored in a scratch folder until you save it">temporary</em>}
            </span>
          </span>
        </button>
        <FetchControl onFetch={fetchStructure} disabled={ws.ui.phase === "opening"} />
        <div className="topbar-actions">
          <button onClick={openStructure}>
            {structureName ? "Change structure" : "Open structure"}
          </button>
          {project.temporary && <button className="primary" onClick={saveProject}>Save project…</button>}
          <button onClick={openProject}>Open project</button>
        </div>
      </header>

      {confirmHome && (
        <ConfirmDialog
          title="Deseja salvar seu projeto?"
          message="Este projeto é temporário. Se você não salvar, ele será descartado ao voltar para a tela inicial."
          busy={closing}
          onCancel={() => setConfirmHome(false)}
          choices={[
            { label: "Salvar…", primary: true, onChoose: () => void saveThenHome() },
            { label: "Não salvar", danger: true, onChoose: () => void goHome(true) },
          ]}
        />
      )}

      {notice && (
        <div className="notice" role="alert">
          <span>{notice}</span>
          <button className="notice-close" onClick={() => setNotice("")} aria-label="Dismiss">
            ×
          </button>
        </div>
      )}

      {/* Tools across the top: what you can do to the structure on screen.
          The pipeline is not here — it is what the *project* is doing, which
          is a different question, and it lives down the left. */}
      <ToolBar
        items={tools({
          hasStructure: Boolean(ws.ui.geometry),
          sequenceOpen: inspectorTab === "sequence",
          hierarchyOpen: inspectorTab === "hierarchy",
          labelsOn: ws.ui.labelsOn,
          hasSelection: Boolean(ws.ui.selection?.atom_indices.length),
          measuring: Boolean(ws.ui.pendingMeasurement),
          depictionOpen: inspectorTab === "depiction",
          // Lit when the appearance panel is open *or* a surface is shown: the
          // button is now a panel toggle, and it should read as pressed while
          // that panel is up.
          surfaceOn: Boolean(ws.ui.surfaceMesh) || scenePanelOpen,
          surfaceReason: ws.ui.surfaceReason,
        })}
        onSelect={onTool}
      >
      </ToolBar>

      {/* Both rail widths ride as custom properties rather than as inline
          styles on the components: the rails are laid out in CSS and this
          keeps the one number the user controls in the same place as the rest
          of the layout. `resizing` turns the iframe inert for the duration of
          a drag — see `useResizableRail`. */}
      <main
        className={
          "stage" +
          (pipelineRail.dragging || inspectorRail.dragging ? " resizing" : "")
        }
        style={{
          "--pipeline-width": `${pipelineRail.width}px`,
          "--rail-width": `${inspectorRail.width}px`,
        } as CSSProperties}
      >
        {/* The pipeline, down the side. A sequence with states and artifacts,
            read once and then worked beside — which is what a column is for
            and what a strip across the top was not. */}
        <PipelineStrip
          project={project}
          selected={selectedStep}
          onSelect={setSelectedStep}
          onRun={runStep}
          onCancel={cancel}
          orientation="vertical"
        />
        <Splitter
          rail={pipelineRail}
          label="Pipeline width"
          testId="splitter-pipeline"
        />

        {/* The viewport, and the workspace layered over it. Right-clicking the
            canvas opens the command catalogue against the current selection;
            the menu's items are whatever the backend said they are. */}
        <div
          className="viewport"
          // Only for the area *around* the iframe. Over the canvas the
          // renderer reports the gesture instead, because an iframe's events
          // do not reach this document.
          onContextMenu={(event) => {
            if (!ws.ui.geometry) return;
            event.preventDefault();
            void ws.openMenu(event.clientX, event.clientY);
          }}
        >
          <Orbit
            client={orbit}
            scene={scene}
            hasGeometry={Boolean(ws.ui.geometry)}
            onEvent={onOrbitEvent}
            placeholder={
              <>
                <p>No structure to show yet.</p>
                <p className="muted">
                  {project.structure_path
                    ? "Opening the structure…"
                    : "Open a structure to begin."}
                </p>
              </>
            }
          />
          {/* Mol*-style: the modes that change what a click means float over the canvas,
              where the user's eyes are when they matter. They used to sit at the far
              end of the tool bar, a whole window away from the viewport. */}
          {ws.ui.geometry && (
            <div className="hud-stack">
            <div className="viewport-hud" data-testid="viewport-hud">
              <SelectionLevelControl
                level={selectionLevel}
                disabled={!ws.ui.geometry}
                onChange={requestSelectionLevel}
              />
              <label className="focus-selection" title="Off by default: selecting only marks, the camera and the scene stay as they are. Turn on to frame a single selected residue. F and double-click on the sequence always focus.">
                <input type="checkbox" data-testid="focus-on-selection" checked={ws.ui.focusOnSelection}
                  onChange={event => ws.setFocusOnSelection(event.target.checked)} />
                Focus on selection
              </label>
            </div>
              {ws.ui.model?.source === "rcsb" && ws.ui.model.pdb_id && (
            <UnitSwitch model={ws.ui.model} disabled={ws.ui.phase === "opening"}
              onPick={(assembly) => fetchStructure(ws.ui.model!.pdb_id!, assembly).catch((e) => setNotice(String(e)))} />
          )}
            </div>
          )}
          {ws.ui.geometry && ws.ui.model?.predicted && (
            <ConfidenceLegend model={ws.ui.model}
              onRecolour={() => orbit.send("workspace_command", { command_id: "color.plddt", parameters: {}, atoms: [] })} />
          )}
          {ws.ui.geometry && <details className="explore-basics" data-testid="explore-basics">
            <summary>Navigation basics</summary>
            <p>Drag to rotate · Shift-drag or middle-drag to pan · Right-drag to zoom · Wheel cuts the front away (like PyMOL), Alt-wheel the back · Ctrl-wheel or pinch to zoom.</p>
            <p>Click to select · Shift-click to toggle membership · Click background to clear.</p>
            <p>F or double-click to focus · Atom / Residue changes what a click selects.</p>
            <button type="button" onClick={ws.resetCamera}>Reset camera</button>
            <button type="button" onClick={() => void ws.clearSelection()}>Clear selection</button>
          </details>}
          {/* Measure, where the user is looking. The panel down the rail was
              the only feedback there was, and it is below the fold on a short
              window — so a measurement in progress read as a tool that had
              done nothing. */}
          {ws.ui.pendingMeasurement && (
            <div className="measure-hud" role="status" data-testid="measure-hud">
              <strong>{ws.ui.pendingMeasurement.kind.replace(/_/g, " ")}</strong>
              <span>
                {(() => {
                  const needed =
                    MEASUREMENT_ARITY[ws.ui.pendingMeasurement.kind] ?? 2;
                  const left = Math.max(needed - ws.ui.pendingMeasurement.have, 0);
                  return left === 1
                    ? "click one more atom"
                    : `click ${left} more atoms`;
                })()}
              </span>
              <span className="muted">Backspace undoes · Esc cancels</span>
            </div>
          )}
          {scenePanelOpen && ws.ui.geometry && (
            <ScenePanel
              surfaceReason={ws.ui.surfaceReason}
              surfaceMesh={ws.ui.surfaceMesh}
              surfaceBuilding={ws.ui.surfaceBuilding}
              hasSelection={Boolean(ws.ui.selection?.atom_indices.length)}
              traceRadius={ws.ui.traceRadius}
              onBuildSurface={(options) => void ws.buildSurface(options)}
              onClearSurface={ws.clearSurface}
              onSurface={(enabled, options) => ws.setSurface(enabled, options)}
              onTraceRadius={ws.setTraceRadius}
              sceneCommands={(ws.ui.menu?.commands ?? []).filter(
                // A button can only send the command's defaults, so a scene command that needs a value (clip, fog)
                // lives on the command line and the wheel, not here.
                (c) => c.scene && Object.keys(c.parameters).length === 0,
              )}
              onRunCommand={(command) => void ws.run(command)}
              onResetCamera={ws.resetCamera}
              onClose={() => setScenePanelOpen(false)}
            />
          )}
          {ws.ui.menu && ws.ui.menuAt && (
            <ContextMenu
              menu={ws.ui.menu}
              x={ws.ui.menuAt.x}
              y={ws.ui.menuAt.y}
              onRun={(command) => void ws.run(command)}
              onClose={ws.closeMenu}
            />
          )}
        </div>

        <Splitter
          rail={inspectorRail}
          label="Inspector width"
          testId="splitter-inspector"
        />
        <aside className={"rail" + (selectedStep === "inspect" ? " rail-inspect" : "")}>
          {/* The Inspect workspace. Present whenever a structure is open,
              whether or not Inspect has run — which is the point. */}
          {selectedStep === "inspect" && (
            <>
              <WorkspaceStatus
                phase={ws.ui.phase}
                detail={
                  ws.ui.geometry &&
                  ws.ui.geometry.detail.atoms_drawn < ws.ui.geometry.detail.atoms_total
                    ? ws.ui.geometry.detail.reason ||
                      `${ws.ui.geometry.detail.atoms_drawn.toLocaleString()} of ` +
                        `${ws.ui.geometry.detail.atoms_total.toLocaleString()} atoms drawn`
                    : undefined
                }
                phaseLabel={inspectPhase?.label}
                indeterminate={inspectPhase ? !inspectPhase.determinate : false}
                elapsedSeconds={runStartedAt === null ? undefined : elapsed}
                onCancel={cancelRunning}
              />

              {ws.ui.error && (
                <p className="panel warn" data-testid="workspace-error">{ws.ui.error}</p>
              )}

              {/* Scene appearance used to sit here. It now floats over the
                  viewport, opened from the Surface tool: a slider you adjust
                  while watching the molecule does not belong in a scrolling
                  column of facts about the selection. */}

              {/* **One identity card, then one panel at a time.**
                  This column used to stack up to thirteen sections, five of
                  them rendered whether or not they had anything in them — and
                  Atom and Residue *both*, always, with the selection level only
                  reordering them. The 2D drawing was eighth, below the fold on
                  any ordinary window, which is why it read as missing even with
                  its tool on. See `InspectorTabs`. */}
              <InspectorTabs
                selectionLevel={selectionLevel}
                atom={ws.ui.atom}
                residue={ws.ui.residue}
                component={ws.ui.component}
                chain={ws.ui.chain}
                depiction={ws.ui.depiction}
                measurements={ws.ui.measurements}
                analysis={ws.ui.analysis}
                findings={ws.ui.findings}
                sequence={ws.ui.sequence}
                hierarchy={ws.ui.hierarchy}
                about={
                  <>
                    <Fold title="2D structure" open testId="fold-depiction"
                      note={ws.ui.depiction ? undefined : "nothing selected"}>
                      <DepictionPanel depiction={ws.ui.depiction}
                        selectedAtom={ws.ui.atom?.scene_index ?? null} hoveredAtom={ws.ui.hoveredAtom}
                        onSelectAtom={ws.selectFromDepiction} onHoverAtom={ws.hoverFromDepiction} />
                    </Fold>
                    <Fold title="Local environment" open testId="fold-environment"
                      note={ws.ui.environment.length ? `${ws.ui.environment.reduce((n, r) => n + r.hits.length, 0)} nearby` : undefined}>
                      <ExplorationPanel results={ws.ui.environment} busy={ws.ui.explorationBusy}
                        error={ws.ui.explorationError} selectionCount={ws.ui.selection?.residue_ids.length ?? 0}
                        onFocus={ws.focusAtoms} />
                    </Fold>
                    {/* Both are offered — an atom's identity and its residue's are both worth having —
                        but the one that matches the selection mode is the one that is open. `key` makes a
                        change of mode re-decide, instead of keeping whatever the user last toggled. */}
                    {ws.ui.residue && (
                      <Fold key={`res-${selectionLevel}`} title="Residue" open={selectionLevel === "residue"}
                        note={ws.ui.residue.label} testId="fold-residue">
                        <ResidueInspector panel={ws.ui.residue} />
                      </Fold>
                    )}
                    {ws.ui.atom && (
                      <Fold key={`atom-${selectionLevel}`} title="Atom" open={selectionLevel !== "residue"}
                        note={ws.ui.atom.name} testId="fold-atom">
                        <AtomInspector
                          panel={ws.ui.atom}
                          onSelectAtom={(index) =>
                            void ws.select({ level: "atom", atom_index: index })}
                        />
                      </Fold>
                    )}
                    {ws.ui.component && (
                      <Fold title="Component" note={ws.ui.component.name} testId="fold-component">
                        <ComponentInspector panel={ws.ui.component} />
                      </Fold>
                    )}
                    {ws.ui.chain && (
                      <Fold title="Chain" note={ws.ui.chain.name || ws.ui.chain.id} testId="fold-chain">
                        <ChainInspector panel={ws.ui.chain} />
                      </Fold>
                    )}
                  </>
                }
                depictionBody={
                  <DepictionPanel
                    depiction={ws.ui.depiction}
                    selectedAtom={ws.ui.atom?.scene_index ?? null}
                    hoveredAtom={ws.ui.hoveredAtom}
                    onSelectAtom={(index) => ws.selectFromDepiction(index)}
                    onHoverAtom={(index) => ws.hoverFromDepiction(index)}
                  />
                }
                measureBody={
                  <>
                    <MeasurementPanel
                      values={ws.ui.measurements}
                      pending={ws.ui.pendingMeasurement}
                      onRemove={(id) => void ws.removeMeasurement(id)}
                      onFocus={ws.focusAtoms}
                    />
                    <AnalysisResultPanel
                      result={ws.ui.analysis}
                      onFocusHit={ws.focusAtoms}
                      onClear={ws.clearAnalysis}
                    />
                  </>
                }
                findingsBody={
                  <FindingPanel
                    findings={ws.ui.findings}
                    active={ws.ui.activeFinding}
                    onSelect={ws.focusFinding}
                    onAction={(_finding, commandId) => {
                      const command = ws.ui.menu?.commands.find(
                        (c) => c.command_id === commandId,
                      );
                      if (command) void ws.run(command);
                    }}
                  />
                }
                sequenceBody={
                  <SequencePanel
                    tracks={ws.ui.sequence}
                    selectedResidues={ws.selectedResidueIds}
                    onSelect={(residueId, additive) =>
                      void ws.select({
                        level: "residue", residue_id: residueId,
                        mode: additive ? "toggle" : "replace",
                      })}
                    onFocus={(residueId) =>
                      void ws.select({ level: "residue", residue_id: residueId }).then(
                        (selection) => selection && ws.focusAtoms(selection.atom_indices),
                      )}
                  />
                }
                savedCount={ws.ui.named.length}
                active={inspectorTab}
                onActive={setInspectorTab}
                runBody={<>{stepPanel}{diagnosticList}</>}
                runCount={diagnostics.length}
                selectionsBody={
                  <SelectionsPanel
                    named={ws.ui.named}
                    hasSelection={Boolean(ws.ui.selection?.atom_indices.length)}
                    selectionLabel={ws.ui.selection?.label || ws.ui.residue?.label || "current selection"}
                    error={ws.ui.namedError}
                    onUse={(name) => void ws.useNamed(name)}
                    onSave={(name) => void ws.saveNamed(name)}
                    onDelete={(name) => void ws.deleteNamed(name)}
                    onRename={(a, b) => void ws.renameNamed(a, b)}
                  />
                }
                hierarchyBody={
                  <HierarchyPanel
                    tree={ws.ui.hierarchy}
                    onSelect={(level, key) =>
                      void ws.select(
                        level === "component"
                          ? { level: "component", component: key }
                          : { level, residue_id: key },
                      )}
                  />
                }
              />
              {/* The Sequence and Tree tools now *select the tab* rather than
                  appending another section to the column. `panels` still holds
                  which the user asked for; the tab strip is where it lands. */}
            </>
          )}

          {/* The rail follows the selected step: the stage or restraint under
              Protocol, the tracking axes under Trajectory, the run and the
              findings otherwise. One rail, never two. */}
          {selectedStep === "protocol" && stage && (
            <StagePanel
              stage={stage}
              pinned={pinnedStage === stage.id}
              onPin={() => {
                const next = pinnedStage === stage.id ? null : stage.id;
                setPinnedStage(next);
                highlightRestraint(next ? stage : null);
              }}
            />
          )}
          {selectedStep === "trajectory" && (
            <TrackingPanel
              tracking={tracking}
              onCamera={(mode) => orbit.send("set_tracking", { camera: mode })}
              onRepresentation={(mode) =>
                orbit.send("set_coordinate_representation", { representation: mode })}
              onTemporal={(regime) => orbit.send("set_temporal_regime", { regime })}
              onEnvironment={(enabled, radius) => {
                // The renderer already holds the per-frame shells the backend
                // computed; the control turns them on and off. Nothing here
                // searches for neighbours.
                orbit.send("set_local_environment", { enabled, radius });
                if (!enabled) orbit.send("set_measurement", { second: null });
              }}
              onMeasure={(second) => orbit.send("set_measurement", { second })}
              neighbours={neighbours}
            />
          )}
          {/* Which structure is on screen. Present only when there is a second
              one to show: a disabled toggle reads as "preparation changed
              nothing", which is a claim this cannot make. */}
          {hasPrepared && (
            <section className="panel structure-toggle" aria-label="Structure">
              <h2>Structure</h2>
              <div className="toggle-group" role="group">
                {(["original", "prepared"] as const).map((which) => (
                  <button
                    key={which}
                    className={`toggle${structureView === which ? " active" : ""}`}
                    data-testid={`show-${which}`}
                    aria-pressed={structureView === which}
                    onClick={() => showStructure(which)}
                  >
                    {which === "original" ? "Original" : "Prepared"}
                  </button>
                ))}
              </div>
              <p className="muted">
                The same molecule under two identities. Residues renumbered by
                preparation have different labels in each; the mapping between
                them is an artifact of the Prepare run.
              </p>
            </section>
          )}

          {selection.residue && (
            <section className="panel selection-panel" aria-label="Selection">
              <h2>Selection</h2>
              <dl className="facts">
                {selection.atom && (
                  <>
                    <dt>atom</dt>
                    <dd><code>{selection.atom}</code></dd>
                  </>
                )}
                <dt>residue</dt>
                <dd><code>{selection.residue}</code></dd>
              </dl>
            </section>
          )}
          {selectedStep === "parameterize" && (
            <ComponentPanel
              components={components}
              selected={selectedComponent}
              onSelect={setSelectedComponent}
              onHighlight={(residueIds, label) =>
                residueIds.length
                  ? orbit.send("highlight_atoms", {
                      residue_ids: residueIds, finding_id: label,
                    })
                  : orbit.send("clear_highlight")
              }
              onOpenArtifact={openArtifact}
            />
          )}
          {/* Under Inspect these live in the inspector's Run tab; on every other step they follow the step's panel. */}
          {selectedStep !== "inspect" && <>{stepPanel}{diagnosticList}</>}
        </aside>
      </main>

      {/* The contextual area. Protocol shows its stages, Trajectory its
          transport; neither replaces the viewport and neither is a second
          application. */}
      {selectedStep === "protocol" && protocol && (
        <ProtocolStrip
          protocol={protocol}
          selectedStage={stageId}
          onSelectStage={setStageId}
          onHoverRestraint={(s) => !pinnedStage && highlightRestraint(s)}
          onPinRestraint={(s) => {
            const next = pinnedStage === s.id ? null : s.id;
            setPinnedStage(next);
            highlightRestraint(next ? s : null);
          }}
          pinnedStage={pinnedStage}
        />
      )}
      {selectedStep === "protocol" && !protocol && (
        <ContextualEmpty
          testid="pick-protocol"
          title="No protocol in this project"
          detail={
            protocols.length
              ? "Select one below."
              : "Compile a protocol with the CLI; the desktop reads it read-only."
          }
          options={protocols.map((p) => ({
            label: `${p.name} · ${p.stages ?? 0} stages`,
            onPick: () => openProtocol(p.path),
            disabled: !p.valid,
            reason: p.reason,
          }))}
        />
      )}

      {ws.ui.series && (
        <SeriesChart
          series={ws.ui.series}
          onClose={ws.clearSeries}
          onSeek={manifest ? (frame) => orbit.send("set_frame", { frame }) : undefined}
        />
      )}
      <CommandLine run={runCommand} busy={ws.ui.phase === "opening"} />

      {selectedStep === "trajectory" && manifest && (
        <TrajectoryTimeline
          manifest={manifest}
          frame={playback.frame}
          playing={playback.playing}
          speed={playback.speed}
          onSeek={(frame) => orbit.send("set_frame", { frame })}
          onPlay={(playing) => orbit.send("set_playback", { playing })}
          onSpeed={(speed) => orbit.send("set_playback", { speed })}
        />
      )}
      {selectedStep === "trajectory" && !manifest && (
        <ContextualEmpty
          testid="pick-trajectory"
          title="No trajectory loaded"
          detail={
            trajectories.length
              ? "Select one below."
              : "Run a simulation and export it; the desktop plays it read-only."
          }
          options={trajectories.map((tr) => ({
            label: `${tr.name} · ${tr.frame_count.toLocaleString()} frames · ${tr.atom_count.toLocaleString()} atoms`,
            onPick: () => openTrajectory(tr),
            disabled: !tr.valid,
            reason: tr.reason,
          }))}
        />
      )}

      <CopilotPanel apply={ws.applyCopilotEffects} hasStructure={Boolean(ws.ui.geometry)} />
      <LogDrawer lines={logs} />
    </div>
  );
}

/**
 * A module that is connected but has no artifact yet.
 *
 * Deliberately distinct from a failed step: nothing is wrong, there is simply
 * nothing to show, and the difference matters when the alternative reading is
 * "the science broke".
 */
function ContextualEmpty({
  title, detail, options, testid,
}: {
  title: string;
  detail: string;
  options: { label: string; onPick: () => void; disabled: boolean; reason?: string }[];
  testid: string;
}) {
  return (
    <section className="timeline contextual-empty">
      <div>
        <strong>{title}</strong>
        <span className="muted"> {detail}</span>
      </div>
      {options.length > 0 && (
        <ul className="artifact-options">
          {options.map((option, index) => (
            <li key={option.label}>
              <button data-testid={`${testid}-${index}`}
                      onClick={option.onPick} disabled={option.disabled}
                      title={option.reason || undefined}>
                {option.label}
                {option.disabled && <span className="muted"> — {option.reason}</span>}
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}

function patchRun(project: ProjectView | null, run: RunRecord): ProjectView | null {
  if (!project || !run) return project;
  const runs = project.runs.some((r) => r.run_id === run.run_id)
    ? project.runs.map((r) => (r.run_id === run.run_id ? run : r))
    : [...project.runs, run];
  const steps = project.steps.map((step) =>
    step.step === run.step
      ? { ...step, state: run.state, latest_run_id: run.run_id }
      : step,
  );
  return { ...project, runs, steps };
}
