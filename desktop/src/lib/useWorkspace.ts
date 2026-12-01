/**
 * The Inspect workspace, as one hook.
 *
 * Holds what the user is doing to look at a structure — the selection, the open
 * panels, the running analysis, the measurement in progress — and routes every
 * command to whichever side owns it.
 *
 * **Routing is by `mutability`, and there is no other rule.** A command whose
 * mutability is `renderer_only` is forwarded to the viewport and never reaches
 * Python. Anything else goes to the backend. This file has no `switch` on a
 * command id that computes chemistry, and it cannot grow one without the
 * catalogue growing a matching entry first, because the menu is generated from
 * the catalogue.
 *
 * **Opening a structure is not running Inspect.** `open()` returns geometry in
 * the time a file read takes, the viewport draws it, and Inspect runs afterwards
 * against the structure the user is already navigating.
 */

import { useCallback, useMemo, useRef, useState } from "react";

import type { OrbitClient } from "./orbit";
import type { CopilotEffect, SeriesResult } from "./copilot";
import { SelectionQueue, localizeAnalysis } from "./exploration";
import {
  type AnalysisResult,
  type AtomPanel,
  type ChainPanel,
  type ComponentPanel,
  type Depiction,
  type GeometryPayload,
  type HierarchyNode,
  type InspectCommand,
  type InteractiveFinding,
  type MeasurementValue,
  type ModelInfo,
  type NamedSelectionSummary,
  type Menu,
  type ResiduePanel,
  type Selection,
  type SequenceTrack,
  MEASUREMENT_ARITY,
  workspace,
} from "./workspace";
import type { WorkspacePhase } from "../components/AnalysisPanel";

export interface WorkspaceUi {
  phase: WorkspacePhase;
  geometry: GeometryPayload | null;
  /** Set when the structure is a prediction (AlphaFold): the viewer colours it by pLDDT and shows the legend. */
  model: ModelInfo | null;
  selection: Selection | null;
  menu: Menu | null;
  menuAt: { x: number; y: number } | null;
  atom: AtomPanel | null;
  residue: ResiduePanel | null;
  component: ComponentPanel | null;
  chain: ChainPanel | null;
  depiction: Depiction | null;
  analysis: AnalysisResult | null;
  /** The last trajectory measurement, drawn under the viewport until it is closed. */
  series: SeriesResult | null;
  environment: AnalysisResult[];
  explorationBusy: boolean;
  explorationError: string;
  focusOnSelection: boolean;
  measurements: MeasurementValue[];
  pendingMeasurement: { id: string; kind: string; have: number } | null;
  hierarchy: HierarchyNode | null;
  named: NamedSelectionSummary[];
  namedError: string;
  sequence: SequenceTrack[];
  findings: InteractiveFinding[];
  activeFinding: string | null;
  busy: string;
  error: string;
  /** Atom labels on the selection. A view preference, persisted per session. */
  labelsOn: boolean;
  /** The molecular surface, and what it is currently costing. */
  surfaceOn: boolean;
  surfaceMegabytes: number;
  surfaceReason: string;
  /** Tube thickness for the polymer trace, in angstrom. */
  traceRadius: number;
  /** The built surface mesh, and what it cost. */
  surfaceMesh: {
    vertices: number; triangles: number; megabytes: number;
    method: string; spacing: number; seconds: number;
  } | null;
  surfaceBuilding: boolean;
  /** The atom the pointer is over, in either the 3D scene or the 2D drawing. */
  hoveredAtom: number;
}

/**
 * A selection in words, from the fields that cross the wire.
 *
 * `Selection.summary()` is a Python property and is not serialised — reading
 * `selection.summary` here was `undefined` and the review list filled with
 * entries labelled "selection".
 */
function describeSelection(selection: Selection | null): string {
  if (!selection || !selection.atom_indices.length) return "nothing selected";
  if (selection.label) return selection.label;
  if (selection.level === "atom" && selection.anchors.length === 1) {
    const anchor = selection.anchors[0];
    return `${anchor.atom_name} of ${anchor.residue_id}`;
  }
  if (selection.residue_ids.length === 1) return selection.residue_ids[0];
  return `${selection.atom_indices.length} atoms in ${selection.residue_ids.length} residues`;
}

const EMPTY: WorkspaceUi = {
  phase: "empty", geometry: null, model: null, selection: null, menu: null, menuAt: null,
  atom: null, residue: null, component: null, chain: null, depiction: null,
  analysis: null, series: null, environment: [], explorationBusy: false, explorationError: "",
  focusOnSelection: false, measurements: [], pendingMeasurement: null,
  hierarchy: null, named: [], namedError: "", sequence: [], findings: [], activeFinding: null,
  busy: "", error: "", labelsOn: true, hoveredAtom: -1,
  surfaceOn: false, surfaceMegabytes: 0, surfaceReason: "", traceRadius: 0.42,
  surfaceMesh: null, surfaceBuilding: false,
};

export function useWorkspace(orbit: OrbitClient, log: (line: string) => void) {
  const [ui, setUi] = useState<WorkspaceUi>(EMPTY);
  const patch = useCallback(
    (next: Partial<WorkspaceUi>) =>
      setUi((current) => {
        // Hand React the same object when nothing changed, so it can skip the render. A new object every time
        // made a repeated value cost a re-render of the whole application.
        const changed = (Object.keys(next) as (keyof WorkspaceUi)[]).some((key) => current[key] !== next[key]);
        return changed ? { ...current, ...next } : current;
      }),
    [],
  );

  // Refs so callbacks that run from event handlers see current values without
  // being rebuilt on every state change — a menu handler rebuilt per render
  // reattaches its listeners and drops the click that opened it.
  const pending = useRef<{ id: string; kind: string; have: number } | null>(null);
  const geometryRef = useRef<GeometryPayload | null>(null);
  const selectionQueue = useRef(new SelectionQueue());
  const focusPreference = useRef(false);

  /* ------------------------------------------------------------- opening */

  const open = useCallback(
    async (path?: string, supplied?: Awaited<ReturnType<typeof workspace.fetch>>) => {
      selectionQueue.current.invalidate();
      patch({ ...EMPTY, focusOnSelection: focusPreference.current, phase: "opening", error: "", busy: "Reading the structure" });
      try {
        const { geometry, timing, model } = supplied ?? await workspace.open(path);
        geometryRef.current = geometry;

        // Straight to the renderer as buffers. No per-atom object is created on
        // either side of the boundary.
        orbit.send("load_geometry", { geometry });
        orbit.send("set_selection_level", { level: "residue" });
        // A prediction is read by its confidence: that is what AlphaFold DB, Mol* and ChimeraX open it with.
        if (model?.predicted) {
          orbit.send("workspace_command", { command_id: "color.plddt", parameters: {}, atoms: [] });
        }

        const [tree, tracks] = await Promise.all([
          workspace.hierarchy(),
          workspace.sequence(),
        ]);

        // A new structure has its own (empty) store of saved selections.
        const { named } = await workspace.named().catch(() => ({ named: [] }));

        patch({
          phase: "loaded",
          geometry,
          model: model ?? null,
          named,
          hierarchy: tree.tree,
          sequence: tracks.tracks,
          busy: "",
        });
        log(
          `[workspace] ${geometry.atom_count.toLocaleString()} atoms, ` +
            `${geometry.bond_count.toLocaleString()} bonds in ${timing.total_ms} ms ` +
            `(parse ${timing.parse_ms} ms, geometry ${timing.geometry_ms} ms)`,
        );
        if (geometry.detail.reason) log(`[workspace] ${geometry.detail.reason}`);
        return geometry;
      } catch (error) {
        patch({
          phase: "empty", busy: "",
          error: error instanceof Error ? error.message : String(error),
        });
        return null;
      }
    },
    [orbit, log, patch],
  );

  /* ----------------------------------------------------------- selection */

  const refreshPanels = useCallback(
    async (selection: Selection, current = selectionQueue.current.current()) => {
      if (!current()) return;
      patch({ atom: null, residue: null, depiction: null, environment: [], analysis: null,
        explorationBusy: !!selection.atom_indices.length, explorationError: "" });
      if (!selection.atom_indices.length) return;
      const atomIndex = selection.atom_indices[0];
      // Selection-dependent RPCs stay in the selection queue. Whole-structure
      // analyses are cached by Python and filtered locally, never reinterpreted.
      const tasks = [
        workspace.panel({ level: "atom", atom_index: atomIndex }),
        workspace.panel({ level: "residue" }),
        workspace.depiction({ atom_index: atomIndex }),
        workspace.analyse("contacts"),
        workspace.analyse("hydrogen_bonds"),
        workspace.analyse("metal_coordination"),
      ] as const;
      const [atom, residue, depiction, ...analyses] = await Promise.allSettled(tasks);
      if (!current()) return;
      const failures = [atom, residue, depiction, ...analyses]
        .filter((item): item is PromiseRejectedResult => item.status === "rejected")
        .map(item => String(item.reason));
      patch({
        atom: atom.status === "fulfilled" ? atom.value.panel as AtomPanel : null,
        residue: residue.status === "fulfilled" ? residue.value.panel as ResiduePanel : null,
        depiction: depiction.status === "fulfilled" ? depiction.value.depiction : null,
        environment: analyses.flatMap(item => item.status === "fulfilled"
          ? [localizeAnalysis(item.value.analysis, selection.atom_indices)] : []),
        explorationBusy: false,
        explorationError: failures.length ? `Some details are unavailable: ${failures.join("; ")}` : "",
      });
    },
    [patch],
  );

  /**
   * Install a selection the backend produced without a click behind it.
   *
   * The cascade (↑ / ↓), Invert and Select whole molecule all return a
   * *selection*, and every one of them has to reach the same four places a
   * click reaches: the panels, the menu's availability, the viewport's
   * highlight, and the state the next command acts on. `select` does that for
   * a click; this does it for the rest, so there is one description of what
   * "the selection changed" means rather than four that drift.
   *
   * The menu is re-fetched rather than assumed: availability is computed
   * against the selection, so growing an atom into a chain changes which
   * commands are offered — Cartoon becomes available, Angle stops being.
   */
  const installSelection = useCallback(
    async (selection: Selection) => {
      const menu = await workspace.menu();
      patch({ selection, menu });
      if (selection.atom_indices.length) {
        orbit.send("highlight_atoms", { atoms: selection.atom_indices });
      } else {
        orbit.send("clear_highlight");
      }
      await refreshPanels(selection);
      return selection;
    },
    [orbit, patch, refreshPanels],
  );

  const select = useCallback(
    (params: Parameters<typeof workspace.select>[0]) => {
      patch({ atom: null, residue: null, depiction: null, environment: [], analysis: null,
        explorationBusy: true, explorationError: "" });
      return selectionQueue.current.run(async current => {
        try {
          const { selection, menu } = await workspace.select(params);
          if (!current()) return null;
          patch({ selection, menu });
          if (selection.atom_indices.length) {
            orbit.send("highlight_atoms", { atoms: selection.atom_indices });
            // The renderer preference alone does not zoom on ordinary picks.
            // Frame explicitly, only for replace gestures (never Shift-toggle).
            if (focusPreference.current && (!params.mode || params.mode === "replace")
                && selection.residue_ids.length === 1) {
              orbit.send("workspace_command", { command_id: "view.focus",
                parameters: {}, atoms: selection.atom_indices });
            }
          } else orbit.send("clear_highlight");
          await refreshPanels(selection, current);
          return current() ? selection : null;
        } catch (error) {
          if (current()) patch({ explorationBusy: false, explorationError: String(error) });
          log(`[workspace] select: ${String(error)}`);
          return null;
        }
      });
    },
    [orbit, patch, refreshPanels, log],
  );

  const clearSelection = useCallback(() => {
    orbit.send("clear_highlight");
    patch({ selection: null, atom: null, residue: null, component: null, chain: null,
      depiction: null, environment: [], analysis: null, explorationBusy: false,
      explorationError: "", menu: null, menuAt: null });
    return selectionQueue.current.run(async current => {
      try {
        const { selection } = await workspace.clearSelection();
        if (current()) patch({ selection });
      } catch (error) { if (current()) patch({ error: String(error) }); }
    });
  }, [orbit, patch]);

  /* -------------------------------------------------------- context menu */

  const openMenu = useCallback(
    async (x: number, y: number) => {
      try {
        const menu = await workspace.menu();
        patch({ menu, menuAt: { x, y } });
      } catch (error) {
        log(`[workspace] menu: ${String(error)}`);
      }
    },
    [patch, log],
  );

  const closeMenu = useCallback(() => patch({ menuAt: null }), [patch]);

  /**
   * Fetch the catalogue without opening a menu anywhere.
   *
   * The scene panel offers the commands that act on the scene, and it can be
   * opened before anything has ever been selected — at which point `ui.menu`
   * is still null and the panel would have nothing to render. Availability is
   * computed against the current selection either way, so this is the same
   * catalogue the context menu gets, minus the position.
   */
  const loadMenu = useCallback(async () => {
    try {
      patch({ menu: await workspace.menu() });
    } catch (error) {
      log(`[workspace] menu: ${String(error)}`);
    }
  }, [patch, log]);

  /* ------------------------------------------------------------ commands */

  /* ------------------------------------------------------- measurement
   *
   * **Measure owns the click stream while it is active.**
   *
   * It used to ride on selection: every measuring click also replaced what was
   * selected, and the only feedback was a line in a panel far down the rail.
   * At Residue level it was worse — a click selected a whole residue while
   * feeding a single atom to the measurement, so the picture and the number
   * disagreed about what had been clicked.
   *
   * Now the renderer is told who owns picking, reports each click as
   * `tool_pick`, and leaves the selection alone. The user's Atom/Residue mode
   * is untouched underneath and is exactly what they return to.
   */

  const releasePicking = useCallback(() => {
    orbit.send("set_picking_owner", { owner: null });
  }, [orbit]);

  const beginMeasurement = useCallback(
    async (kind: string) => {
      try {
        const started = await workspace.startMeasurement(kind);
        pending.current = {
          id: started.measurement.id,
          kind: started.measurement.kind,
          have: started.measurement.atoms.length,
        };
        patch({ pendingMeasurement: pending.current, busy: "", error: "" });
        orbit.send("set_picking_owner", { owner: "measure" });
        return true;
      } catch (error) {
        patch({ busy: "", error: `measurement: ${String(error)}` });
        return false;
      }
    },
    [orbit, patch],
  );

  /** One click from the renderer while Measure owns picking. */
  const extendFromPick = useCallback(
    async (atomIndex: number) => {
      const active = pending.current;
      if (!active || !Number.isFinite(atomIndex) || atomIndex < 0) return;
      try {
        const extended = await workspace.extendMeasurement(active.id, atomIndex);
        const have = extended.measurement.atoms.length;
        const needed = MEASUREMENT_ARITY[active.kind] ?? 2;

        if (have >= needed) {
          pending.current = null;
          const values = await workspace.readMeasurements();
          // Finishing hands picking back but does *not* clear the selection
          // the user had before they started measuring.
          releasePicking();
          patch({ pendingMeasurement: null, measurements: values.values });
        } else {
          pending.current = { ...active, have };
          patch({ pendingMeasurement: pending.current });
        }
      } catch (error) {
        patch({ error: `measurement: ${String(error)}` });
      }
    },
    [patch, releasePicking],
  );

  /** Backspace: drop the last point without losing the measurement. */
  const retractMeasurement = useCallback(async () => {
    const active = pending.current;
    if (!active) return;
    try {
      const retracted = await workspace.retractMeasurement(active.id);
      pending.current = { ...active, have: retracted.measurement.atoms.length };
      patch({ pendingMeasurement: pending.current });
    } catch (error) {
      patch({ error: `measurement: ${String(error)}` });
    }
  }, [patch]);

  /** Escape: abandon it and return to ordinary selection. */
  const cancelMeasurement = useCallback(async () => {
    const active = pending.current;
    pending.current = null;
    patch({ pendingMeasurement: null });
    releasePicking();
    if (active) {
      try { await workspace.removeMeasurement(active.id); } catch { /* gone */ }
    }
  }, [patch, releasePicking]);

  const run = useCallback(
    async (command: InspectCommand, extra: Record<string, unknown> = {}) => {
      const parameters = { ...command.parameters, ...extra };

      // Renderer-only commands never reach Python. That is what makes Focus,
      // Isolate and a colour change instant: no round trip, no re-derivation,
      // one buffer write and one frame.
      if (command.mutability === "renderer_only") {
        // **A scene command carries no atoms, whatever is selected.**
        //
        // The renderer branches on exactly that: `representation.sticks` with
        // atoms restyles them, and with none restyles the scene. "Clear
        // representation override" in the scene panel means every atom, and
        // sending it the current selection would quietly turn it into "clear
        // this residue" — the one thing the panel is not for. The selection
        // stays selected; only the command's reach changes.
        orbit.send("workspace_command", {
          command_id: command.command_id,
          parameters,
          atoms: command.scene ? [] : (ui.selection?.atom_indices ?? []),
        });
        return;
      }

      patch({ busy: command.label, error: "" });
      try {
        if (command.command_id.startsWith("measure.")) {
          const kind = command.command_id.slice("measure.".length);
          await beginMeasurement(
            kind === "centroid" ? "centroid_distance"
              : kind === "minimum" ? "minimum_distance" : kind,
          );
          return;
        }

        if (command.command_id === "analysis.depiction") {
          const { depiction } = await workspace.depiction({
            atom_index: ui.selection?.atom_indices[0],
          });
          patch({ depiction, busy: "" });
          return;
        }

        /* The cascade and the set operations: they return a selection, not an
         * analysis.
         *
         * These used to be `renderer_only`, which sent them to the viewport,
         * which has no branch for any of them and returns `false` from its
         * `default`. Nothing threw and nothing was logged — Expand and Invert
         * were simply menu items that did nothing, for as long as they have
         * existed, while the RPCs to do them sat in the client uncalled.
         *
         * A refusal is reported rather than swallowed. "already at the
         * outermost level" and "this chain selection was made directly, not
         * grown from a smaller one" are the two answers a user actually needs
         * from ↑ and ↓, and both used to be invisible. */
        if (command.command_id === "select.expand" || command.command_id === "select.narrow") {
          const { selection, reason } =
            command.command_id === "select.expand"
              ? await workspace.expandSelection()
              : await workspace.narrowSelection();
          await installSelection(selection);
          log(`[workspace] ${command.command_id}: ${reason}`);
          // A refusal leaves the selection untouched and says why, in the same
          // place every other unavailable action says why.
          patch({
            busy: "",
            error: selection.atom_indices.length && !reason.startsWith("expanded")
              && !reason.startsWith("narrowed") ? reason : "",
          });
          return;
        }

        if (command.command_id === "select.invert") {
          const { selection } = await workspace.invertSelection();
          await installSelection(selection);
          patch({ busy: "" });
          return;
        }

        if (command.command_id === "select.connected"
            || command.command_id === "select.component") {
          // Anchored on the selection's first atom. "Everything reachable
          // through bonds" and "every occurrence of this component" are both
          // questions about one atom, and every atom of a selection that is
          // already one molecule or one component gives the same answer.
          const anchor = ui.selection?.atom_indices[0];
          if (anchor === undefined) {
            patch({ busy: "", error: "nothing is selected" });
            return;
          }
          const { selection, menu } = await workspace.select({
            level: command.command_id === "select.connected" ? "connected" : "component",
            atom_index: anchor,
          });
          patch({ selection, menu, busy: "" });
          if (selection.atom_indices.length) {
            orbit.send("highlight_atoms", { atoms: selection.atom_indices });
          }
          await refreshPanels(selection);
          return;
        }

        if (command.command_id.startsWith("analysis.") || command.command_id === "select.within") {
          const kind = {
            "analysis.contacts": "contacts",
            "analysis.clashes": "clashes",
            "analysis.hydrogen_bonds": "hydrogen_bonds",
            "analysis.local_environment": "local_environment",
            "analysis.coordination": "metal_coordination",
            "analysis.bonded_network": "bonded_neighbors",
            "select.within": "residues_within",
          }[command.command_id];
          if (!kind) {
            patch({ busy: "", error: `${command.command_id} has no analysis behind it` });
            return;
          }
          const { analysis } = await workspace.analyse(kind, parameters);
          patch({ analysis, busy: "" });
          orbit.send("set_overlay", {
            id: `analysis:${analysis.kind}`,
            segments: analysis.segments,
            color: "#2f6fed",
          });
          return;
        }

        if (command.mutability === "workflow_proposal") {
          if (command.command_id === "select.name" || command.command_id === "workflow.save_restraint_selection") {
            const name = String(parameters.name ?? "").trim();
            if (!name) {
              patch({ busy: "", error: "a named selection needs a name" });
              return;
            }
            await workspace.nameSelection(name, "", command.command_id);
          } else if (command.command_id === "workflow.review") {
            await workspace.review(describeSelection(ui.selection));
          } else {
            const kind = {
              "workflow.protonation_review": "protonation_review",
              "workflow.bond_order_review": "bond_order_review",
            }[command.command_id] ?? "general";
            await workspace.propose(kind, String(parameters.note ?? ""), "menu", command.command_id);
          }
          const { state } = await workspace.state();
          log(
            `[workspace] ${state.proposals.length} proposals, ` +
              `${state.named_selections.length} named selections, ` +
              `${state.review.length} in review`,
          );
          patch({ busy: "" });
          return;
        }

        patch({ busy: "", error: `${command.command_id} is not implemented in the shell` });
      } catch (error) {
        patch({
          busy: "",
          error: error instanceof Error ? error.message : String(error),
        });
      }
    },
    [orbit, patch, ui.selection, log, beginMeasurement, installSelection, refreshPanels],
  );

  /* ------------------------------------------------------------ findings */

  const attachFindings = useCallback(async () => {
    try {
      const { findings } = await workspace.findings();
      patch({ findings: findings ?? [], phase: "inspect_complete" });
      // Refresh the tree and track: findings mark the nodes they touch.
      const [tree, tracks] = await Promise.all([
        workspace.hierarchy(), workspace.sequence(),
      ]);
      patch({ hierarchy: tree.tree, sequence: tracks.tracks });
    } catch (error) {
      log(`[workspace] findings: ${String(error)}`);
    }
  }, [patch, log]);

  const focusFinding = useCallback(
    (finding: InteractiveFinding) => {
      patch({ activeFinding: finding.id });
      if (!finding.focus_atom_indices.length) return;
      orbit.send("highlight_atoms", { atoms: finding.focus_atom_indices });
      orbit.send("workspace_command", {
        command_id: "view.focus",
        parameters: {},
        atoms: finding.focus_atom_indices,
      });
      orbit.send("set_overlay", {
        id: `finding:${finding.id}`,
        segments: finding.overlay.segments,
        points: finding.overlay.points,
        kind: finding.overlay.kind,
        radius: finding.overlay.radius,
        color: finding.overlay.color,
      });
    },
    [orbit, patch],
  );

  const clearSeries = useCallback(() => patch({ series: null }), [patch]);

  const clearAnalysis = useCallback(() => {
    patch({ analysis: null });
    orbit.send("set_overlay", { id: null });
  }, [orbit, patch]);

  const removeMeasurement = useCallback(
    async (id: string) => {
      await workspace.removeMeasurement(id);
      const values = await workspace.readMeasurements();
      patch({ measurements: values.values });
    },
    [patch],
  );

  const focusAtoms = useCallback(
    (atoms: number[]) => {
      if (!atoms.length) return;
      orbit.send("highlight_atoms", { atoms });
      orbit.send("workspace_command", {
        command_id: "view.focus", parameters: {}, atoms,
      });
    },
    [orbit],
  );

  const setPhase = useCallback((phase: WorkspacePhase) => patch({ phase }), [patch]);

  /** Report a refusal in the one place refusals are shown. */
  const setError = useCallback((error: string) => patch({ error }), [patch]);

  /** Atom labels on the selection, on or off. Renderer-only. */
  const setLabels = useCallback(
    (enabled: boolean) => {
      patch({ labelsOn: enabled });
      orbit.send("set_labels", { enabled });
    },
    [orbit, patch],
  );

  /** Whether selecting moves the camera. A preference, not a capability. */
  const setFocusOnSelection = useCallback(
    (enabled: boolean) => {
      focusPreference.current = enabled;
      patch({ focusOnSelection: enabled });
      // Framing is owned by select(), so Shift multi-selection stays still.
      orbit.send("set_focus_on_selection", { enabled: false });
    },
    [orbit],
  );

  /**
   * Select from the 2D drawing.
   *
   * Goes through the renderer's own `select_atom_index` rather than only
   * through `workspace.select`, so a click in the depiction takes *exactly* the
   * path a click in the viewport takes: the residue is resolved, the
   * representation is promoted, the labels appear. Calling only the backend
   * here would light up the panel and leave the 3D scene untouched.
   */
  const selectFromDepiction = useCallback(
    (sceneIndex: number, options: { focus?: boolean } = {}) => {
      orbit.send("select_atom_index", {
        scene_atom_index: sceneIndex,
        focus: options.focus === true,
      });
      // select_atom_index emits atom_selected; do not send a duplicate RPC.
      // That event also carries the topology index for reduced-detail scenes.
    },
    [orbit, select],
  );

  /** Light an atom in 3D while the pointer is over it in the 2D drawing. */
  const hoverFromDepiction = useCallback(
    (sceneIndex: number) => {
      patch({ hoveredAtom: sceneIndex });
      orbit.send("highlight_atom_index", { scene_atom_index: sceneIndex });
    },
    [orbit, patch],
  );

  /** The reverse: a hover in the viewport lighting the 2D drawing. */
  const noteHover = useCallback(
    (sceneIndex: number) =>
      setUi((current) => {
        // Only the 2D drawing reads this (to light the same atom there). Moving the pointer over a protein
        // changes the hovered atom every few pixels, and each change re-rendered the whole application for
        // an atom that is not in the drawing at all: in the browser harness that made hovering a molecule
        // cost several times more than the picking it was meant to report.
        const inDrawing = sceneIndex >= 0
          && Boolean(current.depiction?.atoms.some((atom) => atom.scene_index === sceneIndex));
        const next = inDrawing ? sceneIndex : -1;
        return next === current.hoveredAtom ? current : { ...current, hoveredAtom: next };
      }),
    [],
  );

  /** Programmatic camera translation, for the shell's own controls. */
  const panCamera = useCallback(
    (dx: number, dy: number, dz = 0) => {
      orbit.send("pan_camera", { dx, dy, dz });
    },
    [orbit],
  );

  const resetCamera = useCallback(() => orbit.send("reset_camera", {}), [orbit]);

  /**
   * The molecular surface.
   *
   * Renderer-only: it is three screen-space passes over atom buffers already on
   * the GPU. There is no mesh to build, nothing to transfer, and turning it off
   * releases its render targets — which is why this is a toggle and not a job
   * with progress.
   */
  const setSurface = useCallback(
    (enabled: boolean, options: Record<string, unknown> = {}) => {
      patch({ surfaceOn: enabled });
      orbit.send("set_surface", { enabled, ...options });
    },
    [orbit, patch],
  );

  /**
   * Build the real surface: a mesh the backend computes and the renderer draws.
   *
   * Asks the cost first. A surface of a binding site is a fraction of a second
   * and a couple of megabytes; a surface of a whole protein is seconds and tens
   * of megabytes, and the user should be told which they are about to get
   * rather than discovering it by waiting.
   */
  const buildSurface = useCallback(
    async (options: {
      selectionOnly?: boolean; spacing?: number; probe?: number;
      kind?: string; smoothing?: number;
    } = {}) => {
      const request = {
        selection_only: options.selectionOnly !== false,
        spacing: options.spacing ?? 0.5,
        probe: options.probe ?? 1.4,
        kind: options.kind ?? "ses",
        smoothing: options.smoothing ?? 3,
      };
      patch({ surfaceBuilding: true, error: "" });
      try {
        const { estimate } = await workspace.surfaceEstimate(request);
        if (!estimate.feasible) {
          patch({ surfaceBuilding: false, surfaceReason: estimate.reason });
          return null;
        }
        const { surface } = await workspace.surface(request);
        if (surface.unavailable) {
          patch({ surfaceBuilding: false, surfaceReason: surface.unavailable });
          return null;
        }
        orbit.send("load_surface_mesh", { surface });
        patch({
          surfaceBuilding: false,
          surfaceReason: "",
          surfaceOn: true,
          surfaceMesh: {
            vertices: surface.vertex_count,
            triangles: surface.triangle_count,
            megabytes: Number(
              ((surface.vertex_count * 31 + surface.triangle_count * 12) / 1048576)
                .toFixed(1),
            ),
            method: surface.method,
            spacing: surface.spacing,
            seconds: surface.elapsed_seconds,
          },
        });
        log(
          `[surface] ${surface.vertex_count.toLocaleString()} vertices, ` +
            `${surface.triangle_count.toLocaleString()} triangles in ` +
            `${surface.elapsed_seconds}s at ${surface.spacing} A`,
        );
        return surface;
      } catch (error) {
        patch({
          surfaceBuilding: false,
          error: error instanceof Error ? error.message : String(error),
        });
        return null;
      }
    },
    [orbit, patch, log],
  );

  /** Release the mesh. Frees tens of megabytes of GPU memory immediately. */
  const clearSurface = useCallback(() => {
    orbit.send("load_surface_mesh", { surface: null });
    patch({ surfaceMesh: null, surfaceOn: false });
  }, [orbit, patch]);

  const setTraceRadius = useCallback(
    (radius: number) => {
      patch({ traceRadius: radius });
      orbit.send("set_trace_radius", { radius });
    },
    [orbit, patch],
  );

  /** Record what the renderer reported about the surface. */
  const noteSurface = useCallback(
    (status: { enabled: boolean; megabytes: number; reason: string }) =>
      patch({
        surfaceOn: status.enabled,
        surfaceMegabytes: status.megabytes,
        surfaceReason: status.reason,
      }),
    [patch],
  );

  /* ------------------------------------------------- saved selections */

  const refreshNamed = useCallback(async () => {
    try {
      const { named } = await workspace.named();
      patch({ named, namedError: "" });
    } catch (error) {
      patch({ namedError: String(error) });
    }
  }, [patch]);

  const saveNamed = useCallback(async (name: string) => {
    try {
      await workspace.nameSelection(name, "", "selections-panel");
      await refreshNamed();
    } catch (error) {
      patch({ namedError: String(error) });
    }
  }, [patch, refreshNamed]);

  const useNamed = useCallback(async (name: string) => {
    try {
      const { selection } = await workspace.useNamed(name);
      await installSelection(selection);
    } catch (error) {
      patch({ namedError: String(error) });
    }
  }, [installSelection, patch]);

  const deleteNamed = useCallback(async (name: string) => {
    try {
      await workspace.deleteNamed(name);
      await refreshNamed();
    } catch (error) {
      patch({ namedError: String(error) });
    }
  }, [patch, refreshNamed]);

  const renameNamed = useCallback(async (oldName: string, newName: string) => {
    try {
      await workspace.renameNamed(oldName, newName);
      await refreshNamed();
    } catch (error) {
      // e.g. the name is taken: say so, and leave both selections as they were
      patch({ namedError: String(error) });
      await refreshNamed();
    }
  }, [patch, refreshNamed]);

  /**
   * Apply what the copilot's tools did, in the order they did it.
   *
   * Every effect here was produced by a tool and read back from the backend
   * (the selection is the workspace's own, not the model's description of it),
   * and each one goes through the same functions a click does:
   * `installSelection` for a selection, the overlay for an analysis, the
   * viewport's `workspace_command` for a renderer-only command. The shell does
   * not interpret the model's text to decide any of it.
   */
  const applyCopilotEffects = useCallback(
    async (effects: CopilotEffect[]) => {
      for (const effect of effects) {
        if (effect.selection) await installSelection(effect.selection);
        if (effect.analysis) {
          patch({ analysis: effect.analysis });
          orbit.send("set_overlay", {
            id: `analysis:${effect.analysis.kind}`,
            segments: effect.analysis.segments,
            color: "#2f6fed",
          });
        }
        if (effect.series) patch({ series: effect.series });
        if (effect.named_changed) await refreshNamed();
        for (const action of effect.viewer_actions ?? []) {
          orbit.send("workspace_command", {
            command_id: action.command_id,
            parameters: action.parameters,
            atoms: action.atoms,
          });
        }
      }
    },
    [installSelection, orbit, patch, refreshNamed],
  );

  const selectedResidueIds = useMemo(
    () => new Set(ui.selection?.residue_ids ?? []),
    [ui.selection],
  );

  return {
    ui,
    selectedResidueIds,
    applyCopilotEffects,
    refreshNamed, saveNamed, useNamed, deleteNamed, renameNamed,
    open,
    select,
    clearSelection,
    openMenu,
    closeMenu,
    loadMenu,
    run,
    attachFindings,
    focusFinding,
    clearAnalysis,
    clearSeries,
    removeMeasurement,
    // Measure, as a tool that owns picking rather than as a rider on selection.
    beginMeasurement,
    extendFromPick,
    retractMeasurement,
    cancelMeasurement,
    focusAtoms,
    setPhase,
    setError,
    setLabels,
    setFocusOnSelection,
    setSurface,
    buildSurface,
    clearSurface,
    setTraceRadius,
    noteSurface,
    selectFromDepiction,
    hoverFromDepiction,
    noteHover,
    panCamera,
    resetCamera,
    reset: () => {
      selectionQueue.current.invalidate();
      geometryRef.current = null;
      pending.current = null;
      setUi(EMPTY);
    },
  };
}
