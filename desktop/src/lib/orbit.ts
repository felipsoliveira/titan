/**
 * The Orbit contract, from the host's side.
 *
 * The renderer is a molecular viewport and nothing else. It draws, it reports
 * what the user pointed at, and it answers commands. The header, the pipeline,
 * the findings, the panels and the status belong to this application — keeping
 * a second set of them inside the viewport produced an application inside an
 * application, which is what this contract exists to end.
 *
 * The transport is `postMessage` while the renderer is still an iframe. Nothing
 * in this file depends on that: no DOM node crosses the boundary, no live
 * object, and every message is a plain serialisable envelope with a version and
 * an optional correlation id. When the renderer becomes a real component the
 * transport changes and the commands do not.
 */

export const ORBIT_PROTOCOL_VERSION = 1;

export type OrbitCommand =
  | "load_scene"
  // The typed-array route. A geometry payload is buffers, not objects, and is
  // what the shell sends the moment a structure is opened — before Inspect has
  // run and therefore before any finding exists.
  | "load_geometry"
  // Every renderer-only command from the backend's catalogue. The shell routes
  // by `mutability` and forwards only these; nothing here decides chemistry.
  | "workspace_command"
  | "set_overlay"
  // Selection and hover driven from the 2D drawing. Both take the *same* path
  // a viewport click takes, so the two views cannot disagree about what is
  // selected.
  | "select_atom_index"
  | "highlight_atom_index"
  | "set_labels"
  | "set_focus_on_selection"
  // Camera translation. The camera moves; no coordinate is ever written.
  | "pan_camera"
  | "reset_camera"
  // The molecular surface and the tube's thickness. Both renderer-only.
  | "set_surface"
  | "set_trace_radius"
  | "load_surface_mesh"
  | "set_quality"
  | "get_metrics"
  | "set_view"
  | "select_atom"
  | "select_residue"
  | "highlight_atoms"
  // The selection level is a session mode, not a per-click modifier. Both
  // documents can change it — the shell's control and either Ctrl tap — and
  // both route here so the two cannot disagree about which mode is active.
  | "set_selection_level"
  // A tool taking the click stream, Measure being the first. The level stays
  // where the user left it underneath.
  | "set_picking_owner"
  // Depth cueing. Bounds are in angstrom from the camera.
  | "set_fog"
  | "clear_highlight"
  | "set_representation"
  | "set_detail"
  | "load_trajectory"
  | "set_frame"
  | "set_playback"
  | "set_tracking"
  | "set_coordinate_representation"
  | "set_temporal_regime"
  | "set_local_environment"
  | "set_measurement"
  | "get_state";

/* ---------------------------------------------------------- payloads
 *
 * **The shell and the renderer agree on one shape per command, in one place.**
 *
 * They did not, and it cost the Inspect workspace its highlights: this file
 * sent `highlight_atoms {atoms: [...]}` while `viewer/index.html` read only
 * `residue_ids` and defaulted anything else to an empty list. Both sides were
 * internally consistent, `Record<string, unknown>` accepted every spelling,
 * and the result was a finding click that cleared the highlight and reported
 * success. Nothing failed; the atoms simply never lit.
 *
 * The types below are the compile-time half of the fix and
 * `ORBIT_SCHEMA` in the viewer is the runtime half. They are written to match
 * each other field for field — a command that typechecks here is accepted
 * there, and a command that does not is rejected there with a named reason
 * rather than silently reinterpreted.
 */

/** A scene atom index: what the renderer draws, joined through the lineage. */
export type SceneAtomIndex = number;

/**
 * Light a set of atoms, or a set of residues. Exactly one, never both.
 *
 * The `?: never` arms are what make "both" and "neither" compile errors. They
 * mirror the viewer's `exactly_one_of`, so the two halves cannot drift into
 * disagreeing about which field wins.
 */
export type HighlightAtomsPayload =
  | { atoms: SceneAtomIndex[]; residue_ids?: never; finding_id?: string | null }
  | { residue_ids: string[]; atoms?: never; finding_id?: string | null };

export interface SelectAtomIndexPayload {
  scene_atom_index: SceneAtomIndex;
  level?: string;
  mode?: string;
  focus?: boolean;
  quiet?: boolean;
}

/** `null` is how the host says nothing is hovered any more. */
export interface HighlightAtomIndexPayload {
  scene_atom_index: SceneAtomIndex | null;
}

export interface SelectResiduePayload {
  residue_id: string;
  level?: string;
}

/** The two levels a user can be in. `set` is internal to the renderer. */
export type SelectionLevel = "atom" | "residue";

export interface SetSelectionLevelPayload {
  level: SelectionLevel;
}

/** `null` hands picking back to normal selection. */
export interface SetPickingOwnerPayload {
  owner: string | null;
}

export interface SetFogPayload {
  enabled?: boolean;
  near?: number;
  far?: number;
}

export interface WorkspaceCommandPayload {
  command_id: string;
  parameters?: Record<string, unknown>;
  /** May be empty: `view.reset` acts on the scene, not on a selection. */
  atoms?: SceneAtomIndex[];
}

export interface SetOverlayPayload {
  /** `null` removes every overlay. */
  id: string | null;
  segments?: unknown[];
  points?: unknown[];
  kind?: string;
  radius?: number;
  color?: string;
}

export type EmptyPayload = Record<string, never>;

/**
 * The commands whose payloads are pinned. The rest are still free-form; this
 * is where the hardening currently reaches, and adding one is one line here
 * and one entry in the viewer's `ORBIT_SCHEMA`.
 */
export interface OrbitCommandPayloads {
  highlight_atoms: HighlightAtomsPayload;
  clear_highlight: EmptyPayload;
  select_atom_index: SelectAtomIndexPayload;
  highlight_atom_index: HighlightAtomIndexPayload;
  select_residue: SelectResiduePayload;
  set_selection_level: SetSelectionLevelPayload;
  set_picking_owner: SetPickingOwnerPayload;
  set_fog: SetFogPayload;
  workspace_command: WorkspaceCommandPayload;
  set_overlay: SetOverlayPayload;
}

export type OrbitPayload<C extends OrbitCommand> =
  C extends keyof OrbitCommandPayloads
    ? OrbitCommandPayloads[C]
    : Record<string, unknown>;

/**
 * Params are optional only where an empty object is a valid payload.
 *
 * `orbit.send("clear_highlight")` stays legal; `orbit.send("highlight_atoms")`
 * does not compile, because there is no such thing as highlighting nothing —
 * that is what `clear_highlight` is.
 */
type OrbitSendArgs<C extends OrbitCommand> =
  EmptyPayload extends OrbitPayload<C>
    ? [params?: OrbitPayload<C>]
    : [params: OrbitPayload<C>];

export type OrbitEventType =
  | "ready"
  | "scene_loaded"
  | "geometry_loaded"
  | "workspace_command_applied"
  | "overlay_changed"
  | "context_menu_requested"
  | "atom_hovered"
  | "selection_cleared"
  | "labels_changed"
  | "surface_changed"
  | "trace_radius_changed"
  | "surface_mesh_changed"
  | "quality_changed"
  | "metrics"
  | "view_changed"
  | "atom_selected"
  | "residue_selected"
  | "selection_level_changed"
  | "picking_owner_changed"
  | "fog_changed"
  /** A click consumed by the tool that owns picking, e.g. Measure. */
  | "tool_pick"
  | "highlight_changed"
  | "representation_changed"
  | "trajectory_loaded"
  | "playback_changed"
  | "frame_changed"
  | "tracking_changed"
  | "local_environment_changed"
  | "measurement_changed"
  | "camera_changed"
  | "state"
  | "render_error";

export interface OrbitEvent {
  channel: "titan/orbit";
  protocol_version: number;
  type: OrbitEventType;
  correlation_id: string | null;
  payload: Record<string, unknown>;
}

/** What the renderer reports about itself. Read-only; nothing here is authority. */
export interface OrbitState {
  has_scene: boolean;
  which: string | null;
  detail: string | null;
  atom_count: number;
  residue_count: number;
  selected: string | null;
  level: string | null;
  representation: string | null;
  frame_index: number | null;
  frame_count: number | null;
  time: string | null;
  playing: boolean;
  camera: string | null;
  coordinate_representation: string | null;
  highlighted: number;
  environment: Record<string, number> | null;
}

export class OrbitClient {
  private frame: HTMLIFrameElement | null = null;
  private ready = false;
  private counter = 0;
  private pending = new Map<string, (event: OrbitEvent) => void>();
  private listeners = new Set<(event: OrbitEvent) => void>();
  private queue: { command: OrbitCommand; params: Record<string, unknown> }[] = [];

  /** The iframe most recently attached. `attach(null)` on unmount does not forget it. */
  private lastFrame: HTMLIFrameElement | null = null;

  attach(frame: HTMLIFrameElement | null) {
    this.frame = frame;
    // A *different* iframe is a renderer that has not said `ready` yet (a new project after going back to the start
    // screen mounts a fresh one). Keeping `ready = true` would post the first commands into a document that is still
    // loading, and they would be lost. Re-attaching the SAME element (an effect re-running) must not reset: that
    // renderer is already up and will not announce itself again.
    if (frame && frame !== this.lastFrame) {
      this.lastFrame = frame;
      this.ready = false;
      this.queue = [];
    }
  }

  /** Every message is checked: channel, version, and the frame it came from. */
  receive(message: MessageEvent): OrbitEvent | null {
    const data = message.data as OrbitEvent | undefined;
    if (!data || data.channel !== "titan/orbit") return null;
    if (this.frame && message.source !== this.frame.contentWindow) return null;
    if (data.protocol_version !== ORBIT_PROTOCOL_VERSION) {
      this.listeners.forEach((fn) =>
        fn({
          ...data,
          type: "render_error",
          payload: {
            reason:
              `renderer speaks Orbit v${data.protocol_version}, this shell ` +
              `speaks v${ORBIT_PROTOCOL_VERSION}`,
          },
        }),
      );
      return null;
    }

    if (data.type === "ready") {
      this.ready = true;
      // Anything sent before the renderer answered is delivered now, in order.
      const queued = this.queue.splice(0);
      // Already typechecked at their call sites; the queue is a transport
      // detail and re-proving the shape here would need a cast either way.
      queued.forEach((item) => this.post(item.command, item.params));
    }
    if (data.correlation_id && this.pending.has(data.correlation_id)) {
      this.pending.get(data.correlation_id)!(data);
      this.pending.delete(data.correlation_id);
    }
    this.listeners.forEach((fn) => fn(data));
    return data;
  }

  on(handler: (event: OrbitEvent) => void): () => void {
    this.listeners.add(handler);
    return () => this.listeners.delete(handler);
  }

  send<C extends OrbitCommand>(command: C, ...rest: OrbitSendArgs<C>): void {
    const params = (rest[0] ?? {}) as Record<string, unknown>;
    if (!this.frame?.contentWindow) return;
    if (!this.ready) {
      this.queue.push({ command, params });
      return;
    }
    this.post(command, params);
  }

  /** The wire write, once. Every send and every replay goes through here. */
  private post(command: OrbitCommand, params: Record<string, unknown>): void {
    if (!this.frame?.contentWindow) return;
    this.frame.contentWindow.postMessage(
      {
        channel: "titan/orbit",
        protocol_version: ORBIT_PROTOCOL_VERSION,
        command,
        params,
        correlation_id: null,
      },
      "*",
    );
  }

  /** Send and await the matching reply, so a caller can sequence work. */
  request(
    command: OrbitCommand,
    params: Record<string, unknown> = {},
    timeoutMs = 8000,
  ): Promise<OrbitEvent> {
    return new Promise((resolve, reject) => {
      if (!this.frame?.contentWindow) return reject(new Error("no renderer"));
      const id = `c${++this.counter}`;
      const timer = setTimeout(() => {
        this.pending.delete(id);
        reject(new Error(`Orbit did not answer ${command} in ${timeoutMs} ms`));
      }, timeoutMs);
      this.pending.set(id, (event) => {
        clearTimeout(timer);
        if (event.type === "render_error") {
          reject(new Error(String(event.payload.reason ?? "render error")));
        } else {
          resolve(event);
        }
      });
      this.frame.contentWindow.postMessage(
        {
          channel: "titan/orbit",
          protocol_version: ORBIT_PROTOCOL_VERSION,
          command,
          params,
          correlation_id: id,
        },
        "*",
      );
    });
  }

  get isReady(): boolean {
    return this.ready;
  }

  reset(): void {
    this.ready = false;
    this.queue = [];
    this.pending.clear();
  }
}
