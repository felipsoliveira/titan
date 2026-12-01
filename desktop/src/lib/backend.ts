/**
 * Talking to the backend, through the shell.
 *
 * `invoke` is the only channel. There is no `fetch`, no port, and no way to
 * spawn a process from here — the shell exposes three commands and none of them
 * runs a tool. That is the boundary: chemistry belongs to Python.
 */

import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";

import { PROTOCOL_VERSION, type BackendEvent, type ProjectView, type RunRecord } from "./protocol";
import type {
  ProtocolEntry, ProtocolView, TrajectoryEntry, TrajectoryManifest,
} from "./science";

export interface BackendConfig {
  python: string;
  backendSrc: string;
}

/** Where the shell found the Python and the backend on this machine (see `backend_config` in the shell). */
export async function backendConfig(): Promise<BackendConfig> {
  const found = (await invoke("backend_config")) as { python: string; backend_src: string };
  return { python: found.python, backendSrc: found.backend_src };
}

export async function startBackend(config: BackendConfig): Promise<void> {
  await invoke("backend_start", {
    config: { python: config.python, backend_src: config.backendSrc },
  });
}

export async function stopBackend(): Promise<void> {
  await invoke("backend_stop");
}

async function call<T>(method: string, params: Record<string, unknown> = {}): Promise<T> {
  return (await invoke("backend_call", { method, params })) as T;
}

export const backend = {
  hello: () =>
    call<{ protocol_version: number; steps: string[]; installations: unknown[] }>(
      "hello",
      { protocol_version: PROTOCOL_VERSION },
    ),
  createProject: (root: string, name: string) =>
    call<{ project: ProjectView }>("project.create", { root, name }),
  /** "New project": a scratch project, opened at once. */
  createScratchProject: () =>
    call<{ project: ProjectView }>("project.create_scratch"),
  /** Move the open (scratch) project to `root` and make it permanent. */
  saveProjectAs: (root: string) =>
    call<{ project: ProjectView }>("project.save_as", { root }),
  /** Back to the start screen. `discard` also deletes a scratch project (refused for a saved one). */
  closeProject: (discard = false) =>
    call<{ closed: boolean; discarded: boolean }>("project.close", { discard }),
  openProject: (root: string) =>
    call<{ project: ProjectView }>("project.open", { root }),
  viewProject: () => call<{ project: ProjectView }>("project.view"),
  setStructure: (path: string) =>
    call<{ project: ProjectView }>("project.set_structure", { path }),
  runInspect: (policy: Record<string, unknown>) =>
    call<{ run: RunRecord }>("run.inspect", { policy }),
  /**
   * Apply the reviewed operations from the inspection plan.
   *
   * Only ids cross. Sending a reconstructed operation would let this interface
   * send one the backend never proposed, and TypeScript would be deciding
   * chemistry — which is the boundary this whole module exists to hold.
   */
  runPrepare: (accepted: string[], rejected: string[] = []) =>
    call<{ run: RunRecord }>("run.prepare", {
      accepted_operation_ids: accepted,
      rejected_operation_ids: rejected,
    }),
  /**
   * Work out what the system is made of and give every part parameters.
   *
   * Only ids and category *names* cross. The interface may say "this component
   * is a lipid" and may not say what its bonds are — classification, routing
   * and charges are all decided from the bond graph, which lives in Python.
   */
  runParameterize: (options: {
    excluded?: string[];
    declared?: Record<string, string>;
    forceField?: Record<string, string>;
  } = {}) =>
    call<{ run: RunRecord }>("run.parameterize", {
      excluded_component_ids: options.excluded ?? [],
      declared_categories: options.declared ?? {},
      force_field: options.forceField ?? {},
    }),
  cancelRun: (runId: string) =>
    call<{ cancelled: boolean }>("run.cancel", { run_id: runId }),
  readArtifact: (path: string) =>
    call<{ path: string; content: string }>("artifact.read", { path }),

  listProtocols: () => call<{ protocols: ProtocolEntry[] }>("protocol.list"),
  openProtocol: (path: string) =>
    call<{ protocol: ProtocolView }>("protocol.open", { path }),

  listTrajectories: () => call<{ trajectories: TrajectoryEntry[] }>("trajectory.list"),
  openTrajectory: (path: string) =>
    call<{
      directory: string; manifest: TrajectoryManifest;
      follow: unknown; continuous: unknown; continuity: unknown; environment: unknown;
    }>("trajectory.open", { path }),

  /**
   * A binary artifact as an ArrayBuffer, checked against the sender's digest.
   *
   * Four re-encodings separate the file from this buffer: bytes → base64 →
   * a JSON line → the Rust shell → the WebView. None of them fails loudly when
   * they go wrong; a coordinate buffer that lost a byte still decodes, still
   * has a plausible length, and draws a molecule that is quietly incorrect.
   * The digest is compared here, on the decoded bytes, so a corrupt transfer
   * is an error and not a picture.
   *
   * The backend refuses anything above its inline limit. That refusal arrives
   * as `ArtifactTooLarge` and is passed through: the caller is meant to read
   * the file rather than retry the message.
   */
  readBytes: async (path: string): Promise<ArrayBuffer> => {
    const reply = await call<{ base64: string; bytes: number; sha256: string }>(
      "artifact.bytes",
      { path },
    );
    const binary = atob(reply.base64);
    const out = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i);

    if (out.length !== reply.bytes) {
      throw new Error(
        `${path}: decoded ${out.length} bytes, the backend sent ${reply.bytes}`,
      );
    }
    const digest = await crypto.subtle.digest("SHA-256", out);
    const hex = Array.from(new Uint8Array(digest))
      .map((b) => b.toString(16).padStart(2, "0"))
      .join("");
    if (hex !== reply.sha256) {
      throw new Error(
        `${path}: checksum mismatch after transport. The backend hashed ` +
          `${reply.sha256}, these bytes hash ${hex}. The buffer is corrupt ` +
          "and has not been drawn.",
      );
    }
    return out.buffer;
  },

  /**
   * Re-read the project from disk and reconcile it.
   *
   * A run describes the inputs it was given. When one of those files changes
   * underneath the project, the run still says "passed" and now means it about
   * something else. Reconciling is what turns that into `stale`.
   */
  refreshProject: () => call<{ project: ProjectView }>("project.refresh"),
};

export function onBackendEvent(
  handler: (event: BackendEvent) => void,
): Promise<UnlistenFn> {
  return listen<BackendEvent>("titan://event", (message) => {
    handler(message.payload);
  });
}

export function onBackendLog(handler: (line: string) => void): Promise<UnlistenFn> {
  return listen<string>("titan://stderr", (message) => handler(message.payload));
}
