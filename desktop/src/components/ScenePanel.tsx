/**
 * Scene appearance: the surface, and how thick the polymer tube is.
 *
 * **This floats over the viewport; it does not live in the right rail.** The
 * rail is for what is *selected* — the atom, the residue, the findings about
 * them — and it scrolls. Putting a slider you adjust while watching the
 * molecule inside a scrolling column meant reaching past the inspector to find
 * it, dragging, and losing your place in the panel underneath. An appearance
 * control belongs next to the thing whose appearance it changes.
 *
 * Everything here is renderer-only: it changes pixels and costs no round trip.
 *
 * The surface panel states what it costs, because that is the whole reason it
 * is shaped the way it is: a screen-space surface is three viewport textures
 * whatever the structure, and a user deciding whether to leave it on deserves
 * the number rather than a reassurance.
 */

import { useEffect, useRef } from "react";

import type { InspectCommand } from "../lib/workspace";

interface Props {
  surfaceReason: string;
  surfaceMesh: {
    vertices: number; triangles: number; megabytes: number;
    method: string; spacing: number; seconds: number;
  } | null;
  surfaceBuilding: boolean;
  hasSelection: boolean;
  traceRadius: number;
  onBuildSurface: (options: { selectionOnly?: boolean; spacing?: number }) => void;
  onClearSurface: () => void;
  onSurface: (enabled: boolean, options?: Record<string, unknown>) => void;
  onTraceRadius: (radius: number) => void;
  /**
   * The catalogue's `scene` commands, in catalogue order.
   *
   * Empty while the catalogue has not arrived — the panel can be opened
   * before anything has been selected — and the camera reset stands in until
   * it does, so the button a user reaches for is never simply absent.
   */
  sceneCommands: InspectCommand[];
  onRunCommand: (command: InspectCommand) => void;
  onResetCamera: () => void;
  onClose: () => void;
}

export function ScenePanel({
  surfaceReason, surfaceMesh, surfaceBuilding,
  hasSelection, traceRadius, sceneCommands,
  onBuildSurface, onClearSurface, onSurface, onTraceRadius, onRunCommand,
  onResetCamera, onClose,
}: Props) {
  const node = useRef<HTMLDivElement>(null);

  // Escape closes, and a click outside closes. Not a click *inside*: dragging a
  // slider ends with a pointerup that would otherwise dismiss the panel
  // mid-adjustment.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") { event.stopPropagation(); onClose(); }
    };
    const onDown = (event: MouseEvent) => {
      if (node.current && !node.current.contains(event.target as Node)) onClose();
    };
    window.addEventListener("keydown", onKey, true);
    window.addEventListener("mousedown", onDown, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      window.removeEventListener("mousedown", onDown, true);
    };
  }, [onClose]);

  return (
    <div
      ref={node}
      className="scene-panel"
      role="dialog"
      aria-label="Scene appearance"
      data-testid="scene-panel"
    >
      <header className="scene-panel-head">
        <strong>Scene</strong>
        <button
          type="button"
          className="scene-panel-close"
          onClick={onClose}
          aria-label="Close"
        >
          ×
        </button>
      </header>

      <section className="scene-group">
        <h3>Surface</h3>
        {/* When the GPU cannot draw it, say so here rather than by greying the
            button that opens this panel — an explanation nobody can reach is
            not an explanation. */}
        {surfaceReason && !surfaceMesh && (
          <p className="warn" data-testid="surface-unavailable">{surfaceReason}</p>
        )}
        {surfaceMesh ? (
          <>
            <div className="control-row">
              <label>Shown</label>
              <button type="button" data-testid="surface-clear" onClick={onClearSurface}>
                Remove
              </button>
            </div>
            <p className="muted" data-testid="surface-method">{surfaceMesh.method}</p>
            <p className="muted mono">
              {surfaceMesh.vertices.toLocaleString()} vertices ·{" "}
              {surfaceMesh.triangles.toLocaleString()} triangles ·{" "}
              {surfaceMesh.megabytes} MB · built in {surfaceMesh.seconds}s
            </p>

            <div className="control-row">
              <label htmlFor="surface-opacity">Opacity</label>
              <input
                id="surface-opacity" type="range" min="0.2" max="1" step="0.05"
                defaultValue="1"
                data-testid="surface-opacity"
                onChange={(event) =>
                  onSurface(true, { opacity: Number(event.target.value) })}
              />
            </div>
            <p className="muted">
              Below full opacity the nearest layer of the surface is drawn and the
              cartoon and any selected residue show through it. Deeper layers are
              not blended — that needs order-independent transparency, which this
              does not do.
            </p>
          </>
        ) : (
          <>
            <div className="control-row">
              <label>Build</label>
              <button
                type="button"
                data-testid="surface-build"
                disabled={surfaceBuilding || Boolean(surfaceReason)}
                onClick={() => onBuildSurface({ selectionOnly: hasSelection })}
              >
                {surfaceBuilding ? "Building…" : "Build"}
              </button>
            </div>
            <p className="muted">
              {surfaceReason ? surfaceReason : (
                <>
                  A solvent-excluded surface: a 1.4 Å probe rolled over the van der
                  Waals spheres, with the reentrant patches a rolled probe leaves.
                  {hasSelection
                    ? " Built for the current selection."
                    : " Built for the whole structure — select a site or a ligand first to make it quicker."}
                </>
              )}
            </p>
            <div className="control-row">
              <label htmlFor="surface-spacing">Detail</label>
              <select
                id="surface-spacing"
                data-testid="surface-spacing"
                defaultValue="0.5"
                onChange={(event) =>
                  onBuildSurface({
                    selectionOnly: hasSelection,
                    spacing: Number(event.target.value),
                  })}
              >
                <option value="0.7">Coarse — 0.7 Å</option>
                <option value="0.5">Standard — 0.5 Å</option>
                <option value="0.4">Fine — 0.4 Å</option>
                <option value="0.3">Very fine — 0.3 Å</option>
              </select>
            </div>
          </>
        )}
      </section>

      <section className="scene-group">
        <h3>Tube</h3>
        <div className="control-row">
          <label htmlFor="trace-radius">Thickness</label>
          <input
            id="trace-radius" type="range" min="0.08" max="1.6" step="0.02"
            value={traceRadius}
            data-testid="trace-radius"
            onChange={(event) => onTraceRadius(Number(event.target.value))}
          />
          <span className="mono">{traceRadius.toFixed(2)} Å</span>
        </div>
        <p className="muted">
          The polymer backbone is drawn as a tube. It is not a secondary-structure
          cartoon — helices as ribbons and sheets as arrows need secondary
          structure assigned, which Inspect does not do.
        </p>
      </section>

      {/*
        * **Where the commands that act on the scene live.**
        *
        * They were in the context menu, next to Focus and Isolate, which made
        * them read as acting on whatever had been right-clicked — "Reset view"
        * returns the camera and the visibility of the whole structure, and
        * "Clear representation override" returns every atom to the scene's
        * representation. The catalogue marks them `scene` and this renders
        * exactly what carries that flag, so the two places cannot drift.
        *
        * Sent with no atoms, which is what makes them scene commands: with a
        * selection, `representation.clear` means "return *this* to the scene's
        * representation", and that is what "Hide sticks" is for in the menu.
        */}
      <section className="scene-group">
        <h3>Scene</h3>
        {sceneCommands.length === 0 && (
          <button type="button" data-testid="reset-camera" onClick={onResetCamera}>
            Reset view
          </button>
        )}
        {sceneCommands.map((command) => (
          <button
            key={command.command_id}
            type="button"
            data-testid={`scene-${command.command_id}`}
            title={command.description}
            disabled={!command.availability.available}
            onClick={() => onRunCommand(command)}
          >
            {command.label}
          </button>
        ))}
      </section>
    </div>
  );
}
