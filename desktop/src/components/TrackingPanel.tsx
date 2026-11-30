/**
 * Follow, coordinate representation, temporal regime, local environment and the
 * active measurement.
 *
 * Four independent axes, kept independent. The camera is where the viewpoint
 * is; the representation is what the coordinates mean; the temporal regime is
 * how the frames relate to each other. Combining any two of them into one
 * control produced a label that said "Raw coordinates" over imaged coordinates,
 * which is what ADR 0013 exists to prevent.
 */

import { useState } from "react";

import {
  CAMERA_MODES, REPRESENTATIONS, TEMPORAL_REGIMES,
} from "../lib/science";

export interface TrackingState {
  camera: string | null;
  representation: string | null;
  temporal: string | null;
  inputSpace: string | null;
  outputSpace: string | null;
  targetLabel: string | null;
  targetIndices: number[];
  alignment: { semantic: string; topology_atom_count: number; omitted_from_scene: number } | null;
  rmsd: number | null;
  checkpoint: number | null;
  framesReplayed: number | null;
  environment: (Record<string, number> & { from_periodic_replica?: number }) | null;
  radius: string | null;
  measurement: {
    first: number; second: number; distance: number | null;
    space: string; outOfShell: boolean;
  } | null;
}

interface Props {
  tracking: TrackingState;
  onCamera: (mode: string) => void;
  onRepresentation: (mode: string) => void;
  onTemporal: (regime: string) => void;
  onEnvironment: (enabled: boolean, radius: string) => void;
  onMeasure: (second: number | null) => void;
  neighbours: { index: number; label: string; distance: number }[];
}

export function TrackingPanel({
  tracking, onCamera, onRepresentation, onTemporal, onEnvironment, onMeasure,
  neighbours,
}: Props) {
  const [radius, setRadius] = useState("6 Å");
  if (!tracking.targetLabel) {
    return (
      <section className="panel" aria-label="Tracking">
        <h2>Tracking</h2>
        <p className="muted">
          No target. Select an atom in the viewport to follow it.
        </p>
      </section>
    );
  }

  const group = (
    title: string,
    options: { id: string; label: string }[],
    active: string | null,
    onPick: (id: string) => void,
  ) => (
    <>
      <div className="group-title">{title}</div>
      <div className="group">
        {options.map((option) => (
          <button
            key={option.id}
            className={`group-option${active === option.id ? " active" : ""}`}
            data-testid={`${title.toLowerCase().replace(/ /g, "-")}-${option.id}`}
            onClick={() => onPick(option.id)}
          >
            {option.label}
          </button>
        ))}
      </div>
    </>
  );

  return (
    <section className="panel" aria-label="Tracking">
      <h2>{tracking.targetLabel}</h2>
      <p className="muted">
        topology atom {tracking.targetIndices.join(", ")}
      </p>

      {group("Camera", CAMERA_MODES, tracking.camera, onCamera)}
      {group("Coordinates", REPRESENTATIONS, tracking.representation, onRepresentation)}
      {group("Temporal representation", TEMPORAL_REGIMES, tracking.temporal, onTemporal)}

      <dl className="facts">
        <dt>space</dt>
        <dd>{tracking.inputSpace} → {tracking.outputSpace}</dd>
        {tracking.alignment && (
          <>
            <dt>alignment</dt>
            <dd>
              {tracking.alignment.semantic} ·{" "}
              {tracking.alignment.topology_atom_count.toLocaleString()} fitted
            </dd>
          </>
        )}
        {tracking.rmsd !== null && (
          <><dt>rmsd</dt><dd>{tracking.rmsd.toFixed(3)} Å</dd></>
        )}
        {tracking.checkpoint !== null && (
          <>
            <dt>reconstructed from</dt><dd>checkpoint {tracking.checkpoint}</dd>
            <dt>frames replayed</dt><dd>{tracking.framesReplayed}</dd>
          </>
        )}
      </dl>

      {/* Local environment. The radius carries its unit because a bare number
          is ambiguous between angstrom and nanometre, and the backend refuses
          one — the control matches the contract rather than papering over it.
          Nothing here searches for neighbours; it asks and shows the answer. */}
      <h3>Local environment</h3>
      <div className="control-row">
        <label>
          <span className="muted">radius</span>
          <input
            className="radius"
            data-testid="environment-radius"
            value={radius}
            onChange={(event) => setRadius(event.target.value)}
          />
        </label>
        <button
          className={`pin${tracking.environment ? " active" : ""}`}
          data-testid="toggle-environment"
          onClick={() => onEnvironment(!tracking.environment, radius)}
        >
          {tracking.environment ? "Hide" : "Show"}
        </button>
      </div>

      {tracking.environment && (
        <>
          <dl className="facts">
            <dt>selected by topology</dt>
            <dd data-testid="env-selected">
              {tracking.environment.selected_by_topology}
            </dd>
            <dt>drawn in scene</dt>
            <dd data-testid="env-drawn">{tracking.environment.drawn_in_scene}</dd>
            <dt>omitted by detail level</dt>
            <dd data-testid="env-omitted">
              {tracking.environment.omitted_by_detail_level}
            </dd>
            {tracking.environment.from_periodic_replica !== undefined && (
              <>
                <dt>from a periodic replica</dt>
                <dd data-testid="env-replicas">
                  {tracking.environment.from_periodic_replica}
                </dd>
              </>
            )}
          </dl>

          {neighbours.length > 0 && (
            <ul className="neighbours" data-testid="neighbour-list">
              {neighbours.slice(0, 12).map((n) => (
                <li key={n.index}>
                  <button
                    className="neighbour"
                    data-testid={`measure-${n.index}`}
                    onClick={() => onMeasure(n.index)}
                    title={`topology atom ${n.index}`}
                  >
                    <span className="nlabel">{n.label}</span>
                    <span className="ndist">{n.distance.toFixed(2)} Å</span>
                  </button>
                </li>
              ))}
            </ul>
          )}
        </>
      )}

      <h3>Measurement</h3>
      {tracking.measurement ? (
        <>
          <div className="measure-row" data-testid="measurement">
            {tracking.measurement.outOfShell ? (
              <b>outside the shell</b>
            ) : (
              <b data-testid="measurement-distance">
                {tracking.measurement.distance?.toFixed(3)} Å
              </b>
            )}
            <span>
              {tracking.measurement.first} → {tracking.measurement.second}
            </span>
            <span>{tracking.measurement.space}</span>
          </div>
          <button className="pin" data-testid="clear-measurement"
                  onClick={() => onMeasure(null)}>
            Clear measurement
          </button>
        </>
      ) : (
        <p className="muted">
          Pick a neighbour above to measure the distance to it.
        </p>
      )}
    </section>
  );
}
