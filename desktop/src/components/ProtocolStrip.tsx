/**
 * The protocol, as a strip of stages along the bottom.
 *
 * Equal widths in logical order — not a timeline. A minimisation of 5,000
 * cycles and a 500 ns production are different kinds of thing, and drawing them
 * to scale would make the one a user must read shortest.
 *
 * Hovering a restraint asks Orbit to light exactly the atoms it holds; the
 * counts come from the projection the backend resolved against the real
 * topology. No mask is interpreted here.
 */

import type { ProtocolView, StageView } from "../lib/science";

interface Props {
  protocol: ProtocolView;
  selectedStage: string | null;
  onSelectStage: (id: string) => void;
  onHoverRestraint: (stage: StageView | null) => void;
  onPinRestraint: (stage: StageView) => void;
  pinnedStage: string | null;
}

export function ProtocolStrip({
  protocol, selectedStage, onSelectStage, onHoverRestraint, onPinRestraint,
  pinnedStage,
}: Props) {
  return (
    <section className="timeline" aria-label="Protocol stages">
      <div className="timeline-head">
        <strong>{protocol.name}</strong>
        <span className="muted">
          {" "}
          {protocol.stages.length === 1 ? "1 stage" : `${protocol.stages.length} stages`}
          {/* A protocol of minimisations has no simulated time, and "0 fs" reads
              as a duration of zero rather than as "duration does not apply". */}
          {protocol.total_duration && protocol.total_duration !== "0 fs"
            ? ` · ${protocol.total_duration}`
            : " · no dynamics"}
          {protocol.total_frames ? ` · ${protocol.total_frames.toLocaleString()} frames` : ""}
        </span>
      </div>
      <ol className="stages">
        {protocol.stages.map((stage) => {
          const restraint = stage.restraint;
          const pinned = pinnedStage === stage.id;
          return (
            <li key={stage.id}>
              <button
                className={
                  `stage-chip${selectedStage === stage.id ? " selected" : ""}` +
                  `${stage.enabled ? "" : " disabled"}${pinned ? " pinned" : ""}`
                }
                data-testid={`stage-${stage.id}`}
                onClick={() => onSelectStage(stage.id)}
                onMouseEnter={() => restraint && onHoverRestraint(stage)}
                onMouseLeave={() => !pinned && onHoverRestraint(null)}
                aria-current={selectedStage === stage.id ? "step" : undefined}
              >
                <span className="stage-name">{stage.name}</span>
                <span className="stage-type">{stage.type}</span>
                {restraint && (
                  <span
                    className="stage-restraint"
                    data-testid={`restraint-${stage.id}`}
                    onClick={(event) => { event.stopPropagation(); onPinRestraint(stage); }}
                    title={`${restraint.projection.topology_atom_count.toLocaleString()} atoms held`}
                  >
                    ⛓ {restraint.projection.topology_atom_count.toLocaleString()}
                  </span>
                )}
                {!stage.enabled && <span className="stage-off">off</span>}
              </button>
            </li>
          );
        })}
      </ol>
    </section>
  );
}
