/**
 * Analyses, measurements, and the state of the structure being opened.
 *
 * Every analysis result shows its **method and parameters** beside the count.
 * "14 hydrogen bonds" is not a fact on its own — the number depends entirely on
 * the donor–acceptor cutoff and whether an angular criterion could be applied,
 * and two programs reporting different numbers for the same structure are
 * usually both right about different definitions. So the criterion is on
 * screen, not in a manual.
 *
 * Limitations are shown for the same reason. An analysis that says what it
 * cannot see is one a user can rely on; one that quietly omits metal
 * coordination from its clash list, without saying so, is not.
 */

import type {
  AnalysisResult,
  InteractiveFinding,
  MeasurementValue,
} from "../lib/workspace";
import { MEASUREMENT_ARITY } from "../lib/workspace";

/* -------------------------------------------------- opening and inspecting */

export type WorkspacePhase =
  | "empty"
  | "opening"
  | "loaded"
  | "inspect_running"
  | "inspect_complete"
  | "inspect_cancelled"
  | "inspect_failed";

const PHASE_TEXT: Record<WorkspacePhase, { label: string; detail: string }> = {
  empty: { label: "No structure", detail: "Open a structure to begin." },
  opening: {
    label: "Opening structure",
    detail: "Reading the file and working out connectivity.",
  },
  loaded: {
    label: "Structure loaded",
    detail:
      "The structure is on screen and can be navigated. Run Inspect to have it " +
      "analysed; it will keep working while you look around.",
  },
  inspect_running: {
    label: "Inspect running",
    detail:
      "The structure stays interactive. Findings appear as they are produced.",
  },
  inspect_complete: {
    label: "Inspect complete",
    detail: "Every finding is bound to the structure already on screen.",
  },
  inspect_cancelled: {
    label: "Inspect cancelled",
    detail:
      "The work was stopped and nothing was written. The structure is still " +
      "loaded and Inspect can be run again.",
  },
  inspect_failed: {
    label: "Inspect failed",
    detail: "The structure is still loaded. See the log for what went wrong.",
  },
};

export function WorkspaceStatus({
  phase, detail, phaseLabel, elapsedSeconds, indeterminate, onCancel, onOpenLog,
}: {
  phase: WorkspacePhase;
  /** The level-of-detail summary, when a structure is loaded. */
  detail?: string;
  /** Which backend phase is running, in its own words. */
  phaseLabel?: string;
  elapsedSeconds?: number;
  indeterminate?: boolean;
  onCancel?: () => void;
  onOpenLog?: () => void;
}) {
  const text = PHASE_TEXT[phase];
  const running = phase === "opening" || phase === "inspect_running";

  return (
    <section
      className={`panel workspace-status ${phase}`}
      title={text.detail}
      data-testid="workspace-status"
      data-phase={phase}
    >
      <div className="status-line">
        <span className={"status-dot" + (running ? " busy" : "")} aria-hidden="true" />
        <strong>{text.label}</strong>
        {running && elapsedSeconds !== undefined && (
          <span className="muted mono">{elapsedSeconds.toFixed(0)}s</span>
        )}
      </div>
      {/* The explanation is for when something is happening or went wrong; a loaded
          structure does not need a paragraph telling the user it is loaded. */}
      {phase !== "loaded" && phase !== "inspect_complete" && <p className="muted">{text.detail}</p>}

      {running && phaseLabel && (
        <div className="phase">
          <span className="phase-label" data-testid="phase-label">{phaseLabel}</span>
          <div
            className={"phase-bar" + (indeterminate ? " indeterminate" : "")}
            role="progressbar"
            aria-label={phaseLabel}
            // No `aria-valuenow` when the phase has no numeric progress. A bar
            // showing a percentage for a subprocess of unknown length is an
            // invented number, and the one thing worse than no progress is
            // progress that is wrong.
            aria-valuetext={indeterminate ? "in progress" : undefined}
          />
        </div>
      )}

      {detail && <p className="detail-summary" data-testid="detail-summary">{detail}</p>}

      <div className="status-actions">
        {running && onCancel && (
          <button type="button" data-testid="cancel-workspace" onClick={onCancel}>
            Cancel
          </button>
        )}
        {onOpenLog && (
          <button type="button" className="link" onClick={onOpenLog}>
            Open log
          </button>
        )}
      </div>
    </section>
  );
}

/* ------------------------------------------------------------- analyses */

export function AnalysisResultPanel({
  result, onFocusHit, onClear,
}: {
  result: AnalysisResult | null;
  onFocusHit: (atomIndices: number[]) => void;
  onClear: () => void;
}) {
  if (!result) return null;

  return (
    <section className="panel analysis" data-testid="analysis-panel">
      <h2>
        {result.kind.replace(/_/g, " ")}
        <span className="count-pill">{result.hits.length}</span>
      </h2>
      <p>{result.summary}</p>

      <h3>Method</h3>
      <p className="muted method">{result.method}</p>
      {Object.keys(result.parameters).length > 0 && (
        <p className="mono parameters">
          {Object.entries(result.parameters)
            .map(([key, value]) => `${key} = ${value}`)
            .join("   ")}
        </p>
      )}

      {result.truncated && (
        <p className="warn" data-testid="analysis-truncated">
          The list is truncated. More matches exist than can usefully be drawn or
          scrolled; narrow the selection to see the rest.
        </p>
      )}

      <ul className="hit-list">
        {result.hits.slice(0, 300).map((hit, index) => (
          <li key={index} className={hit.severity}>
            <button
              type="button"
              className="link"
              data-testid={`hit-${index}`}
              onClick={() => onFocusHit(hit.atom_indices)}
            >
              {hit.label || `hit ${index + 1}`}
            </button>
            {hit.value !== null && (
              <span className="mono">
                {hit.value} {hit.unit}
              </span>
            )}
            {hit.detail && <span className="muted">{hit.detail}</span>}
          </li>
        ))}
      </ul>

      {result.limitations.length > 0 && (
        <>
          <h3>What this does not catch</h3>
          <ul className="limitations">
            {result.limitations.map((limitation) => (
              <li key={limitation}>{limitation}</li>
            ))}
          </ul>
        </>
      )}

      <button type="button" data-testid="clear-analysis" onClick={onClear}>
        Clear
      </button>
    </section>
  );
}

/* --------------------------------------------------------- measurements */

export function MeasurementPanel({
  values, pending, onRemove, onFocus,
}: {
  values: MeasurementValue[];
  /** The measurement waiting for more clicks, if any. */
  pending: { id: string; kind: string; have: number } | null;
  onRemove: (id: string) => void;
  onFocus: (atomIndices: number[]) => void;
}) {
  if (!values.length && !pending) return null;

  return (
    <section className="panel measurements" data-testid="measurement-panel">
      <h2>Measurements</h2>

      {pending && (
        <p className="pending" data-testid="measurement-pending">
          {(() => {
            const needed = MEASUREMENT_ARITY[pending.kind] ?? 2;
            const left = Math.max(needed - pending.have, 0);
            return left === 1
              ? `Click one more atom to complete the ${pending.kind}.`
              : `Click ${left} more atoms to complete the ${pending.kind}.`;
          })()}
        </p>
      )}

      <ul className="measurement-list">
        {values.map((value) => (
          <li key={value.id}>
            <button
              type="button"
              className="link"
              data-testid={`measurement-${value.id}`}
              onClick={() => onFocus(value.atom_indices)}
            >
              {value.kind}
            </button>
            {value.unavailable ? (
              <span className="muted">{value.unavailable}</span>
            ) : (
              <>
                <span className="mono">{value.text}</span>
                <span className="chip" title={`coordinate space: ${value.space}`}>
                  {value.space}
                </span>
              </>
            )}
            <button
              type="button"
              className="link small"
              onClick={() => onRemove(value.id)}
              aria-label={`Remove ${value.kind}`}
            >
              remove
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

/* -------------------------------------------------------------- findings */

export function FindingPanel({
  findings, active, onSelect, onAction,
}: {
  findings: InteractiveFinding[];
  active: string | null;
  onSelect: (finding: InteractiveFinding) => void;
  onAction: (finding: InteractiveFinding, commandId: string) => void;
}) {
  if (!findings.length) return null;

  return (
    <section className="panel findings" data-testid="findings-panel">
      <h2>
        Findings
        <span className="count-pill">{findings.length}</span>
      </h2>
      <ul className="finding-list">
        {findings.slice(0, 400).map((finding) => (
          <li
            key={finding.id}
            className={
              `finding ${finding.severity}` +
              (active === finding.id ? " active" : "") +
              (finding.blocking ? " blocking" : "")
            }
          >
            <button
              type="button"
              className="finding-head"
              data-testid={`finding-${finding.id}`}
              onClick={() => onSelect(finding)}
            >
              <span className="finding-title">{finding.title}</span>
              <span className="mono muted">{finding.code}</span>
              {!finding.atom_indices.length && (
                <span className="chip" title="this finding is about the file, not a place in it">
                  no location
                </span>
              )}
            </button>

            {active === finding.id && (
              <div className="finding-body">
                {finding.detail && <p>{finding.detail}</p>}
                {finding.hint && <p className="hint">{finding.hint}</p>}
                {finding.overlay.label && (
                  <p className="muted">Overlay: {finding.overlay.label}</p>
                )}
                <div className="finding-actions">
                  {finding.actions.map((action) => (
                    <button
                      key={action.command_id}
                      type="button"
                      data-testid={`finding-action-${finding.id}-${action.command_id}`}
                      title={action.reason}
                      className={
                        action.mutability === "workflow_proposal" ? "proposal" : ""
                      }
                      onClick={() => onAction(finding, action.command_id)}
                    >
                      {action.label}
                    </button>
                  ))}
                </div>
                <p className="muted provenance">
                  {finding.source}
                  {finding.provenance.run_id && ` · run ${finding.provenance.run_id}`}
                </p>
              </div>
            )}
          </li>
        ))}
      </ul>
    </section>
  );
}
