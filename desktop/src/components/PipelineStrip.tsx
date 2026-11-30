/**
 * The pipeline, compact.
 *
 * Every step the product will have is shown, because the shape of the pipeline
 * is information. A step the backend cannot drive yet is *quiet* — dimmed, with
 * no explanatory paragraph — because a future step is not a failure and should
 * not compete with the one the user is running. The reason lives in the
 * contextual panel, once, rather than repeated on every card.
 */

import type { ProjectView, RunRecord, StepId } from "../lib/protocol";
import { STATE_META } from "../lib/protocol";

interface Props {
  project: ProjectView | null;
  selected: StepId;
  onSelect: (step: StepId) => void;
  onRun: (step: StepId) => void;
  onCancel: () => void;
  inert?: boolean;
  /**
   * `vertical` puts the pipeline down the side of the stage.
   *
   * A column, not a strip, because the pipeline is a *sequence with states* —
   * read once, then worked beside — and a horizontal strip across the top
   * competed for the same band of attention as the tools, which are reached
   * for constantly. Only the axis changes; every step, state and control is
   * the same.
   */
  orientation?: "horizontal" | "vertical";
}

export function PipelineStrip({
  project, selected, onSelect, onRun, onCancel, inert, orientation,
}: Props) {
  const steps = project?.steps ?? [];
  const running = steps.find((s) => s.state === "running");
  const current = steps.find((s) => s.step === selected);

  return (
    <nav
      className={
        `strip${inert ? " inert" : ""}` +
        (orientation === "vertical" ? " vertical" : "")
      }
      aria-label="Pipeline"
      data-testid="pipeline"
    >
      <ol className="steps">
        {steps.map((step, index) => {
          const meta = STATE_META[step.state];
          const run: RunRecord | undefined = project?.runs.find(
            (r) => r.run_id === step.latest_run_id,
          );
          const unavailable = !step.available;
          const tone = unavailable ? "unavailable" : meta.tone;
          return (
            <li key={step.step} className="step-slot">
              {index > 0 && <span className="step-link" aria-hidden="true" />}
              <button
                className={`step step-${tone}${step.step === selected ? " selected" : ""}`}
                data-testid={`step-${step.step}`}
                onClick={() => onSelect(step.step)}
                aria-current={step.step === selected ? "step" : undefined}
                aria-label={
                  unavailable
                    ? `${step.label}: not available yet`
                    : `${step.label}: ${meta.label}`
                }
                title={unavailable ? "Not available yet" : meta.description}
                disabled={inert}
              >
                <span className="step-glyph" aria-hidden="true">
                  {unavailable ? "·" : meta.glyph}
                </span>
                <span className="step-name">{step.label}</span>
                {!unavailable && step.state !== "pending" && (
                  <span className="step-state">{meta.label}</span>
                )}
              </button>
              {step.state === "running" && run && (
                <span className="step-progress" aria-hidden="true">
                  <span
                    className="step-progress-fill"
                    style={{ width: `${Math.round(run.progress * 100)}%` }}
                  />
                </span>
              )}
            </li>
          );
        })}
      </ol>

      {!inert && (
        <div className="strip-actions">
          {running ? (
            <>
              <span className="strip-status">{
                project?.runs.find((r) => r.run_id === running.latest_run_id)
                  ?.progress_label || "Working"
              }</span>
              <button className="danger" data-testid="cancel-run" onClick={onCancel}>Cancel</button>
            </>
          ) : (
            <button
              className="primary"
              data-testid="run-step"
              onClick={() => onRun(selected)}
              disabled={!project?.structure_path || !current?.available}
            >
              Run {current?.label ?? ""}
            </button>
          )}
        </div>
      )}
    </nav>
  );
}
