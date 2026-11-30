/**
 * What the selected step is, in one place.
 *
 * A step the backend cannot drive yet explains itself here — its dependencies,
 * what it needs, and where it can be run instead — rather than repeating that
 * paragraph on every card in the strip.
 */

import type { ProjectView, RunRecord, StepId } from "../lib/protocol";
import {
  STATE_META, STEP_LABELS, consumable, resolveKind, verified,
} from "../lib/protocol";
import { bytes, clock, elapsed, shortHash } from "../lib/format";

interface Props {
  run: RunRecord | null;
  step: StepId;
  project: ProjectView | null;
  onOpenArtifact: (path: string) => void;
}

export function StepPanel({ run, step, project, onOpenArtifact }: Props) {
  const view = project?.steps.find((s) => s.step === step);
  const label = view?.label ?? STEP_LABELS[step];

  if (view && !view.available) {
    const dependencies = view.depends_on
      .map((d) => STEP_LABELS[d as StepId] ?? d)
      .join(", ");

    // Two different things, and the difference matters. A viewer that is wired
    // but has nothing to show is not the same as a step the shell cannot drive:
    // one is waiting for an artifact, the other for code. Saying "not connected"
    // for both would tell a user their protocol is unsupported when it is
    // merely absent.
    const viewer = step === "protocol" || step === "trajectory";
    return (
      <section className="panel" aria-label="Step">
        <h2>
          {label}
          <span className="badge badge-unavailable">
            {viewer ? "Nothing to show" : "Not available yet"}
          </span>
        </h2>
        <p className="muted">{view.unavailable_reason}</p>
        <dl className="facts">
          <dt>needs</dt>
          <dd>{dependencies || "nothing"}</dd>
          <dt>status</dt>
          <dd>{viewer ? "connected · read-only · no artifact" : "not connected to the desktop"}</dd>
        </dl>
      </section>
    );
  }

  if (!run) {
    return (
      <section className="panel" aria-label="Step">
        <h2>{label}</h2>
        <p className="muted">
          {project?.structure_path
            ? "This step has not run in this project."
            : "Open a structure to begin."}
        </p>
      </section>
    );
  }

  const meta = STATE_META[run.state];
  return (
    <section className="panel" aria-label="Step">
      <h2>
        {label}
        <span className={`badge badge-${meta.tone}`} title={meta.description}>
          <span aria-hidden="true">{meta.glyph}</span> {meta.label}
        </span>
      </h2>

      {run.state === "stale" && run.stale_reason && (
        <p className="stale-reason">{run.stale_reason}</p>
      )}

      {/* A failure is not a finding among others. Nothing was concluded, so the
          reason goes above the facts rather than partway down a diagnostics
          list the user has to notice is different this time. */}
      {run.state === "failed" && (
        <p className="failure-reason" data-testid="failure-reason">
          {run.execution_failure
            ? `${run.execution_failure.exception_type}: ${run.execution_failure.message}`
            : "A required artifact is missing or does not match what this run recorded."}
          {run.artifact_validation &&
            run.artifact_validation.missing_kinds.length > 0 && (
              <code>
                not verified: {run.artifact_validation.missing_kinds.join(", ")}
              </code>
            )}
        </p>
      )}

      {/* A `passed` nothing ever checked. The tick is the backend's, but the
          claim behind it is weaker, and saying so is cheaper than a user
          building a topology on it. */}
      {consumable(run.state) && !verified(run) && (
        <p className="unverified-note" data-testid="unverified-note">
          This result predates the artifact contract for {label}. It was settled
          from its diagnostics alone and nothing read its output back. Re-run it
          before anything downstream consumes it.
        </p>
      )}

      <dl className="facts">
        <dt>run</dt><dd><code>{run.run_id}</code></dd>
        <dt>started</dt><dd>{clock(run.started_at)}</dd>
        <dt>elapsed</dt><dd>{elapsed(run.started_at, run.finished_at)}</dd>
        <dt>settings</dt><dd><code>{shortHash(run.configuration_hash)}</code></dd>
        {Object.entries(run.input_hashes).map(([name, hash]) => (
          <div className="fact-row" key={name}>
            <dt>{name}</dt><dd><code>{shortHash(hash)}</code></dd>
          </div>
        ))}
      </dl>

      {run.tools.length > 0 && (
        <>
          <h3>Tools</h3>
          <ul className="tools">
            {run.tools.map((tool) => (
              <li key={`${tool.name}-${tool.installation_id}`}>
                <strong>{tool.name}</strong>{" "}
                <span className="muted">{tool.version}</span>
              </li>
            ))}
          </ul>
        </>
      )}

      {/* What the step owed and what it paid. Rendered from the backend's own
          verdict — this component does not decide whether a contract was met,
          it shows which kinds came back verified and which did not. */}
      {run.artifact_validation?.applicable && (
        <>
          <h3>Artifact contract</h3>
          <ul className="contract-kinds" data-testid="contract-kinds">
            {run.artifact_validation.required_kinds.map((kind) => {
              const missing = run.artifact_validation!.missing_kinds.includes(kind);
              return (
                <li
                  key={kind}
                  className={missing ? "missing" : ""}
                  title={missing ? "not verified" : "read back and verified"}
                  data-testid={`contract-${kind}`}
                >
                  {kind}
                </li>
              );
            })}
          </ul>
        </>
      )}

      {run.artifacts.length > 0 && (
        <>
          <h3>Artifacts</h3>
          <ul className="artifacts" data-testid="artifact-list">
            {run.artifacts.map((artifact) => (
              <li key={artifact.path}>
                <button
                  className="artifact-open"
                  data-testid={`artifact-${resolveKind(artifact.kind)}`}
                  onClick={() => onOpenArtifact(artifact.path)}
                  title={artifact.path}
                >
                  <span className="artifact-head">
                    <strong>{resolveKind(artifact.kind)}</strong>
                    <span className="muted">{bytes(artifact.bytes)}</span>
                  </span>
                  <code className="artifact-hash">{shortHash(artifact.sha256)}</code>
                  <span className="muted">{artifact.description}</span>
                </button>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  );
}
