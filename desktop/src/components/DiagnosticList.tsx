/**
 * The findings — once, here, in the shell.
 *
 * The renderer used to carry its own copy of this list; two panels showed the
 * same eighteen items in two styles. Now there is one, and clicking an entry
 * asks the renderer to light the geometry it belongs to. The residue ids come
 * from the same scene contract the renderer drew, so nothing is matched by name
 * or number on the way across.
 */

import type { DiagnosticRecord } from "../lib/protocol";

interface Props {
  diagnostics: DiagnosticRecord[];
  residuesFor: (diagnostic: DiagnosticRecord) => string[];
  activeCode: string | null;
  onSelect: (diagnostic: DiagnosticRecord | null) => void;
}

const ORDER = { critical: 0, error: 1, warning: 2, info: 3 } as const;

export function DiagnosticList({
  diagnostics, residuesFor, activeCode, onSelect,
}: Props) {
  if (!diagnostics.length) {
    return (
      <section className="panel" aria-label="Findings">
        <h2>Findings</h2>
        <p className="muted">Nothing reported.</p>
      </section>
    );
  }

  const sorted = [...diagnostics].sort(
    (a, b) => ORDER[a.severity] - ORDER[b.severity],
  );
  const blocking = sorted.filter(
    (d) => d.severity === "error" || d.severity === "critical",
  ).length;

  return (
    <section className="panel" aria-label="Findings">
      <h2>
        Findings
        <span className="count-group">
          {blocking > 0 && <span className="count count-blocking">{blocking}</span>}
          <span className="count">{diagnostics.length}</span>
        </span>
      </h2>
      <ul className="findings">
        {sorted.map((finding, index) => {
          const residues = residuesFor(finding);
          const active = activeCode === finding.code;
          return (
            <li key={`${finding.code}-${index}`}>
              <button
                className={`finding sev-${finding.severity}${active ? " active" : ""}`}
                data-testid={`finding-${finding.code}`}
                onClick={() => onSelect(active ? null : finding)}
                aria-pressed={active}
              >
                <span className="finding-head">
                  <span className="finding-severity">{finding.severity}</span>
                  <code className="finding-code">{finding.code}</code>
                  {residues.length > 0 && (
                    <span className="finding-count">{residues.length}</span>
                  )}
                </span>
                <span className="finding-title">{finding.title}</span>
                {active && finding.detail && (
                  <span className="finding-detail">{finding.detail}</span>
                )}
                {active && finding.hint && (
                  <span className="finding-hint">{finding.hint}</span>
                )}
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
