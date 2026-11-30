/**
 * What the system is made of, and what happened to each part.
 *
 * Every value on screen here was decided by the backend and read out of the
 * Parameterize artifacts. This component labels, orders and highlights; it does
 * not classify a molecule, choose a route, or decide a charge. A category is a
 * statement about a bond graph, and TypeScript has never seen the bond graph.
 *
 * The two things a user must be able to tell apart at a glance:
 *
 *   a component that got parameters, and which route produced them
 *   a component that is blocked, and what is missing
 *
 * A blocked component is not a smaller version of a finished one. The system
 * cannot be built without it, so it is shown in full with its reason, rather
 * than greyed out at the bottom of the list.
 */

import { useState } from "react";

import type { ComponentView } from "../lib/protocol";
import { COMPONENT_CATEGORY_LABELS, ROUTE_LABELS } from "../lib/protocol";
import { shortHash } from "../lib/format";

interface Props {
  components: ComponentView[];
  selected: string | null;
  onSelect: (componentId: string | null) => void;
  onHighlight: (residueIds: string[], label: string) => void;
  onOpenArtifact: (path: string) => void;
}

function blocked(component: ComponentView): boolean {
  return component.executable === false || component.route === undefined;
}

export function ComponentPanel({
  components, selected, onSelect, onHighlight, onOpenArtifact,
}: Props) {
  const [occurrenceIndex, setOccurrenceIndex] = useState(0);

  if (components.length === 0) {
    return (
      <section className="panel" aria-label="Components">
        <h2>Components</h2>
        <p className="muted">
          Run Parameterise; the system's components appear once the backend has
          identified them.
        </p>
      </section>
    );
  }

  const current = components.find((c) => c.component_id === selected) ?? null;
  const occurrences = current?.occurrences ?? [];
  const occurrence = occurrences[Math.min(occurrenceIndex, occurrences.length - 1)];

  return (
    <section className="panel" aria-label="Components" data-testid="component-panel">
      <h2>
        Components
        <span className="count">{components.length}</span>
      </h2>

      <ul className="components" data-testid="component-list">
        {components.map((component) => {
          const isBlocked = blocked(component);
          return (
            <li key={component.component_id}>
              <button
                className={`component${component.component_id === selected ? " selected" : ""}${
                  isBlocked ? " component-blocked" : ""
                }`}
                data-testid={`component-${component.component_id}`}
                onClick={() => {
                  const next =
                    component.component_id === selected ? null : component.component_id;
                  setOccurrenceIndex(0);
                  onSelect(next);
                  onHighlight(
                    next ? component.occurrences[0]?.residue_ids ?? [] : [],
                    `component:${component.component_id}`,
                  );
                }}
              >
                <span className="component-head">
                  <strong>{component.formula}</strong>
                  {component.occurrences.length > 1 && (
                    <span className="component-copies">
                      ×{component.occurrences.length}
                    </span>
                  )}
                  <span className="muted">
                    {COMPONENT_CATEGORY_LABELS[component.category] ?? component.category}
                  </span>
                </span>
                <span className="component-route">
                  {ROUTE_LABELS[component.route ?? ""] ?? "Not routed"}
                  {component.cache_hit && (
                    <span className="component-cached" title="reused from the cache">
                      cached
                    </span>
                  )}
                </span>
                {/* Confidence is the *weakest* link — classification, chemistry
                    source and bond orders — so a number below 1 is a real
                    statement about how much is known, not decoration. */}
                <span className="component-confidence">
                  <span
                    className="component-confidence-fill"
                    style={{ width: `${Math.round(component.confidence * 100)}%` }}
                  />
                </span>
              </button>
            </li>
          );
        })}
      </ul>

      {current && (
        <div className="component-detail" data-testid="component-detail">
          <h3>{current.formula}</h3>

          {blocked(current) && current.reason && (
            <p className="failure-reason" data-testid="component-blocked-reason">
              {current.reason}
            </p>
          )}

          <dl className="facts">
            <dt>category</dt>
            <dd>
              {COMPONENT_CATEGORY_LABELS[current.category] ?? current.category}{" "}
              <span className="muted">{Math.round(current.confidence * 100)}%</span>
            </dd>
            <dt>decided by</dt>
            <dd>{current.classification_source.replace(/_/g, " ")}</dd>
            <dt>net charge</dt>
            <dd data-testid="component-charge">
              {current.net_charge > 0 ? `+${current.net_charge}` : current.net_charge}
            </dd>
            <dt>protonation</dt>
            <dd>
              {current.hydrogen_count} H
              {current.hydrogen_count === 0 && (
                <span className="muted"> — none explicit</span>
              )}
            </dd>
            <dt>bond orders</dt>
            <dd>{current.bond_orders_known ? "known" : "not known"}</dd>
            <dt>chemistry</dt>
            <dd>{current.chemistry_source.replace(/_/g, " ")}</dd>
            <dt>identity</dt>
            <dd><code>{shortHash(current.identity_key)}</code></dd>
          </dl>

          {/* Runners-up. Two categories that fit almost equally is exactly the
              case where the user has to choose, so it is never hidden. */}
          {current.competing.length > 0 && (
            <>
              <h3>Also fits</h3>
              <ul className="contract-kinds" data-testid="component-competing">
                {current.competing.slice(0, 3).map((candidate) => (
                  <li key={candidate.category} className="missing">
                    {COMPONENT_CATEGORY_LABELS[candidate.category] ?? candidate.category}
                    {" "}
                    {Math.round(candidate.confidence * 100)}%
                  </li>
                ))}
              </ul>
            </>
          )}

          {current.evidence.length > 0 && (
            <>
              <h3>Evidence</h3>
              <ul className="evidence" data-testid="component-evidence">
                {current.evidence.map((item) => (
                  <li key={item.kind + item.statement}>
                    <span className="muted">{item.kind.replace(/_/g, " ")}</span>
                    <br />
                    {item.statement}
                  </li>
                ))}
              </ul>
            </>
          )}

          {occurrences.length > 0 && (
            <>
              <h3>
                Occurrences
                <span className="count">{occurrences.length}</span>
              </h3>
              {/* One chemistry, several places in the structure. Stepping
                  between them highlights each in the viewport, which is the
                  only way to check that "×4" means the four you expect. */}
              <div className="toggle-group">
                <button
                  className="toggle"
                  data-testid="occurrence-previous"
                  disabled={occurrences.length < 2}
                  onClick={() => {
                    const next =
                      (occurrenceIndex - 1 + occurrences.length) % occurrences.length;
                    setOccurrenceIndex(next);
                    onHighlight(
                      occurrences[next].residue_ids,
                      `occurrence:${occurrences[next].occurrence_id}`,
                    );
                  }}
                >
                  ‹
                </button>
                <span className="occurrence-label" data-testid="occurrence-label">
                  {occurrence?.residue_names.join(", ") || occurrence?.occurrence_id}
                  {occurrence?.chain && (
                    <span className="muted"> · chain {occurrence.chain}</span>
                  )}
                </span>
                <button
                  className="toggle"
                  data-testid="occurrence-next"
                  disabled={occurrences.length < 2}
                  onClick={() => {
                    const next = (occurrenceIndex + 1) % occurrences.length;
                    setOccurrenceIndex(next);
                    onHighlight(
                      occurrences[next].residue_ids,
                      `occurrence:${occurrences[next].occurrence_id}`,
                    );
                  }}
                >
                  ›
                </button>
              </div>
            </>
          )}

          {current.atoms && current.atoms.length > 0 && (
            <>
              <h3>Atoms</h3>
              <table className="atoms" data-testid="component-atoms">
                <thead>
                  <tr>
                    <th>atom</th><th>type</th><th>charge</th><th>from</th>
                  </tr>
                </thead>
                <tbody>
                  {current.atoms.slice(0, 40).map((atom) => (
                    <tr key={atom.index}>
                      <td>{atom.name || `${atom.element}${atom.index}`}</td>
                      <td><code>{atom.atom_type || "—"}</code></td>
                      <td className="numeric">
                        {atom.partial_charge.toFixed(4)}
                      </td>
                      <td className="muted">{atom.parameter_source}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {current.atoms.length > 40 && (
                <p className="muted">
                  {current.atoms.length - 40} more in the manifest.
                </p>
              )}
              {typeof current.total_partial_charge === "number" && (
                <dl className="facts">
                  <dt>sum of charges</dt>
                  <dd data-testid="component-charge-sum">
                    {current.total_partial_charge.toFixed(4)}
                  </dd>
                </dl>
              )}
            </>
          )}

          {current.references && current.references.length > 0 && (
            <>
              <h3>Parameters from</h3>
              <ul className="tools" data-testid="component-references">
                {current.references.map((reference) => (
                  <li key={reference}>{reference}</li>
                ))}
              </ul>
            </>
          )}

          {current.files && Object.keys(current.files).length > 0 && (
            <>
              <h3>Files</h3>
              <ul className="artifacts">
                {Object.entries(current.files).map(([name, path]) => (
                  <li key={name}>
                    <button
                      className="artifact-open"
                      data-testid={`component-file-${name}`}
                      onClick={() => onOpenArtifact(path)}
                      title={path}
                    >
                      <span className="artifact-head">
                        <strong>{name}</strong>
                      </span>
                      <span className="muted">{path.split("/").pop()}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      )}
    </section>
  );
}
