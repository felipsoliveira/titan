import type { AnalysisResult } from "../lib/workspace";

const TITLES: Record<string, string> = {
  contacts: "Nearby contacts", hydrogen_bonds: "H-bond candidates", metal_coordination: "Coordination candidates",
};
export function ExplorationPanel({ results, busy, error, selectionCount, onFocus }: {
  results: AnalysisResult[]; busy: boolean; error: string; selectionCount: number;
  onFocus: (atoms: number[]) => void;
}) {
  return <section className="panel exploration-panel" data-testid="exploration-panel" aria-busy={busy}>
    <h2>Local environment</h2>
    <p>Contacts touching the selection. Distances alone do not establish a hydrogen bond or a coordination bond.</p>
    {selectionCount > 1 && <p>Multiple residues selected: the drawing shows the first; contacts cover the selection.</p>}
    {busy && <p role="status">Loading chemistry and nearby contacts…</p>}
    {error && <p role="alert" className="fetch-error">{error}</p>}
    {!busy && !results.length && !error && <p>Click an amino acid or ligand to explore its chemistry and surroundings.</p>}
    {results.map(result => <details key={result.kind} open={result.kind === "contacts"}>
      <summary>{TITLES[result.kind] ?? result.kind} · {result.hits.length}</summary>
      <p>{result.summary}</p>
      <p className="exploration-method">{result.method}</p>
      <p className="mono">{Object.entries(result.parameters).map(([key,value]) => `${key}: ${value}`).join(" · ")}</p>
      {result.truncated && <p>Source results are truncated; absence here does not rule out a contact.</p>}
      {result.limitations.length > 0 && <ul>{result.limitations.map(note => <li key={note}>{note}</li>)}</ul>}
      <ul className="hit-list">{result.hits.slice(0, 40).map((hit, index) => <li key={index}>
        <button type="button" className="link" onClick={() => onFocus(hit.atom_indices)}>{hit.label}</button>
        {hit.value !== null && <span className="mono">{hit.value} {hit.unit}</span>}
        {hit.detail && <span>{hit.detail}</span>}
      </li>)}</ul>
      {result.hits.length > 40 && <p>Showing the first 40 of {result.hits.length} matches. Narrow the selection for a shorter list.</p>}
    </details>)}
  </section>;
}
