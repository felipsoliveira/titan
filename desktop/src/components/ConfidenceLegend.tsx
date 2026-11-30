/**
 * The key for a predicted model's colours.
 *
 * AlphaFold stores its confidence (pLDDT) where an experiment stores B-factors, so a model that is drawn by
 * confidence needs its key on screen: blue is not "cold", it is "trust this". The numbers are the same four
 * fixed bands the viewer paints with (`workspace/confidence.py`), with how many residues fall in each.
 */
import type { ModelInfo } from "../lib/workspace";

const BANDS = [
  { id: "very_high", label: "Very high", range: "> 90", rgb: "0, 83, 214" },
  { id: "confident", label: "Confident", range: "70 – 90", rgb: "101, 203, 243" },
  { id: "low", label: "Low", range: "50 – 70", rgb: "255, 219, 19" },
  { id: "very_low", label: "Very low", range: "< 50", rgb: "255, 125, 69" },
] as const;

export function ConfidenceLegend({ model, onRecolour }: { model: ModelInfo; onRecolour: () => void }) {
  const confidence = model.confidence;
  const total = confidence?.residues ?? 0;
  return (
    <aside className="confidence-legend" aria-label="Model confidence" data-testid="confidence-legend">
      <header>
        <strong>AlphaFold model</strong>
        <span className="muted">
          {[model.accession, model.organism].filter(Boolean).join(" · ")}
        </span>
        {model.description && <span className="confidence-desc">{model.description}</span>}
      </header>
      <ol>
        {BANDS.map((band) => {
          const count = confidence?.bands?.[band.id] ?? 0;
          const share = total ? Math.round((count / total) * 100) : 0;
          return (
            <li key={band.id} title={`${count} of ${total} residues`}>
              <i style={{ background: `rgb(${band.rgb})` }} aria-hidden="true" />
              <span className="confidence-name">{band.label}</span>
              <span className="muted confidence-range">{band.range}</span>
              <span className="confidence-share">{share}%</span>
            </li>
          );
        })}
      </ol>
      <footer>
        {confidence && <span>mean pLDDT <b>{confidence.mean.toFixed(1)}</b></span>}
        <button type="button" className="link" onClick={onRecolour} title="Colour the whole model by confidence again">
          colour by pLDDT
        </button>
      </footer>
      <p className="muted confidence-note">A prediction, not an experiment: low-confidence regions are not reliable structure.</p>
    </aside>
  );
}
