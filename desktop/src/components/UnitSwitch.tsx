/**
 * Which coordinates are on screen: the deposited asymmetric unit, or the biological assembly.
 *
 * They are different things and the difference is not cosmetic: the asymmetric unit is what sat in the
 * crystal's repeating box (half a haemoglobin tetramer, 1 of the 60 copies of a capsid protein), the
 * assembly is what the molecule is in life. Both are one click away, and the one being shown is stated.
 */
import type { ModelInfo } from "../lib/workspace";

export function UnitSwitch({ model, disabled, onPick }: {
  model: ModelInfo; disabled?: boolean; onPick: (assembly: number | null) => void;
}) {
  const current = model.assembly ?? null;
  const option = (label: string, value: number | null, hint: string) => (
    <button type="button" className={"unit-option" + (current === value ? " active" : "")} aria-pressed={current === value}
      disabled={disabled || current === value} title={hint} data-testid={`unit-${value ?? "au"}`}
      onClick={() => onPick(value)}>
      {label}
    </button>
  );
  return (
    <div className="unit-switch" role="group" aria-label="Coordinates" data-testid="unit-switch">
      <span className="unit-label">Unit</span>
      {option("As deposited", null, "The asymmetric unit: what the crystal's repeating box holds")}
      {option("Assembly 1", 1, "The biological assembly: what the molecule is in life (a capsid, a tetramer)")}
    </div>
  );
}
