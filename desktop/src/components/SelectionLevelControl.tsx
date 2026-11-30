/**
 * The selection level, shown and reachable.
 *
 * **The mode must not be invisible.** The grammar this replaces put the
 * meaning of a click inside a held Ctrl key: a plain click took an atom, a
 * Ctrl-click took its residue, and nothing on screen said so. Replacing one
 * hidden mode with another — a persistent level with no indicator — would be
 * worse, because it would persist.
 *
 * So the level is a labelled control, not a colour: the two options are always
 * both visible, the active one carries `aria-pressed` as well as its styling,
 * and the tooltip names the shortcut. There is a second, quieter indicator on
 * the viewport itself, because that is where the user's eyes are when the mode
 * matters.
 */

import type { SelectionLevel } from "../lib/orbit";

const LEVELS: { id: SelectionLevel; label: string; hint: string }[] = [
  {
    id: "atom",
    label: "Atom",
    hint: "A click selects one atom. Tap Ctrl to switch to Residue.",
  },
  {
    id: "residue",
    label: "Residue",
    hint:
      "A click selects the whole residue or component, keeping the atom you " +
      "clicked as the primary one. Tap Ctrl to switch to Atom.",
  },
];

export function SelectionLevelControl({
  level, disabled, onChange,
}: {
  level: SelectionLevel;
  disabled?: boolean;
  onChange: (level: SelectionLevel) => void;
}) {
  return (
    <div
      className="selection-level"
      role="group"
      aria-label="Selection level"
      data-testid="selection-level"
    >
      <span className="selection-level-label">Selection</span>
      {LEVELS.map((entry) => (
        <button
          key={entry.id}
          type="button"
          className={
            "selection-level-option" + (entry.id === level ? " active" : "")
          }
          // Pressed state is carried by ARIA as well as by the styling: a
          // control whose only state is a shade of blue is not a control
          // everyone can read.
          aria-pressed={entry.id === level}
          disabled={disabled}
          title={entry.hint}
          data-testid={`selection-level-${entry.id}`}
          onClick={() => onChange(entry.id)}
        >
          {entry.label}
        </button>
      ))}
    </div>
  );
}
