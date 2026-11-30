/**
 * Saved selections.
 *
 * Everything shown here is the backend's `NamedSelection` store. The panel holds
 * no selection of its own — no atom lists, no visibility flags — so what it
 * lists is exactly what a restraint mask, a proposal or the copilot would
 * resolve a name to. Clicking a row makes that selection the current one
 * (a replacing gesture, the same path as a click in the viewport).
 */

import { useState } from "react";

import type { NamedSelectionSummary } from "../lib/workspace";

interface Props {
  named: NamedSelectionSummary[];
  hasSelection: boolean;
  selectionLabel: string;
  onUse: (name: string) => void;
  onSave: (name: string) => void;
  onDelete: (name: string) => void;
  onRename: (oldName: string, newName: string) => void;
  error?: string;
}

export function SelectionsPanel({
  named, hasSelection, selectionLabel, onUse, onSave, onDelete, onRename, error,
}: Props) {
  const [editing, setEditing] = useState<string | null>(null);
  const [draft, setDraft] = useState("");
  const [newName, setNewName] = useState("");

  const finishRename = (entry: NamedSelectionSummary) => {
    const next = draft.trim();
    setEditing(null);
    if (next && next !== entry.name) onRename(entry.name, next);
  };

  const save = () => {
    const name = newName.trim() || `selection-${named.length + 1}`;
    onSave(name);
    setNewName("");
  };

  return (
    <section className="panel selections-panel" data-testid="selections-panel">
      <form className="selections-save" onSubmit={(e) => { e.preventDefault(); if (hasSelection) save(); }}>
        <input
          value={newName}
          onChange={(e) => setNewName(e.target.value)}
          placeholder={hasSelection ? `name for “${selectionLabel}”` : "select something to save it"}
          disabled={!hasSelection}
          aria-label="Name for the current selection"
        />
        <button type="submit" disabled={!hasSelection} data-testid="save-selection">Save</button>
      </form>

      {error && <p className="selections-error">{error}</p>}

      {named.length === 0 ? (
        <p className="muted">
          No saved selections. Select residues, name them and they stay here — and the copilot
          can recall them by name.
        </p>
      ) : (
        <ul className="selection-list">
          {named.map((entry) => (
            <li key={entry.name} className="selection-item">
              <span className="selection-color" style={{ background: entry.color }} aria-hidden="true" />
              {editing === entry.name ? (
                <input
                  className="selection-name-edit" autoFocus value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  onBlur={() => finishRename(entry)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                    if (e.key === "Escape") { setDraft(entry.name); setEditing(null); }
                  }}
                />
              ) : (
                <button
                  type="button" className="selection-use"
                  onClick={() => onUse(entry.name)}
                  onDoubleClick={() => { setEditing(entry.name); setDraft(entry.name); }}
                  title={entry.preview.join(", ") + (entry.residues > entry.preview.length ? "…" : "")
                    + "  ·  click to select, double-click to rename"}
                >
                  <strong>{entry.name}</strong>
                  <span className="muted mono">
                    {entry.residues} res · {entry.atoms} atoms
                  </span>
                </button>
              )}
              <button type="button" className="link" onClick={() => onDelete(entry.name)}
                      aria-label={`Delete ${entry.name}`}>delete</button>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
