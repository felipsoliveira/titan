/**
 * A small modal question with up to three answers.
 *
 * Used where an action would throw something away and the user should say so first ("Deseja salvar seu projeto?").
 * It is deliberately plain: a dark scrim, one card, buttons in the order Save / Don't save / Cancel. Escape and a click
 * on the scrim both mean Cancel, so the safe answer is always the easiest one to give; the primary button has focus
 * on open so Enter does the most useful non-destructive thing.
 */

import { useEffect, useRef } from "react";

export interface ConfirmChoice {
  label: string;
  onChoose: () => void;
  /** The suggested answer: filled button, and it takes focus. */
  primary?: boolean;
  /** Throws something away: drawn in the warning colour. */
  danger?: boolean;
}

interface Props {
  title: string;
  message: string;
  choices: ConfirmChoice[];
  /** Escape, a click outside, or the Cancel choice. */
  onCancel: () => void;
  busy?: boolean;
}

export function ConfirmDialog({ title, message, choices, onCancel, busy = false }: Props) {
  const primary = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    primary.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") { event.preventDefault(); onCancel(); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onCancel]);

  return (
    <div className="confirm-scrim" onMouseDown={(event) => { if (event.target === event.currentTarget && !busy) onCancel(); }}>
      <div className="confirm-card" role="dialog" aria-modal="true" aria-labelledby="confirm-title" aria-describedby="confirm-message"
           data-testid="confirm-dialog">
        <h2 id="confirm-title">{title}</h2>
        <p id="confirm-message">{message}</p>
        <div className="confirm-actions">
          {choices.map((choice) => (
            <button
              key={choice.label}
              type="button"
              ref={choice.primary ? primary : undefined}
              className={choice.primary ? "primary" : choice.danger ? "danger-outline" : undefined}
              disabled={busy}
              onClick={choice.onChoose}
            >
              {choice.label}
            </button>
          ))}
          <button type="button" disabled={busy} onClick={onCancel}>Cancelar</button>
        </div>
      </div>
    </div>
  );
}
