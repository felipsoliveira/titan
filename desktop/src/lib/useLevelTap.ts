/**
 * The Ctrl tap, on the shell's side of the iframe boundary.
 *
 * Keyboard events go to whichever document has focus. The renderer has its own
 * copy of this gesture for when the pointer is in the viewport; this one is for
 * when the user's focus is anywhere else in the shell. Both end at the same
 * command, so the level cannot differ between the two documents.
 *
 * **A tap, not a modifier.** `keydown` cannot tell `Ctrl` from the beginning of
 * `Ctrl+C`, so the press only opens a candidate; any other key, any pointer
 * press, any wheel and any loss of focus cancels it; and `keyup` acts only if
 * the candidate survived. Without that, every Ctrl shortcut in the application
 * would silently change what the next click selects — a failure that would
 * strike long after the key was released, and be blamed on the click.
 *
 * Auto-repeat is ignored outright, so holding the key neither cancels nor
 * toggles twice.
 */

import { useEffect, useRef } from "react";

export function useLevelTap(onTap: () => void, enabled = true): void {
  const candidate = useRef(false);
  const handler = useRef(onTap);
  handler.current = onTap;

  useEffect(() => {
    if (!enabled) return;

    const isTapKey = (event: KeyboardEvent) =>
      event.key === "Control" || event.key === "Meta";

    const cancel = () => { candidate.current = false; };

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.repeat) return;
      if (isTapKey(event)) { candidate.current = true; return; }
      cancel();
    };

    const onKeyUp = (event: KeyboardEvent) => {
      if (!isTapKey(event)) return;
      const tapped = candidate.current;
      candidate.current = false;
      if (tapped) handler.current();
    };

    // Capture, so a component that stops propagation on its own keys cannot
    // leave a candidate open and toggle the level on the next Ctrl release.
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("keyup", onKeyUp, true);
    for (const type of ["pointerdown", "pointerup", "wheel", "contextmenu"]) {
      window.addEventListener(type, cancel, true);
    }
    window.addEventListener("blur", cancel);

    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("keyup", onKeyUp, true);
      for (const type of ["pointerdown", "pointerup", "wheel", "contextmenu"]) {
        window.removeEventListener(type, cancel, true);
      }
      window.removeEventListener("blur", cancel);
    };
  }, [enabled]);
}
