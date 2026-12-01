/**
 * The opening screen: the mark, the name, and an honest "starting".
 *
 * The splash itself is in `index.html` (`#boot-splash`), so it is on screen the moment the page is parsed rather than after
 * this bundle has loaded. It used to be drawn here, and the window showed a blank page (black, then white) for ~0.6 s first.
 * This component draws nothing: it listens for `titan:backend` and removes the element when the backend is ready, never
 * sooner than `MIN_VISIBLE_MS` after it first appeared (so it is not a flash), and at once if the backend fails so the
 * error is readable. No fade: a full-screen opacity transition cost ~60% of a core on the CPU-composited WebKitGTK, and the
 * screen underneath is already drawn.
 *
 * A signal sent before this component mounted is remembered (`last`), so a fast backend cannot leave the splash up forever.
 */

import { useEffect } from "react";

const MIN_VISIBLE_MS = 500;

export type BackendSignal = "ready" | "failed";

let last: BackendSignal | null = null;

export function announceBackend(signal: BackendSignal) {
  last = signal;
  window.dispatchEvent(new CustomEvent("titan:backend", { detail: signal }));
}

export function Splash() {
  useEffect(() => {
    const shownAt = performance.now();
    let timer = 0;
    const remove = () => document.getElementById("boot-splash")?.remove();
    const handle = (signal: BackendSignal) => {
      if (signal === "failed") { remove(); return; }
      const status = document.getElementById("boot-status");
      if (status) status.textContent = "Ready";
      timer = window.setTimeout(remove, Math.max(0, MIN_VISIBLE_MS - (performance.now() - shownAt)));
    };
    const onSignal = (event: Event) => handle((event as CustomEvent<BackendSignal>).detail);
    window.addEventListener("titan:backend", onSignal);
    if (last) handle(last);
    return () => {
      window.removeEventListener("titan:backend", onSignal);
      window.clearTimeout(timer);
    };
  }, []);

  return null;
}
