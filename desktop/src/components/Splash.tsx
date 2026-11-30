/**
 * The opening screen: the mark, the name, and an honest "starting".
 *
 * It lives outside `App` and listens for one event, `titan:backend`, so it can
 * outlast the boot branch and fade *over* the first real screen instead of
 * cutting to it. It reports nothing it does not know: the bar is indeterminate
 * because the backend does not say how far along it is, and it is never held
 * open past the backend being ready by more than the minimum that lets the
 * mark be seen (`MIN_VISIBLE_MS`). If the backend fails it gets out of the way
 * so the error is readable.
 *
 * `prefers-reduced-motion` removes the animations (see styles.css); the
 * timers still run, so it still goes away.
 */

import { useEffect, useRef, useState } from "react";

const MIN_VISIBLE_MS = 1200;
const FADE_MS = 650;

export type BackendSignal = "ready" | "failed";

export function announceBackend(signal: BackendSignal) {
  window.dispatchEvent(new CustomEvent("titan:backend", { detail: signal }));
}

export function Splash() {
  const [phase, setPhase] = useState<"showing" | "leaving" | "gone">("showing");
  const shownAt = useRef(performance.now());
  const timers = useRef<number[]>([]);

  useEffect(() => {
    const leave = () => {
      setPhase("leaving");
      timers.current.push(window.setTimeout(() => setPhase("gone"), FADE_MS));
    };
    const onSignal = (event: Event) => {
      const signal = (event as CustomEvent<BackendSignal>).detail;
      if (signal === "failed") { setPhase("gone"); return; }
      const wait = Math.max(0, MIN_VISIBLE_MS - (performance.now() - shownAt.current));
      timers.current.push(window.setTimeout(leave, wait));
    };
    window.addEventListener("titan:backend", onSignal);
    return () => {
      window.removeEventListener("titan:backend", onSignal);
      timers.current.forEach((t) => window.clearTimeout(t));
    };
  }, []);

  if (phase === "gone") return null;
  return (
    <div className={`splash${phase === "leaving" ? " leaving" : ""}`} role="status"
         aria-live="polite" aria-label="Starting TITAN" data-testid="splash">
      <div className="splash-glow" aria-hidden="true" />
      <div className="splash-core">
        <img className="splash-mark" src="/titan-mark.png" alt="" aria-hidden="true" />
        <h1 className="splash-name">TITAN</h1>
        <p className="splash-tag">Molecular systems studio</p>
        <div className="splash-bar" aria-hidden="true"><span /></div>
        <p className="splash-status">Starting the scientific backend…</p>
      </div>
    </div>
  );
}
