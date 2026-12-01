/**
 * The home screen's figure: one moon going around its planet, as a small 3D
 * scene rendered in Blender (`desktop/art/render_system.py`) and shown as two
 * WebP images on the page itself, with no backdrop.
 *
 * The planet is one still. The moon is a sprite sheet of one full turn of Titan
 * (48 frames, body and haze both rotating), played by changing a background
 * offset a few times a second while the sprite itself is carried round its orbit
 * by `transform`. The sibling apps use the same figure with another moon: re-render
 * with the script and change `MOON`. It is an emblem, not data: nothing here
 * depends on a structure or claims anything about one.
 *
 * It is cheap by construction. Nothing but the moon is ever repainted; it moves
 * at the display's frame rate, and `prefers-reduced-motion` stops
 * it. The moon passes behind the planet on the far side of its orbit and in front
 * on the near side; the orbit ellipse is the planet's equatorial plane seen from
 * the render's camera, so the two agree (`ELEVATION` / `ROLL` in the script).
 */

import { useCallback, useEffect, useRef } from "react";

const MOON = {
  name: "Titan",
  /** Seconds per revolution. */
  period: 24,
  /** The disc's diameter, as a percentage of the figure's width. */
  size: 8.5,
  /** The sprite shows this many disc diameters, so its haze is not clipped. */
  sprite: 2.6,
  /** Seconds for one turn on its own axis, at the resting orbital speed. */
  spin: 4,
};

const TAU = Math.PI * 2;
const REST = TAU / MOON.period;     // resting orbital speed, rad/s
const MAX_SPEED = 30;               // a fling is clamped to this, rad/s (almost five orbits a second)
const FLING_GAIN = 1.8;             // the moon leaves the hand faster than the hand was going
const FLIP_ABOVE = 0.3;             // a release slower than this keeps the current direction, rad/s
const RELAX = 6.5;                  // seconds for a fling to settle back to the resting speed (long: it keeps coasting)
const SPIN_CAP = 8;                 // Titan's own turning saturates at this multiple of the resting rate, or the 48 frames strobe

/** The sprite sheet: one full turn, row by row (`TITAN_FRAMES` / `TITAN_COLUMNS` in the script). */
const FRAMES = 48;
const COLUMNS = 8;
const ROWS = FRAMES / COLUMNS;

/** The orbit plane: must match `ELEVATION` and `ROLL` in the render script. */
const TILT = -17;       // degrees, in the picture plane
const FLATTEN = 0.27;   // minor / major axis = sin(elevation)
const ORBIT = 0.44;     // moon's orbit semi-major axis, as a fraction of the width

const reduced = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

/** Tick marks around the orbit, like the bezel of a dial. */
const TICKS = Array.from({ length: 72 }, (_, i) => i * 5);

function Orbit() {
  const orbit = ORBIT * 100;
  return (
    <svg className="mx-layer mx-orbit" viewBox="-50 -50 100 100" aria-hidden="true" focusable="false">
      <g transform={`rotate(${TILT}) scale(1 ${FLATTEN})`}>
        <circle r={orbit} fill="none" stroke="#162033" strokeOpacity=".4" strokeWidth=".4" strokeDasharray="1.5 1.7" />
        {TICKS.map((a) => {
          const long = a % 30 === 0, c = Math.cos((a * Math.PI) / 180), s = Math.sin((a * Math.PI) / 180);
          const r0 = orbit + 1.8, r1 = r0 + (long ? 2.2 : 1.0);
          return <path key={a} d={`M${(c * r0).toFixed(2)} ${(s * r0).toFixed(2)}L${(c * r1).toFixed(2)} ${(s * r1).toFixed(2)}`}
            stroke="#162033" strokeOpacity={long ? ".4" : ".18"} strokeWidth={long ? ".42" : ".3"} />;
        })}
      </g>
    </svg>
  );
}

export function MoonSystem() {
  const moon = useRef<HTMLButtonElement>(null);
  const stage = useRef<HTMLDivElement>(null);
  const side = useRef("");
  const frame = useRef(-1);

  // Everything the loop needs lives in refs: a drag at 60 fps must not re-render React.
  const sim = useRef({
    theta: TAU * 0.12,    // where the moon is on its orbit
    omega: REST,          // how fast it is going now (signed, rad/s)
    dir: 1,               // which way it settles to; a drag the other way flips it
    spin: 0,              // Titan's own rotation, radians
    dragging: false,
  });
  const drag = useRef({ moved: 0, startX: 0, startY: 0, lastTheta: 0, lastTime: 0, velocity: 0, suppressClick: false });

  // The moon is moved with `transform` only. Its size and the stage's width are measured when they change
  // (ResizeObserver), never inside the loop: reading `clientWidth` right after writing a style forces a
  // synchronous layout on every frame, which on the CPU-composited WebKitGTK was most of the cost at 60 fps.
  const metrics = useRef({ width: 0, half: 0 });
  const measure = useCallback(() => {
    const el = moon.current, box = stage.current;
    if (!el || !box) return;
    metrics.current = { width: box.clientWidth, half: el.offsetWidth / 2 };
  }, []);

  const paint = useCallback(() => {
    const el = moon.current;
    if (!el) return;
    const { theta, spin } = sim.current;
    const { width: w, half } = metrics.current;
    if (!w) return;
    const x = ORBIT * Math.cos(theta);
    const y = ORBIT * FLATTEN * Math.sin(theta);
    const phi = (TILT * Math.PI) / 180;
    const px = w / 2 + (x * Math.cos(phi) - y * Math.sin(phi)) * w;
    const py = w / 2 + (x * Math.sin(phi) + y * Math.cos(phi)) * w;
    el.style.transform = `translate3d(${(px - half).toFixed(1)}px, ${(py - half).toFixed(1)}px, 0)`;
    // Titan turning on its axis: pick the sheet frame, and only write when it changes.
    const f = ((Math.floor((spin / TAU) * FRAMES) % FRAMES) + FRAMES) % FRAMES;
    if (f !== frame.current) {
      frame.current = f;
      const sprite = el.firstElementChild as HTMLElement;
      sprite.style.backgroundPosition = `${((f % COLUMNS) / (COLUMNS - 1)) * 100}% ${(Math.floor(f / COLUMNS) / (ROWS - 1)) * 100}%`;
    }
    const now = Math.sin(theta) > 0 ? "front" : "back";
    if (now !== side.current) {                       // only touch the DOM when the moon changes sides
      side.current = now;
      el.style.zIndex = now === "front" ? "4" : "1";
      el.dataset.side = now;
    }
    // The stage clips its paint (see `.mx-stage`), so near its left/right edge the hover label opens inward.
    const edge = px < w * 0.3 ? "left" : px > w * 0.7 ? "right" : "";
    if (edge !== el.dataset.edge) {
      if (edge) el.dataset.edge = edge; else delete el.dataset.edge;
    }
  }, []);

  useEffect(() => {
    const calm = reduced();
    let raf = 0;
    let last = performance.now();
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      const s = sim.current;
      const dt = Math.min(0.1, (now - last) / 1000);
      // No frame-rate cap: with the stage's paint contained a 60 fps moon costs ~8.7% of a core in the real
      // WebKitGTK (12 fps: 8%, uncontained 60 fps: 40%). The loop follows the display and stops when the window is hidden.
      if (document.hidden) return;
      if (calm && !s.dragging) { last = now; return; }
      last = now;
      if (!s.dragging) {
        const target = s.dir * REST;                      // it never stops: orbiting and turning, always
        s.omega += (target - s.omega) * (1 - Math.exp(-dt / RELAX));
        s.theta += s.omega * dt;
        s.spin += SPIN_CAP * Math.tanh(s.omega / REST / SPIN_CAP) * (TAU / MOON.spin) * dt;   // it turns faster, and backwards, with the orbit — up to a point
      }
      paint();
    };
    raf = requestAnimationFrame(loop);
    const resume = () => { last = performance.now(); };
    document.addEventListener("visibilitychange", resume);
    window.addEventListener("focus", resume);
    const ro = new ResizeObserver(() => { measure(); paint(); });
    measure();
    if (stage.current) ro.observe(stage.current);
    return () => {
      cancelAnimationFrame(raf); ro.disconnect();
      document.removeEventListener("visibilitychange", resume); window.removeEventListener("focus", resume);
    };
  }, [paint, measure]);

  /** The orbit angle that puts the moon under the pointer (inverse of `paint`). */
  const angleAt = (clientX: number, clientY: number) => {
    const box = stage.current!.getBoundingClientRect();
    const dx = clientX - (box.left + box.width / 2), dy = clientY - (box.top + box.height / 2);
    const phi = (TILT * Math.PI) / 180;
    const u = dx * Math.cos(phi) + dy * Math.sin(phi);          // undo the tilt
    const v = -dx * Math.sin(phi) + dy * Math.cos(phi);
    return Math.atan2(v / FLATTEN, u);                           // undo the flattening
  };

  const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));

  const onPointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    const s = sim.current, d = drag.current;
    s.dragging = true;
    d.moved = 0; d.suppressClick = false; d.velocity = 0;
    d.lastTheta = angleAt(e.clientX, e.clientY); d.lastTime = performance.now();
    d.startX = e.clientX; d.startY = e.clientY;
    e.currentTarget.dataset.grab = "1";
  };

  const onPointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    const s = sim.current, d = drag.current;
    if (!s.dragging) return;
    d.moved = Math.max(d.moved, Math.hypot(e.clientX - d.startX, e.clientY - d.startY));
    if (d.moved < 5) return;                                    // still a click
    const now = performance.now();
    const theta = angleAt(e.clientX, e.clientY);
    const delta = wrap(theta - d.lastTheta);
    const dt = Math.max(0.008, (now - d.lastTime) / 1000);
    d.velocity = 0.6 * d.velocity + 0.4 * (delta / dt);          // smoothed angular velocity of the hand
    s.theta += delta;
    s.spin += (delta / REST) * (TAU / MOON.spin);               // it turns as it is dragged, at the same ratio as when coasting
    d.lastTheta = theta; d.lastTime = now;
    d.suppressClick = true;
    paint();
  };

  const onPointerUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    const s = sim.current, d = drag.current;
    if (!s.dragging) return;
    s.dragging = false;
    e.currentTarget.releasePointerCapture?.(e.pointerId);
    delete e.currentTarget.dataset.grab;
    if (!d.suppressClick) return;                                // it was a click; onClick handles it
    // A hand that stopped before letting go does not fling.
    const v = performance.now() - d.lastTime > 120 ? 0 : d.velocity;
    if (reduced()) { s.omega = 0; return; }
    s.omega = Math.max(-MAX_SPEED, Math.min(MAX_SPEED, v * FLING_GAIN));
    if (Math.abs(v) > FLIP_ABOVE) s.dir = v > 0 ? 1 : -1;       // dragged the other way: it now goes that way
  };

  return (
    <figure className="mx">
      <div className="mx-stage" ref={stage} style={{ ["--moon-box" as string]: `${MOON.size * MOON.sprite}%` }}>
        <Orbit />
        <img className="mx-layer mx-planet" src="/art/saturn.webp" alt="" aria-hidden="true" decoding="async" draggable={false} />
        <button type="button" ref={moon} className="mx-moon" aria-label={`${MOON.name} — drag to spin, click to start`}
          onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={onPointerUp} onPointerCancel={onPointerUp}
          onClick={() => {
            if (drag.current.suppressClick) { drag.current.suppressClick = false; return; }   // that was a drag, not a click
            window.dispatchEvent(new CustomEvent("titan:focus-fetch"));
          }}>
          <span className="mx-spin" aria-hidden="true" />
          <span className="mx-label" aria-hidden="true">{MOON.name} · drag me, or type a PDB code</span>
        </button>
      </div>
      <figcaption>
        <strong>{MOON.name}</strong>
        <span>molecular systems studio</span>
      </figcaption>
    </figure>
  );
}
