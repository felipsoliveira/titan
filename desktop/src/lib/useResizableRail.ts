/**
 * A rail the user can resize, and that remembers where they put it.
 *
 * **Two things make a drag survive the viewport, and both are needed.**
 *
 * The viewport between the rails is an `<iframe>`, and an iframe consumes the
 * pointer: a `mousemove` over it is delivered to *its* document, not to this
 * one, so a naive drag dies one pixel after it starts. The usual answer is
 * `setPointerCapture`, and that was the first implementation here — it renders
 * correctly, the handle is exactly where it should be, and the drag still does
 * nothing, because this shell runs on WebKitGTK and cannot be relied on to
 * route captured pointer events back to the capturing element.
 *
 * So: plain mouse events, listened for on `window` for the duration of the
 * drag, plus `pointer-events: none` on the frame while `dragging` is set. The
 * frame being inert is what makes the window listener see the move at all;
 * together they work on any engine, and neither depends on Pointer Events
 * being complete.
 *
 * The width is written to `localStorage` on release rather than on every move —
 * a drag is sixty events a second and none of the intermediate values is a
 * decision. ADR 0022 asks for the splitter position to persist; this is that.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import type { KeyboardEvent, MouseEvent as ReactMouseEvent } from "react";

export interface RailOptions {
  /** Where it starts, before the user has ever dragged it. */
  initial: number;
  min: number;
  max: number;
  /**
   * Which side of the viewport the rail is on.
   *
   * A left rail grows as the pointer moves right; a right rail grows as it
   * moves left. Getting this backwards makes the handle run away from the
   * pointer, which reads as a broken control rather than an inverted one.
   */
  edge: "left" | "right";
}

export interface ResizableRail {
  width: number;
  dragging: boolean;
  /** Spread onto the handle element. */
  handleProps: {
    role: "separator";
    tabIndex: 0;
    "aria-orientation": "vertical";
    "aria-valuenow": number;
    "aria-valuemin": number;
    "aria-valuemax": number;
    onMouseDown: (event: ReactMouseEvent<HTMLElement>) => void;
    onDoubleClick: () => void;
    onKeyDown: (event: KeyboardEvent<HTMLElement>) => void;
  };
}

const clamp = (value: number, min: number, max: number) =>
  Math.min(max, Math.max(min, value));

function read(key: string, options: RailOptions): number {
  try {
    const stored = window.localStorage.getItem(key);
    if (stored === null) return options.initial;
    const value = Number(stored);
    // A stored width outside the current bounds is not honoured: the window may
    // be smaller than it was, and restoring a rail wider than the screen hides
    // the viewport entirely with no way back to it.
    return Number.isFinite(value)
      ? clamp(value, options.min, options.max)
      : options.initial;
  } catch {
    return options.initial;
  }
}

function write(key: string, value: number): void {
  try {
    window.localStorage.setItem(key, String(Math.round(value)));
  } catch {
    // Private mode, a full quota, a locked-down WebView. A rail that forgets
    // its width is a smaller problem than a shell that will not render.
  }
}

export function useResizableRail(
  storageKey: string,
  options: RailOptions,
): ResizableRail {
  const [width, setWidth] = useState(() => read(storageKey, options));
  const [dragging, setDragging] = useState(false);

  // The drag's own state lives in a ref, not in React state: the window
  // listeners are installed once per drag and must see the current values
  // without being torn down and rebuilt on every mouse move.
  const drag = useRef<{ startX: number; startWidth: number } | null>(null);
  const latest = useRef(width);
  latest.current = width;

  const commit = useCallback(
    (next: number) => clamp(next, options.min, options.max),
    [options.min, options.max],
  );

  const onMouseDown = useCallback(
    (event: ReactMouseEvent<HTMLElement>) => {
      // Left button only: a right-click on the handle belongs to the context
      // menu, and a middle-click drag would otherwise resize invisibly.
      if (event.button !== 0) return;
      event.preventDefault();
      drag.current = { startX: event.clientX, startWidth: latest.current };
      setDragging(true);
    },
    [],
  );

  useEffect(() => {
    if (!dragging) return;

    const onMove = (event: MouseEvent) => {
      const origin = drag.current;
      if (!origin) return;
      const travelled = event.clientX - origin.startX;
      const delta = options.edge === "left" ? travelled : -travelled;
      setWidth(commit(origin.startWidth + delta));
    };
    const onUp = () => {
      drag.current = null;
      setDragging(false);
      write(storageKey, latest.current);
    };

    // Capture phase, so a stray handler on an intermediate element cannot stop
    // the drag from being tracked or from ending.
    window.addEventListener("mousemove", onMove, true);
    window.addEventListener("mouseup", onUp, true);
    // A drag interrupted by the window losing focus — an alt-tab mid-resize —
    // must end, not leave the rail glued to the pointer on return.
    window.addEventListener("blur", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove, true);
      window.removeEventListener("mouseup", onUp, true);
      window.removeEventListener("blur", onUp);
    };
  }, [dragging, options.edge, commit, storageKey]);

  /** Double-click resets, because a rail dragged to nothing is hard to find. */
  const onDoubleClick = useCallback(() => {
    const next = commit(options.initial);
    setWidth(next);
    write(storageKey, next);
  }, [storageKey, commit, options.initial]);

  /**
   * The keyboard path. A separator that only a mouse can move is not reachable
   * for anyone driving the shell from the keyboard, and this is the one control
   * in the layout with no menu equivalent.
   */
  const onKeyDown = useCallback(
    (event: KeyboardEvent<HTMLElement>) => {
      const step = event.shiftKey ? 48 : 12;
      let next: number | null = null;
      if (event.key === "ArrowLeft") next = latest.current - step;
      else if (event.key === "ArrowRight") next = latest.current + step;
      else if (event.key === "Home") next = options.min;
      else if (event.key === "End") next = options.max;
      else if (event.key === "Enter") next = options.initial;
      if (next === null) return;
      event.preventDefault();
      const bounded = commit(next);
      setWidth(bounded);
      write(storageKey, bounded);
    },
    [options, storageKey, commit],
  );

  return {
    width,
    dragging,
    handleProps: {
      role: "separator",
      tabIndex: 0,
      "aria-orientation": "vertical",
      "aria-valuenow": Math.round(width),
      "aria-valuemin": options.min,
      "aria-valuemax": options.max,
      onMouseDown,
      onDoubleClick,
      onKeyDown,
    },
  };
}
