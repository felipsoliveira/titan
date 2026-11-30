/**
 * The grab handle between a rail and the viewport.
 *
 * Four pixels wide and eight pixels of hit area on either side, because a
 * splitter you have to aim at is a splitter people stop using. The visible line
 * stays thin; only the target grows.
 */

import type { ResizableRail } from "../lib/useResizableRail";

export function Splitter({
  rail, label, testId,
}: {
  rail: ResizableRail;
  label: string;
  testId: string;
}) {
  return (
    <div
      {...rail.handleProps}
      className={"splitter" + (rail.dragging ? " dragging" : "")}
      aria-label={label}
      data-testid={testId}
      title={`${label} — drag to resize, double-click to reset`}
    >
      <span className="splitter-grip" aria-hidden="true" />
    </div>
  );
}
