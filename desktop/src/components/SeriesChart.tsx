/**
 * One trajectory measurement, drawn: RMSD / Rg / distance against the frame, RMSF against the atom.
 *
 * It draws what the backend computed and invents nothing: the axis limits are the data's, the dashed line is the mean the
 * backend reported, and the line under the title is the definition it was computed under (what was fitted, what was
 * measured). A frame-axis point is a place in the trajectory, so a click on the chart goes there.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import type { SeriesResult } from "../lib/copilot";

interface Props {
  series: SeriesResult;
  onClose: () => void;
  /** Go to a trajectory frame. Absent when no trajectory is open in the player. */
  onSeek?: (frame: number) => void;
}

const H = 118;
const PAD = { left: 46, right: 10, top: 8, bottom: 18 };

const nice = (value: number) => (Math.abs(value) >= 100 ? value.toFixed(0) : value.toFixed(2));

export function SeriesChart({ series, onClose, onSeek }: Props) {
  const [hover, setHover] = useState<number | null>(null);
  // Drawn at the pixel width of its column, so the labels are never stretched.
  const holder = useRef<HTMLElement | null>(null);
  const [W, setW] = useState(900);
  useEffect(() => {
    const node = holder.current;
    if (!node) return;
    const watch = new ResizeObserver(() => setW(Math.max(240, Math.round(node.clientWidth - 24))));
    watch.observe(node);
    return () => watch.disconnect();
  }, []);
  const { values } = series;
  const { low, high } = useMemo(() => {
    const lo = Math.min(...values, 0);                 // rooted at zero: these are all magnitudes
    const hi = Math.max(...values);
    return { low: lo, high: hi > lo ? hi : lo + 1 };
  }, [values]);

  const x = (i: number) => PAD.left + (values.length > 1 ? (i / (values.length - 1)) * (W - PAD.left - PAD.right) : 0);
  const y = (v: number) => PAD.top + (1 - (v - low) / (high - low)) * (H - PAD.top - PAD.bottom);
  const path = values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");

  const where = (i: number) => {
    if (series.x_axis === "atom") return series.labels[i] ?? `atom ${i + 1}`;
    const frame = series.frames[i];
    const time = series.times[i];
    return time ? `frame ${frame + 1} · ${time}` : `frame ${frame + 1}`;
  };

  const locate = (event: React.MouseEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    const fraction = ((event.clientX - box.left) - PAD.left) / (W - PAD.left - PAD.right);
    return Math.max(0, Math.min(values.length - 1, Math.round(fraction * (values.length - 1))));
  };

  return (
    <section className="series" aria-label={series.title} data-testid="series-chart" ref={holder}>
      <header>
        <b>{series.title}</b>
        <span className="series-def" title={series.method}>
          {series.fit || "no fitting"} · mean {nice(series.mean)} {series.unit} · max {nice(series.maximum)} {series.unit}
        </span>
        <span className="series-hover" aria-live="polite">
          {hover !== null && values[hover] !== undefined ? `${where(hover)}: ${nice(values[hover])} ${series.unit}` : ""}
        </span>
        <button type="button" onClick={onClose} aria-label="Close chart" title="Close chart">×</button>
      </header>
      <svg width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img"
           onMouseMove={(e) => setHover(locate(e))} onMouseLeave={() => setHover(null)}
           onClick={(e) => { if (onSeek && series.x_axis === "frame") onSeek(series.frames[locate(e)]); }}
           style={{ cursor: onSeek && series.x_axis === "frame" ? "pointer" : "default" }}>
        <line className="axis" x1={PAD.left} x2={W - PAD.right} y1={y(low)} y2={y(low)} />
        <line className="mean" x1={PAD.left} x2={W - PAD.right} y1={y(series.mean)} y2={y(series.mean)} />
        <path className="line" d={path} fill="none" />
        {hover !== null && values[hover] !== undefined && (
          <circle cx={x(hover)} cy={y(values[hover])} r="4" className="dot" />
        )}
        <text x={PAD.left - 6} y={y(high) + 4} textAnchor="end">{nice(high)}</text>
        <text x={PAD.left - 6} y={y(low) + 4} textAnchor="end">{nice(low)}</text>
        <text x={PAD.left} y={H - 3}>{series.x_axis === "atom" ? "first atom" : `frame ${series.frames[0] + 1}`}</text>
        <text x={W - PAD.right} y={H - 3} textAnchor="end">
          {series.x_axis === "atom" ? "last atom" : `frame ${series.frames[series.frames.length - 1] + 1}`}
        </text>
      </svg>
    </section>
  );
}
