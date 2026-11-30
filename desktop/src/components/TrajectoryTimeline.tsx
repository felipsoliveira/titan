/**
 * The transport, along the bottom.
 *
 * Frame index and physical time both come from the manifest the backend wrote.
 * Speed changes the rate of presentation and nothing else: no frame is skipped,
 * resampled or interpolated, and the time beside the slider is the time the
 * integrator wrote.
 *
 * There is no timer here. The frame advances in the renderer's animation loop
 * and this component is told; a React interval would be a second clock.
 */

import { SPEEDS, type TrajectoryManifest } from "../lib/science";

interface Props {
  manifest: TrajectoryManifest;
  frame: number;
  playing: boolean;
  speed: number;
  onSeek: (frame: number) => void;
  onPlay: (playing: boolean) => void;
  onSpeed: (speed: number) => void;
}

export function TrajectoryTimeline({
  manifest, frame, playing, speed, onSeek, onPlay, onSpeed,
}: Props) {
  const time = manifest.times[frame] || "—";
  return (
    <section className="timeline transport-row" aria-label="Trajectory playback">
      <button className="play" data-testid="play-pause" onClick={() => onPlay(!playing)}
              aria-label={playing ? "Pause" : "Play"}>
        {playing ? "❚❚" : "▶"}
      </button>
      <button className="step-btn" onClick={() => onSeek(Math.max(0, frame - 1))}
              aria-label="Previous frame">◀</button>
      <button className="step-btn"
              onClick={() => onSeek(Math.min(manifest.frame_count - 1, frame + 1))}
              aria-label="Next frame">▶</button>

      <input
        type="range" min={0} max={Math.max(0, manifest.frame_count - 1)}
        value={frame} step={1}
        data-testid="frame-slider"
        onChange={(event) => onSeek(Number(event.target.value))}
        aria-label="Frame"
      />

      <div className="speeds">
        {SPEEDS.map((value) => (
          <button
            key={value}
            className={`speed${speed === value ? " active" : ""}`}
            data-testid={`speed-${value}`}
            onClick={() => onSpeed(value)}
          >
            {value}×
          </button>
        ))}
      </div>

      <div className="clock">
        <b>{time}</b>
        <span>frame {frame + 1} / {manifest.frame_count}</span>
      </div>
    </section>
  );
}
