/**
 * The first screen, when nothing is open.
 *
 * One job: get a structure on screen. The fetch bar is the largest thing here
 * and the one the eye lands on; opening a file or a project is the second
 * choice, recent work the third, and the pipeline sits underneath as the map of
 * what comes after.
 *
 * The figure on the right is Titan going around Saturn (see `MoonSystem`; the
 * sibling apps swap in a different moon). It is an emblem and is deliberately
 * *not* a molecule: drawing a plausible-looking
 * molecule here would put something on screen that reads as data and is not,
 * the one thing a scientific interface must never do to fill space.
 */

import type { ProjectView, StepId } from "../lib/protocol";
import { PipelineStrip } from "./PipelineStrip";
import { MoonSystem } from "./MoonSystem";

interface Props {
  fetchControl?: React.ReactNode;
  onOpenProject: () => void;
  onOpenStructure: () => void;
  onNewProject: () => void;
  recents: { name: string; root: string }[];
  onOpenRecent: (root: string) => void;
  outline: ProjectView | null;
  selected: StepId;
}

export function EmptyState({
  onOpenProject, onOpenStructure, onNewProject, recents, onOpenRecent,
  outline, selected, fetchControl,
}: Props) {
  return (
    <div className="home">
      <div className="home-grid" aria-hidden="true" />
      <div className="home-field">
        <MoonSystem />
      </div>

      <div className="home-main">
        <header className="home-brand">
          <img src="/titan-mark.png" alt="" aria-hidden="true" />
          <span>TITAN</span>
          <small>molecular systems studio</small>
        </header>

        <h1 className="home-title">Open a structure.</h1>
        <p className="home-lead">
          Fetch it from the PDB or open a file. Look at it in 3D and 2D first;
          nothing is prepared or parameterised until you say so.
        </p>

        {fetchControl}

        <div className="home-actions">
          <button className="home-action" onClick={onOpenStructure}>
            <strong>Open a file</strong><span>PDB or mmCIF on this computer</span>
          </button>
          <button className="home-action" onClick={onOpenProject}>
            <strong>Open a project</strong><span>Continue where a run stopped</span>
          </button>
          <button className="home-action" onClick={onNewProject}>
            <strong>New project</strong><span>Start empty, add a structure later</span>
          </button>
        </div>

        {recents.length > 0 && (
          <section className="home-recents" aria-label="Recent projects">
            <h2>Recent</h2>
            <ul>
              {recents.slice(0, 4).map((item) => (
                <li key={item.root}>
                  <button onClick={() => onOpenRecent(item.root)} title={item.root}>
                    <strong>{item.name}</strong>
                    <span>{item.root.replace(/^\/home\/[^/]+/, "~")}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
      </div>

      <div className="home-pipeline">
        <PipelineStrip
          project={outline}
          selected={selected}
          onSelect={() => {}}
          onRun={() => {}}
          onCancel={() => {}}
          inert
        />
      </div>
    </div>
  );
}
