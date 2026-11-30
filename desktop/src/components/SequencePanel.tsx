/**
 * The sequence track and the structure hierarchy.
 *
 * **A gap is drawn as a gap.** A chain with residues 1–40 and 78–120 is not an
 * 82-residue sequence, and rendering it as one continuous run hides the very
 * discontinuity the Inspector reports. Each observed segment is its own run and
 * the break between them carries how many residues are unaccounted for.
 *
 * **The track is virtualised.** A 2,000-residue chain is 2,000 DOM nodes if
 * rendered naively, and a solvated system has several of those. Only the
 * residues inside the scrolled window exist as elements; the rest are a spacer.
 */

import { useCallback, useMemo, useRef, useState } from "react";

import type { HierarchyNode, SequenceTrack } from "../lib/workspace";

/** Width of one residue cell, in pixels. Must match the CSS. */
const CELL = 15;
/** Rows rendered beyond the visible window, so scrolling does not flicker. */
const OVERSCAN = 40;

interface SequenceProps {
  tracks: SequenceTrack[];
  selectedResidues: Set<string>;
  onSelect: (residueId: string, additive: boolean) => void;
  onFocus: (residueId: string) => void;
}

export function SequencePanel({
  tracks, selectedResidues, onSelect, onFocus,
}: SequenceProps) {
  if (!tracks.length) return null;
  return (
    <section className="panel sequence" data-testid="sequence-panel">
      <h2>Sequence</h2>
      {tracks.map((track) => (
        <ChainTrack
          key={track.chain_index}
          track={track}
          selectedResidues={selectedResidues}
          onSelect={onSelect}
          onFocus={onFocus}
        />
      ))}
    </section>
  );
}

function ChainTrack({
  track, selectedResidues, onSelect, onFocus,
}: {
  track: SequenceTrack;
  selectedResidues: Set<string>;
  onSelect: (residueId: string, additive: boolean) => void;
  onFocus: (residueId: string) => void;
}) {
  const scroller = useRef<HTMLDivElement>(null);
  const [window_, setWindow] = useState({ start: 0, end: 200 });

  const gapAfter = useMemo(() => {
    const table = new Map<number, (typeof track.gaps)[number]>();
    for (const gap of track.gaps) table.set(gap.after_index, gap);
    return table;
  }, [track.gaps]);

  const onScroll = useCallback(() => {
    const element = scroller.current;
    if (!element) return;
    const first = Math.floor(element.scrollLeft / CELL);
    const visible = Math.ceil(element.clientWidth / CELL);
    setWindow({
      start: Math.max(0, first - OVERSCAN),
      end: Math.min(track.residues.length, first + visible + OVERSCAN),
    });
  }, [track.residues.length]);

  const slice = track.residues.slice(window_.start, window_.end);

  return (
    <div className="sequence-track" data-testid={`sequence-chain-${track.chain}`}>
      <div className="sequence-head">
        <strong>Chain {track.chain || "(unnamed)"}</strong>
        <span className="muted">
          {track.residues.length} residues
          {track.gaps.length > 0 && ` · ${track.gaps.length} gaps`}
          {track.components.length > 0 && ` · ${track.components.length} other components`}
        </span>
      </div>

      {track.residues.length > 0 && (
        <div className="sequence-scroller" ref={scroller} onScroll={onScroll}>
          <div
            className="sequence-row"
            style={{ width: track.residues.length * CELL }}
          >
            <div style={{ width: window_.start * CELL }} className="sequence-spacer" />
            {slice.map((residue, offset) => {
              const index = window_.start + offset;
              const gap = gapAfter.get(index);
              const selected = selectedResidues.has(residue.id);
              return (
                <span key={residue.id} className="sequence-cell-wrap">
                  <button
                    type="button"
                    className={
                      "sequence-cell" +
                      (selected ? " selected" : "") +
                      (residue.has_findings ? " flagged" : "") +
                      (residue.modified ? " modified" : "") +
                      (residue.truncated ? " truncated" : "")
                    }
                    data-testid={`seq-${residue.id}`}
                    title={
                      `${residue.name} ${residue.resseq}${residue.icode}` +
                      (residue.modified ? " — not a standard residue" : "") +
                      (residue.has_findings ? " — has findings" : "") +
                      (residue.truncated ? " — some atoms not drawn" : "")
                    }
                    onClick={(event) => onSelect(residue.id, event.ctrlKey || event.metaKey)}
                    onDoubleClick={() => onFocus(residue.id)}
                  >
                    {residue.letter || "·"}
                  </button>
                  {gap && (
                    <span
                      className="sequence-gap"
                      title={`${gap.from_resseq} → ${gap.to_resseq}: ${gap.label}`}
                      data-testid={`seq-gap-${gap.from_resseq}`}
                    >
                      {gap.missing > 0 ? `⋯${gap.missing}⋯` : "⋯"}
                    </span>
                  )}
                </span>
              );
            })}
          </div>
        </div>
      )}

      {track.components.length > 0 && (
        <div className="sequence-components">
          {track.components.slice(0, 60).map((component) => (
            <button
              key={component.id}
              type="button"
              className={
                "component-chip" +
                (selectedResidues.has(component.id) ? " selected" : "") +
                (component.has_findings ? " flagged" : "")
              }
              data-testid={`seq-component-${component.id}`}
              onClick={(event) => onSelect(component.id, event.ctrlKey || event.metaKey)}
              onDoubleClick={() => onFocus(component.id)}
              title={`${component.name} ${component.resseq} — ${component.role.replace(/_/g, " ")}`}
            >
              {component.name}
            </button>
          ))}
          {track.components.length > 60 && (
            <span className="muted">
              and {track.components.length - 60} more — use the hierarchy to reach them
            </span>
          )}
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------- hierarchy */

export function HierarchyPanel({
  tree, onSelect,
}: {
  tree: HierarchyNode | null;
  onSelect: (level: string, key: string) => void;
}) {
  if (!tree) return null;
  return (
    <section className="panel hierarchy" data-testid="hierarchy-panel">
      <h2>Structure</h2>
      <TreeNode node={tree} onSelect={onSelect} depth={0} />
    </section>
  );
}

function TreeNode({
  node, onSelect, depth,
}: {
  node: HierarchyNode;
  onSelect: (level: string, key: string) => void;
  depth: number;
}) {
  // Open to the level where the interesting things are, closed below it. A tree
  // that opens every residue of every chain is a wall of text; one that opens
  // nothing makes the user click four times to see a ligand.
  const [open, setOpen] = useState(depth < 2);
  const hasChildren = node.children.length > 0;

  return (
    <div className="tree-node" style={{ paddingLeft: depth * 10 }}>
      <div className="tree-row">
        {hasChildren ? (
          <button
            type="button"
            className="tree-toggle"
            aria-expanded={open}
            onClick={() => setOpen(!open)}
          >
            {open ? "▾" : "▸"}
          </button>
        ) : (
          <span className="tree-toggle-spacer" />
        )}
        <button
          type="button"
          className={"tree-label" + (node.has_findings ? " flagged" : "")}
          data-testid={`tree-${node.kind}-${node.selection_key || node.label}`}
          disabled={!node.selection_key}
          onClick={() => node.selection_key && onSelect(node.selection_level, node.selection_key)}
        >
          <span className={`tree-kind ${node.kind}`}>{node.label}</span>
          {node.detail && <span className="muted"> {node.detail}</span>}
        </button>
      </div>
      {open && hasChildren && (
        <div className="tree-children">
          {node.children.map((child, index) => (
            <TreeNode
              key={`${child.kind}-${child.selection_key || index}`}
              node={child}
              onSelect={onSelect}
              depth={depth + 1}
            />
          ))}
        </div>
      )}
      {open && node.collapsed && (
        <p className="muted tree-collapsed">
          {node.residue_count.toLocaleString()} entries — too many to list. Select
          the group above to reach all of them at once.
        </p>
      )}
    </div>
  );
}
