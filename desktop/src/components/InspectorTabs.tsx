/**
 * The inspector rail: one identity card, then one panel at a time.
 *
 * **What it replaces.** The rail stacked up to thirteen panels in a single
 * scrolling column, and five of them rendered unconditionally whether or not
 * they had anything in them. Atom and Residue were both always present — the
 * selection level only reordered them, it never chose — so clicking one residue
 * produced two headed sections describing the same click. The 2D drawing sat in
 * eighth position, below the fold on any ordinary window, which is why it read
 * as "not appearing" even with its tool switched on.
 *
 * **The shape.** A compact header that always says what is selected, and a tab
 * strip for everything else, so exactly one body scrolls. Mol* does this
 * (Structure / Components / Measurements) and so does ChimeraX with its docked
 * panels. The header is not a tab: what you selected is the one fact you need
 * while reading any of the others.
 *
 * **A tab that has nothing is shown disabled, not hidden**, for the reason the
 * context menu shows unavailable commands: a tab that vanishes teaches the user
 * the feature does not exist. The count beside each label is what says whether
 * opening it is worth the movement.
 */

import { useEffect, useMemo } from "react";

import type {
  AnalysisResult,
  AtomPanel,
  ChainPanel,
  ComponentPanel,
  Depiction,
  HierarchyNode,
  InteractiveFinding,
  MeasurementValue,
  ResiduePanel,
  SequenceTrack,
} from "../lib/workspace";

export type InspectorTab =
  | "about" | "depiction" | "measure" | "findings" | "sequence" | "hierarchy" | "selections" | "run";

interface Props {
  selectionLevel: string;
  atom: AtomPanel | null;
  residue: ResiduePanel | null;
  component: ComponentPanel | null;
  chain: ChainPanel | null;
  depiction: Depiction | null;
  measurements: MeasurementValue[];
  analysis: AnalysisResult | null;
  findings: InteractiveFinding[];
  sequence: SequenceTrack[];
  hierarchy: HierarchyNode | null;
  /** Rendered inside the About tab: the atom/residue/component/chain panels. */
  about: React.ReactNode;
  depictionBody: React.ReactNode;
  measureBody: React.ReactNode;
  findingsBody: React.ReactNode;
  sequenceBody: React.ReactNode;
  hierarchyBody: React.ReactNode;
  selectionsBody: React.ReactNode;
  savedCount: number;
  /** The run record (tools, contract, artifacts) and its diagnostics: reference material, one tab, not a tail. */
  runBody: React.ReactNode;
  runCount: number;
  /**
   * The open tab belongs to the shell, not to this component: the toolbar's Sequence, Tree and 2D tools
   * open their tab, and a button that only toggled a flag nobody read would be live and do nothing.
   */
  active: InspectorTab;
  onActive: (tab: InspectorTab) => void;
}

/**
 * One collapsible section of a tab. `<details>` so it costs nothing and keeps its state without code.
 *
 * Reason it exists: the Explore tab used to print every inspector the structure had an answer for, one under
 * the other (about 3,500 px for a single residue). Now the section that matches what you selected is open
 * and the rest are one line each, with a note that says whether opening them is worth it.
 */
export function Fold({
  title, note, open = false, children, testId,
}: {
  title: string; note?: string; open?: boolean; children: React.ReactNode; testId?: string;
}) {
  return (
    <details className="fold" open={open} data-testid={testId}>
      <summary>
        <span>{title}</span>
        {note && <span className="fold-note">{note}</span>}
      </summary>
      {children}
    </details>
  );
}

/**
 * The identity card: what is selected, in one line of chips.
 *
 * Reads the residue panel at Residue level and the atom panel otherwise —
 * *chooses*, rather than rendering both and reordering them. The level is
 * visible in the toolbar, and a header that contradicts it is worse than one
 * that shows less.
 */
function Identity({
  selectionLevel, atom, residue,
}: {
  selectionLevel: string;
  atom: AtomPanel | null;
  residue: ResiduePanel | null;
}) {
  const preferResidue = selectionLevel === "residue" && residue;
  if (!atom && !residue) {
    return (
      <header className="inspector-identity empty" data-testid="inspector-identity">
        <strong>Nothing selected</strong>
        <span className="muted">Click a residue to see 2D chemistry and nearby contacts</span>
      </header>
    );
  }
  if (preferResidue && residue) {
    return (
      <header className="inspector-identity" data-testid="inspector-identity">
        <div className="inspector-identity-title">
          <strong>{residue.label}</strong>
          <span className="chip">residue</span>
        </div>
        <span className="muted">
          {residue.atom_count} atoms · chain {residue.chain || "—"} · resseq{" "}
          {residue.resseq}
        </span>
        <span className="muted">{residue.role.replace(/_/g, " ")}</span>
      </header>
    );
  }
  if (!atom) return null;
  return (
    <header className="inspector-identity" data-testid="inspector-identity">
      <div className="inspector-identity-title">
        <strong>{atom.name} · {atom.residue_label}</strong>
        <span className="chip">atom</span>
      </div>
      <span className="muted">
        {atom.element} · chain {atom.chain || "—"}
      </span>
      {/* Both indices, in the header rather than four sections down.
          They are the reading that says whether a click named the atom the
          user pointed at: the scene index is what the viewport produced and
          moves with the detail tier, the topology index is the file's own
          ordering. When they disagree with what the viewport tagged, the
          scene route dropped the file's index — which is the standing bug
          behind "the panel shows a different residue". */}
      <span className="muted mono">
        scene {atom.scene_index} · topology {atom.topology_index}
      </span>
    </header>
  );
}

export function InspectorTabs(props: Props) {
  const {
    selectionLevel, atom, residue, depiction, measurements, analysis,
    findings, sequence, hierarchy,
  } = props;

  // What each tab has in it. `null` means "no count worth showing"; a number is
  // rendered beside the label, and zero disables the tab.
  const counts = useMemo((): Record<InspectorTab, number | null> => ({
    about: atom || residue || props.component || props.chain ? null : 0,
    depiction: depiction ? null : 0,
    measure: measurements.length + (analysis ? 1 : 0),
    findings: findings.length,
    sequence: sequence.length,
    hierarchy: hierarchy ? null : 0,
    // never disabled: this is where a selection is saved *from*
    selections: props.savedCount > 0 ? props.savedCount : null,
    // never disabled: the record of what ran is always worth being able to open
    run: props.runCount > 0 ? props.runCount : null,
  }), [
    atom, residue, props.component, props.chain, depiction, measurements,
    analysis, findings, sequence, hierarchy, props.savedCount, props.runCount,
  ]);

  const TABS: { id: InspectorTab; label: string }[] = [
    { id: "about", label: "Explore" },
    { id: "depiction", label: "2D" },
    { id: "measure", label: "Measure" },
    { id: "findings", label: "Findings" },
    { id: "sequence", label: "Sequence" },
    { id: "hierarchy", label: "Tree" },
    { id: "selections", label: "Saved" },
    { id: "run", label: "Run" },
  ];

  const enabled = (id: InspectorTab) => counts[id] !== 0;
  const { active, onActive: setActive } = props;

  /* **The tab follows the content when the one you are on empties.**
   *
   * Clearing a measurement while the Measure tab is open otherwise leaves you
   * staring at a disabled tab's empty body with no indication that anything
   * happened. It does *not* steal focus the other way: a tab gaining content
   * never pulls you off the one you are reading. */
  useEffect(() => {
    if (!enabled(active)) setActive("about");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [counts, active]);

  const body = {
    about: props.about,
    depiction: props.depictionBody,
    measure: props.measureBody,
    findings: props.findingsBody,
    sequence: props.sequenceBody,
    hierarchy: props.hierarchyBody,
    selections: props.selectionsBody,
    run: props.runBody,
  }[active];

  return (
    <div className="inspector-tabs" data-testid="inspector-tabs">
      <Identity selectionLevel={selectionLevel} atom={atom} residue={residue} />

      <div className="inspector-tabstrip" role="tablist">
        {TABS.map((tab) => (
          <button
            key={tab.id}
            type="button"
            role="tab"
            aria-selected={active === tab.id}
            disabled={!enabled(tab.id)}
            className={"inspector-tab" + (active === tab.id ? " active" : "")}
            data-testid={`tab-${tab.id}`}
            onClick={() => setActive(tab.id)}
          >
            {tab.label}
            {typeof counts[tab.id] === "number" && counts[tab.id]! > 0 && (
              <span className="inspector-tab-count">{counts[tab.id]}</span>
            )}
          </button>
        ))}
      </div>

      <div className="inspector-tabbody" role="tabpanel" data-testid={`tabbody-${active}`}>
        {body}
      </div>
    </div>
  );
}
