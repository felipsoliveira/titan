/**
 * The capability bar: what you can *do* to the structure on screen.
 *
 * Distinct from the pipeline, which is what the *project* is doing. The
 * pipeline is a sequence with states and artifacts — Inspect, Prepare,
 * Parameterize — and it belongs down the side because a user reads it once and
 * then works. This is the set of tools, and it belongs across the top because a
 * user reaches for it constantly.
 *
 * **A tool this build cannot perform is shown disabled with the reason.** That
 * is the same rule the context menu follows and it exists for the same reason:
 * hiding "Build structure" teaches a user the program cannot do it and always
 * will not, while showing it greyed with "Build is not part of this release —
 * Inspect is read-only about structure" tells them what the program is. What is
 * forbidden is a control that looks live and does nothing.
 */

import type { ReactNode } from "react";

export type ToolId =
  | "sequence"
  | "hierarchy"
  | "representation"
  | "labels"
  | "measure"
  | "analysis"
  | "depiction"
  | "propose"
  | "align"
  | "edit"
  | "build"
  | "surface";

export interface Tool {
  id: ToolId;
  label: string;
  hint: string;
  /** Absent means the tool is live. Present means disabled, and says why. */
  unavailable?: string;
  /** True when the tool is a panel that is currently open. */
  active?: boolean;
  icon: ReactNode;
}

function Icon({ d }: { d: string }) {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.5"
         strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d={d} />
    </svg>
  );
}

/**
 * The catalogue of tools, and the honest state of each.
 *
 * `unavailable` is written from what this build actually implements. Every
 * string here names a real boundary — read-only, or a step that is not in this
 * release — rather than "coming soon", which tells a user nothing about whether
 * to wait or to use another program.
 */
export function tools(state: {
  hasStructure: boolean;
  sequenceOpen: boolean;
  hierarchyOpen: boolean;
  labelsOn: boolean;
  hasSelection: boolean;
  measuring: boolean;
  depictionOpen: boolean;
  surfaceOn: boolean;
  /** Why the surface cannot be drawn on this GPU, when it cannot. */
  surfaceReason?: string;
}): Tool[] {
  const noStructure = state.hasStructure ? undefined : "no structure is open";
  const noSelection = state.hasSelection
    ? undefined
    : "select an atom, residue or component first";

  return [
    {
      id: "sequence", label: "Sequence", active: state.sequenceOpen,
      hint: "The observed sequence of each chain, with its gaps",
      unavailable: noStructure,
      icon: <Icon d="M3 6h14M3 10h9M3 14h14" />,
    },
    {
      id: "hierarchy", label: "Hierarchy", active: state.hierarchyOpen,
      hint: "Models, chains, polymers, segments, residues and components",
      unavailable: noStructure,
      icon: <Icon d="M4 4h5v5H4zM11 11h5v5h-5zM6.5 9v4.5H11" />,
    },
    {
      id: "representation", label: "Representation",
      hint: "Lines, sticks, ball-and-stick, spheres, backbone, cartoon",
      unavailable: noStructure,
      icon: <Icon d="M6 6.5a2 2 0 100-.1zM14 13.5a2 2 0 100-.1zM7.6 8l4.8 4" />,
    },
    {
      id: "labels", label: "Labels", active: state.labelsOn,
      hint: "Atom names on the selected residue or component",
      unavailable: noStructure,
      icon: <Icon d="M4 15V7l4 6 4-6v8M14 9v6M14 6v.6" />,
    },
    {
      id: "measure", label: "Measure", active: state.measuring,
      hint: "Distance, angle, dihedral and centroid separation",
      unavailable: noStructure ?? noSelection,
      icon: <Icon d="M3 13l10-10 4 4-10 10zM6 8l1.5 1.5M9 5l1.5 1.5" />,
    },
    {
      id: "analysis", label: "Analyse",
      hint: "Contacts, hydrogen bonds, clashes, coordination, environment",
      unavailable: noStructure,
      icon: <Icon d="M9 3a6 6 0 100 12A6 6 0 009 3zM13.5 13.5L17 17" />,
    },
    {
      id: "depiction", label: "2D structure", active: state.depictionOpen,
      hint: "The chemical drawing of the selected residue or component",
      unavailable: noStructure ?? noSelection,
      icon: <Icon d="M10 3l6 3.5v7L10 17l-6-3.5v-7zM10 3v14M4 6.5l6 3.5 6-3.5" />,
    },
    {
      id: "propose", label: "Propose change",
      hint: "Record what should change, for Prepare to review and apply",
      unavailable: noStructure ?? noSelection,
      icon: <Icon d="M4 16l1-4 8-8 3 3-8 8zM11.5 5.5l3 3" />,
    },

    // Below: real capabilities of the product that this step does not have.
    // Present and disabled, each naming its actual boundary. `surface` is no
    // longer among them — it is drawn in screen space and costs the same for
    // any structure, so there is nothing left to refuse.
    {
      id: "align", label: "Align",
      hint: "Superpose two structures",
      unavailable:
        "alignment needs a second structure to superpose onto; Inspect works " +
        "on one structure at a time",
      icon: <Icon d="M3 7h6M3 13h6M11 4l6 6-6 6" />,
    },
    {
      id: "edit", label: "Edit atom",
      hint: "Change a coordinate, an element or a bond",
      unavailable:
        "Inspect is read-only about structure. Use Propose change to record " +
        "what should be different — Prepare reviews and applies it.",
      icon: <Icon d="M4 16l1-4 8-8 3 3-8 8zM3 3l1.5 1.5" />,
    },
    {
      id: "build", label: "Build structure",
      hint: "Construct a system from components",
      unavailable: "Build is not part of this release",
      icon: <Icon d="M10 3l6 3.5v7L10 17l-6-3.5v-7z" />,
    },
    {
      // **Only the structure gates this button.** It opens the appearance
      // panel, which also carries tube thickness and the reset — none of which
      // depend on the surface. Disabling it on `surfaceReason` meant that on a
      // GPU without float render targets the user could not reach thickness at
      // all, and could not read *why* the surface was refused, because the
      // explanation is inside the panel the disabled button opens.
      id: "surface", label: "Scene", active: state.surfaceOn,
      hint:
        "Surface, tube thickness and the view reset. The surface is drawn in " +
        "screen space — no mesh, and its memory does not grow with the structure",
      unavailable: noStructure,
      icon: <Icon d="M10 3a7 7 0 100 14 7 7 0 000-14zM3.5 8.5c4 2 9 2 13 0" />,
    },
  ];
}

/** What the tools are for. Order within a group is the order they were declared in. */
const GROUPS: { name: string; ids: ToolId[] }[] = [
  { name: "View", ids: ["sequence", "hierarchy", "representation", "labels", "surface"] },
  { name: "Analyse", ids: ["measure", "analysis", "depiction"] },
  { name: "Edit", ids: ["propose", "align", "edit", "build"] },
];

export function ToolBar({
  items, onSelect, children,
}: {
  items: Tool[];
  onSelect: (id: ToolId) => void;
  /** Anything that is not a tool, pushed to the far end. */
  children?: ReactNode;
}) {
  const byId = new Map(items.map((tool) => [tool.id, tool]));
  const placed = new Set(GROUPS.flatMap((group) => group.ids));
  const groups = [
    ...GROUPS.map((group) => ({ name: group.name, tools: group.ids.map((id) => byId.get(id)).filter(Boolean) as Tool[] })),
    // a tool nobody grouped is still shown, not dropped
    { name: "More", tools: items.filter((tool) => !placed.has(tool.id)) },
  ].filter((group) => group.tools.length);
  return (
    <nav className="toolbar" aria-label="Tools" data-testid="toolbar">
      {groups.map((group) => (
        <div className="tool-group" role="group" aria-label={group.name} key={group.name}>
          <div className="tool-group-tools">
            {group.tools.map((tool) => (
              <button
                key={tool.id}
                type="button"
                className={
                  "tool" + (tool.active ? " active" : "") +
                  (tool.unavailable ? " unavailable" : "")
                }
                data-testid={`tool-${tool.id}`}
                disabled={Boolean(tool.unavailable)}
                aria-pressed={tool.active ? true : undefined}
                title={tool.unavailable ? tool.unavailable : tool.hint}
                onClick={() => !tool.unavailable && onSelect(tool.id)}
              >
                <span className="tool-icon">{tool.icon}</span>
                <span className="tool-label">{tool.label}</span>
              </button>
            ))}
          </div>
        </div>
      ))}
      {children}
    </nav>
  );
}
