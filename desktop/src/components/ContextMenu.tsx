/**
 * The right-click menu, generated from the backend's command catalogue.
 *
 * There is no list of menu items in this file. The items are whatever
 * `workspace.menu()` returned, grouped by the `group` field the backend set and
 * ordered by `GROUP_ORDER`. That is deliberate and it is the whole design: the
 * menu cannot offer an action the backend does not implement, because the menu
 * *is* the backend's catalogue.
 *
 * **Two levels, because one was 46 items long.** Measured on protein G:
 * right-clicking a single residue left 46 of the 55 commands *available* — not
 * greyed out, live — in one flat column of six headings. Nothing in the field
 * presents that. ChimeraX's context menu is about five entries and the rest of
 * the program lives in its menu bar, its toolbars and its command line; PyMOL
 * has as many actions as we do and reaches them through five buttons that each
 * open a submenu. So each group is a submenu now, and the catalogue names the
 * handful that stay on the first level with `promoted`.
 *
 * Unavailable items are still rendered, disabled, with their reason as the
 * tooltip and as visible text. Hiding them teaches the user the feature does
 * not exist; showing "partial charges are not known at Inspect; Parameterize
 * assigns them" teaches them what the program knows and when it will know more.
 * That was never the size problem — of those 46, only nine were disabled.
 */

import { useEffect, useLayoutEffect, useRef, useState } from "react";

import {
  GROUP_ORDER,
  type InspectCommand,
  type Menu,
} from "../lib/workspace";

interface Props {
  menu: Menu;
  /** Where the click happened, in viewport coordinates. */
  x: number;
  y: number;
  onRun: (command: InspectCommand) => void;
  onClose: () => void;
}

/** One command, as a row. Identical on the first level and inside a submenu. */
function Item({
  command, onRun, onClose,
}: {
  command: InspectCommand;
  onRun: (command: InspectCommand) => void;
  onClose: () => void;
}) {
  return (
    <button
      type="button"
      role="menuitem"
      className={
        "context-menu-item" +
        (command.availability.available ? "" : " unavailable") +
        (command.mutability === "workflow_proposal" ? " proposal" : "")
      }
      disabled={!command.availability.available}
      title={
        command.availability.available
          ? command.description || command.label
          : command.availability.reason
      }
      data-testid={`cmd-${command.command_id}`}
      onClick={() => {
        if (!command.availability.available) return;
        onRun(command);
        // An interactive command — a measurement — leaves the menu open
        // long enough to be dismissed by its own state change; anything
        // else is done and the menu goes.
        if (!command.interactive) onClose();
      }}
    >
      <span className="context-menu-label">
        {command.label}
        {command.interactive && <span className="chip">then click</span>}
      </span>
      {command.shortcut && (
        <span className="context-menu-shortcut">{command.shortcut}</span>
      )}
      {!command.availability.available && (
        <span className="context-menu-reason">
          {command.availability.reason}
        </span>
      )}
    </button>
  );
}

export function ContextMenu({ menu, x, y, onRun, onClose }: Props) {
  const node = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState({ left: x, top: y });
  /** True when a submenu opening to the right would leave the window. */
  const [flip, setFlip] = useState(false);
  /**
   * Which submenu is open, by group. One at a time.
   *
   * Opened on hover *and* on click, and closed only by opening another or by
   * leaving the menu — never on a timer. A submenu that closes while the
   * pointer travels toward it is the classic failure of this control, and
   * "open on hover, close only on another open" avoids it without needing to
   * track pointer velocity.
   */
  const [open, setOpen] = useState<string | null>(null);

  // Kept on screen. A menu opened near the right edge otherwise extends past
  // it and the Workflow group — the one that creates proposals — is the part
  // that goes off.
  useLayoutEffect(() => {
    const element = node.current;
    if (!element) return;
    const box = element.getBoundingClientRect();
    const left = Math.min(x, window.innerWidth - box.width - 8);
    const top = Math.min(y, window.innerHeight - box.height - 8);
    setPosition({ left: Math.max(8, left), top: Math.max(8, top) });
    // A submenu opens to the right of its row and is up to 330 px wide. Where
    // that would run past the window it opens to the left instead — decided
    // once here, from the parent's own box, rather than measured per panel.
    setFlip(Math.max(8, left) + box.width + 334 > window.innerWidth);
  }, [x, y, menu]);

  useEffect(() => {
    const dismiss = (event: MouseEvent) => {
      if (node.current && !node.current.contains(event.target as Node)) onClose();
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.stopPropagation();
        onClose();
      }
    };
    // `capture` so the menu closes before the canvas handler sees the click,
    // which otherwise cleared the selection the menu was about.
    window.addEventListener("mousedown", dismiss, true);
    window.addEventListener("keydown", escape, true);
    return () => {
      window.removeEventListener("mousedown", dismiss, true);
      window.removeEventListener("keydown", escape, true);
    };
  }, [onClose]);

  /* **This is a menu about a selection, so it offers what acts on one.**
   *
   * Every entry here arrived by right-clicking something, and a user reads
   * them all as acting on that thing. Two did not — "Reset view" returns the
   * camera and the visibility of the whole structure, and "Clear
   * representation override" returns every atom to the scene's representation
   * — so they are marked `scene` in the catalogue and live in the scene panel
   * instead. They still exist and still run; this decides where they are
   * offered.
   *
   * Filtered from the catalogue's own flag rather than from a list of ids
   * here, so the two answers cannot drift apart.
   */
  const offered = menu.commands.filter((command) => !command.scene);
  const promoted = offered.filter((command) => command.promoted);
  const groups = GROUP_ORDER.map(({ group, title }) => ({
    group,
    title,
    // A promoted command keeps its place inside its own group as well. It is
    // reachable in one movement *and* findable where its kind lives — a user
    // hunting the Representation submenu for "Show sticks" must not conclude
    // the program has lost it.
    commands: offered.filter((command) => command.group === group),
  })).filter((entry) => entry.commands.length > 0);

  return (
    <div
      ref={node}
      className={"context-menu" + (flip ? " flip-submenus" : "")}
      style={{ left: position.left, top: position.top }}
      role="menu"
      data-testid="context-menu"
      aria-label={menu.header}
      onMouseLeave={() => setOpen(null)}
    >
      <header className="context-menu-header">
        <strong>{menu.header}</strong>
        <span className="muted">{menu.subtitle}</span>
      </header>

      {promoted.length > 0 && (
        <section className="context-menu-group context-menu-promoted">
          {promoted.map((command) => (
            <Item
              key={command.command_id}
              command={command}
              onRun={onRun}
              onClose={onClose}
            />
          ))}
        </section>
      )}

      <section className="context-menu-group">
        {groups.map((entry) => {
          const live = entry.commands.filter((c) => c.availability.available).length;
          return (
            <div
              key={entry.group}
              className={
                "context-menu-submenu" + (open === entry.group ? " open" : "")
              }
              onMouseEnter={() => setOpen(entry.group)}
            >
              <button
                type="button"
                role="menuitem"
                aria-haspopup="menu"
                aria-expanded={open === entry.group}
                className="context-menu-item context-menu-parent"
                data-testid={`group-${entry.group}`}
                onClick={() => setOpen(open === entry.group ? null : entry.group)}
              >
                <span className="context-menu-label">{entry.title}</span>
                {/* The count is the honest label for a submenu: it says how
                    much is behind the arrow before you commit to opening it. */}
                <span className="context-menu-count">{live}</span>
                <span className="context-menu-arrow" aria-hidden="true">›</span>
              </button>
              {open === entry.group && (
                <div className="context-menu-panel" role="menu">
                  {entry.commands.map((command) => (
                    <Item
                      key={command.command_id}
                      command={command}
                      onRun={onRun}
                      onClose={onClose}
                    />
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </section>
    </div>
  );
}
