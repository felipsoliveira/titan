/**
 * The backend's own output, verbatim.
 *
 * Collapsed by default and never parsed. A traceback that reached stderr is
 * something the user should be able to read, not something the shell should
 * summarise.
 */

import { useEffect, useRef, useState } from "react";

export function LogDrawer({ lines }: { lines: string[] }) {
  const [open, setOpen] = useState(false);
  const end = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (open) end.current?.scrollIntoView({ block: "end" });
  }, [lines, open]);

  return (
    <section className={`logs${open ? " open" : ""}`} aria-label="Backend log">
      <button
        className="logs-toggle"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
      >
        Backend log <span className="count">{lines.length}</span>
      </button>
      {open && (
        <div className="logs-body" role="log">
          {lines.length === 0 ? (
            <p className="muted">Nothing yet.</p>
          ) : (
            lines.map((line, index) => <div key={index} className="log-line">{line}</div>)
          )}
          <div ref={end} />
        </div>
      )}
    </section>
  );
}
