/**
 * The command line.
 *
 * ChimeraX's strongest idea is that everything is also a sentence: `select /A:10-15`, `color red :ASP`,
 * `show sticks ligand`. A sentence can be typed, pasted into a message, kept in a notebook and replayed —
 * which a sequence of clicks cannot. This is that, and it is a thin skin: the backend parses the text and
 * runs the same tools Knot uses, and the effects come back as they do for a Knot turn (`applyCopilotEffects`).
 *
 * Fetching (`1crn`, `open 1hho assembly 1`, `P69905`) is routed to the shell's own fetch, since opening a
 * structure is the shell's job. Everything else is the backend's.
 *
 * Up/Down walk the history, Tab completes a command word, `/` focuses the bar from anywhere that is not a
 * text field, Esc closes the answer.
 */
import { useCallback, useEffect, useId, useRef, useState } from "react";

export interface CommandResult {
  ok: boolean;
  lines: string[];
}

const VERBS: Record<string, string> = {
  select: "select <spec> · add <spec> · subtract <spec> · clear",
  show: "show cartoon | sticks | spheres | lines | ball | backbone [spec]",
  hide: "hide [sticks] <spec>",
  isolate: "isolate <spec>",
  color: "color <scheme | name | #hex> [spec]   (plddt, bfactor, chain, element, red…)",
  view: "view [spec]",
  focus: "focus <spec>",
  zoom: "zoom <spec>",
  label: "label [spec]",
  contacts: "contacts [spec]",
  hbonds: "hbonds [spec]",
  clashes: "clashes [spec]",
  undo: "undo · undo selection · undo view   (the last change, or say which kind)",
  clip: "clip <percent> · clip off   (cut the front of the structure away, like the mouse wheel)",
  slab: "slab <percent> · slab off",
  fog: "fog on | fog off",
  clear: "clear",
  open: "open <PDB id | UniProt accession> [assembly N]",
  fetch: "fetch <PDB id | UniProt accession> [assembly N]",
  help: "help [topic]",
};

const HISTORY_KEY = "titan.command.history";
const HISTORY_MAX = 60;

function loadHistory(): string[] {
  try {
    const raw = JSON.parse(window.localStorage.getItem(HISTORY_KEY) ?? "[]");
    return Array.isArray(raw) ? raw.filter((x) => typeof x === "string").slice(-HISTORY_MAX) : [];
  } catch { return []; }
}

export function CommandLine({ run, busy }: { run: (text: string) => Promise<CommandResult>; busy?: boolean }) {
  const id = useId();
  const input = useRef<HTMLInputElement>(null);
  const [value, setValue] = useState("");
  const [answer, setAnswer] = useState<CommandResult | null>(null);
  const [working, setWorking] = useState(false);
  const history = useRef<string[]>(loadHistory());
  const cursor = useRef(-1);

  // `/` from anywhere that is not a text field
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const typing = target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.isContentEditable);
      if (event.key === "/" && !typing && !event.ctrlKey && !event.metaKey && !event.altKey) {
        event.preventDefault();
        input.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const word = value.trimStart().split(/\s+/)[0]?.toLowerCase() ?? "";
  const hint = value.trim() && !value.trimStart().includes(" ") ? VERBS[word] : VERBS[word];
  const matches = word && !value.trimStart().includes(" ") ? Object.keys(VERBS).filter((v) => v.startsWith(word) && v !== word) : [];

  const submit = useCallback(async () => {
    const text = value.trim();
    if (!text || working) return;
    history.current = [...history.current.filter((h) => h !== text), text].slice(-HISTORY_MAX);
    try { window.localStorage.setItem(HISTORY_KEY, JSON.stringify(history.current)); } catch { /* history is a convenience */ }
    cursor.current = -1;
    setWorking(true);
    try {
      setAnswer(await run(text));
      setValue("");
    } catch (error) {
      setAnswer({ ok: false, lines: [error instanceof Error ? error.message : String(error)] });
    } finally { setWorking(false); }
  }, [run, value, working]);

  const onKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (event.key === "Enter") { event.preventDefault(); void submit(); return; }
    if (event.key === "Escape") { if (answer) setAnswer(null); else input.current?.blur(); return; }
    if (event.key === "Tab" && matches.length) {
      event.preventDefault();
      setValue(matches[0] + " ");
      return;
    }
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      const list = history.current;
      if (!list.length) return;
      event.preventDefault();
      const next = event.key === "ArrowUp"
        ? (cursor.current < 0 ? list.length - 1 : Math.max(0, cursor.current - 1))
        : (cursor.current < 0 ? -1 : cursor.current + 1);
      if (next >= list.length || next < 0) { cursor.current = -1; setValue(""); return; }
      cursor.current = next;
      setValue(list[next]);
    }
  };

  return (
    <form className="cmdline" data-testid="command-line" onSubmit={(e) => { e.preventDefault(); void submit(); }}>
      {answer && (
        <div className={"cmdline-answer" + (answer.ok ? "" : " bad")} role={answer.ok ? "status" : "alert"} data-testid="command-answer">
          {answer.lines.map((line, i) => <p key={i}>{line}</p>)}
          <button type="button" className="cmdline-close" onClick={() => setAnswer(null)} aria-label="Close">×</button>
        </div>
      )}
      <label htmlFor={id} className="cmdline-prompt" aria-hidden="true">›</label>
      <input
        id={id} ref={input} data-testid="command-input" value={value} spellCheck={false} autoComplete="off"
        placeholder="Type a command — select /A:10-15 · color plddt · show sticks ligand; view sel · clip 40 · help   (press / to focus)"
        disabled={busy} onChange={(e) => { setValue(e.target.value); if (answer) setAnswer(null); }} onKeyDown={onKeyDown}
        aria-label="Command line"
      />
      {hint && <span className="cmdline-hint">{hint}</span>}
      {matches.length > 1 && <span className="cmdline-hint muted">Tab: {matches.slice(0, 4).join(" · ")}</span>}
    </form>
  );
}
