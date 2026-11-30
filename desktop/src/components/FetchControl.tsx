import { useEffect, useId, useRef, useState } from "react";
import { explainFetchError, parseFetchRequest } from "../lib/exploration";

/** Real, well-known entries. Chips run the same fetch a typed code does. */
export const EXAMPLES: { id: string; name: string }[] = [
  { id: "1crn", name: "crambin" },
  { id: "1ubq", name: "ubiquitin" },
  { id: "4hhb", name: "haemoglobin" },
  { id: "6lu7", name: "SARS-CoV-2 Mpro" },
  { id: "P69905", name: "haemoglobin α · AlphaFold" },
];

export function FetchControl({ onFetch, disabled = false, variant = "bar" }: {
  onFetch: (pdbId: string, assembly?: number | null) => Promise<void>; disabled?: boolean; variant?: "bar" | "hero";
}) {
  const id = useId();
  const [value, setValue] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const inFlight = useRef(false);
  const input = useRef<HTMLInputElement>(null);
  // The home screen's Titan asks for the cursor here.
  useEffect(() => {
    const focus = () => input.current?.focus();
    window.addEventListener("titan:focus-fetch", focus);
    return () => window.removeEventListener("titan:focus-fetch", focus);
  }, []);
  const run = async (raw: string) => {
    if (inFlight.current || disabled) return;
    setError("");
    let tried = raw.trim();
    try {
      const request = parseFetchRequest(raw);
      tried = request.id;
      inFlight.current = true; setBusy(true);
      await onFetch(request.id, request.assembly);
    } catch (error) { setError(explainFetchError(error instanceof Error ? error.message : String(error), tried)); }
    finally { inFlight.current = false; setBusy(false); }
  };
  return <form className={`fetch-control${variant === "hero" ? " fetch-hero" : ""}`} data-testid="fetch-form" onSubmit={event => {
    event.preventDefault();
    void run(value);
  }}>
    <div className="fetch-row">
      <label htmlFor={id}>ID</label>
      <input id={id} ref={input} data-testid="fetch-input" value={value} title="A PDB code (1crn; add: assembly 1) or a UniProt accession (P69905, AlphaFold model) · Enter to open"
        onChange={event => setValue(event.target.value)} placeholder="1crn · P69905"
        autoComplete="off" spellCheck={false} disabled={busy || disabled}
        aria-invalid={!!error} aria-describedby={`${id}-status`} />
      <button type="submit" data-testid="fetch-submit" disabled={busy || disabled || !value.trim()}>
        {busy ? "Fetching…" : "Fetch"}
      </button>
    </div>
    {variant === "hero" && (
      <div className="fetch-examples">
        <span>Try</span>
        {EXAMPLES.map(example => (
          <button key={example.id} type="button" disabled={busy || disabled}
            onClick={() => { setValue(example.id); void run(example.id); }}>
            <b>{example.id}</b> {example.name}
          </button>
        ))}
      </div>
    )}
    <span id={`${id}-status`} role={error ? "alert" : "status"}
      className={error ? "fetch-error" : "fetch-status" + (variant === "bar" && !busy ? " sr-only" : "")}>
      {error || (busy ? "Downloading the structure and opening it…" : "PDB code (1crn) or UniProt accession (P69905 → AlphaFold model) · Enter to open")}
      {error && variant === "bar" && (
        <span className="fetch-suggest">
          {EXAMPLES.slice(0, 3).map(example => (
            <button key={example.id} type="button" onClick={() => { setValue(example.id); void run(example.id); }}>
              <b>{example.id}</b> {example.name}
            </button>
          ))}
        </span>
      )}
    </span>
  </form>;
}
