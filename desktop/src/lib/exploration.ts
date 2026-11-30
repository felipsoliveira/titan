import type { AnalysisResult } from './workspace';

/** Keep mutable backend selection and its reads together. New clicks invalidate
 * old UI commits immediately, but additive operations retain their order. */
export class SelectionQueue {
  private generation = 0;
  private tail: Promise<unknown> = Promise.resolve();
  invalidate() { this.generation += 1; }
  current() { const id = this.generation; return () => id === this.generation; }
  run<T>(work: (current: () => boolean) => Promise<T>): Promise<T> {
    this.invalidate();
    const current = this.current();
    const result = this.tail.then(() => work(current));
    this.tail = result.catch(() => undefined);
    return result;
  }
}

/** Whole-structure analyses are backend-cached; show only hits touching this
 * selection, preserving method, limitations and upstream truncation. */
export function localizeAnalysis(result: AnalysisResult, atoms: number[]): AnalysisResult {
  const selected = new Set(atoms);
  const hits = result.hits.filter(hit => hit.atom_indices.some(atom => selected.has(atom)));
  return {
    ...result, hits,
    segments: result.segments.filter(pair => pair.some(atom => selected.has(atom))),
    summary: `${hits.length} local matches touching the selection${result.truncated ? ' (source results truncated)' : ''}`,
    atom_indices: [...new Set(hits.flatMap(hit => hit.atom_indices))],
    residue_ids: [...new Set(hits.flatMap(hit => hit.residue_ids))],
  };
}

/** A UniProt accession, in the form UniProt publishes. A PDB code is four characters, so they never collide. */
const UNIPROT = /^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})$/i;

export interface FetchRequest {
  id: string;
  /** The biological assembly to fetch, or null for the deposited asymmetric unit. */
  assembly: number | null;
}

const MAX_ASSEMBLY = 999;

/** Parse only the supported commands; never interpret arbitrary command text.
 *
 *  - `1crn`, `fetch 1crn`, `open 1crn`: the PDB entry as deposited (asymmetric unit)
 *  - `1hho assembly 1`, `4hhb bio 2`: a biological assembly (what the molecule is in life)
 *  - `P69905`, `alphafold P69905`, `af P69905`: the AlphaFold DB model for a UniProt accession */
export function parseFetchRequest(text: string): FetchRequest {
  const words = text.trim().split(/\s+/).filter(Boolean);
  if (words.length && /^(fetch|open|alphafold|af)$/i.test(words[0])) words.shift();
  const id = words[0] ?? "";
  const rest = words.slice(1);
  const usage = 'Enter a four-character PDB ID, such as 1crn (add "assembly 1" for the biological assembly), or a UniProt accession, such as P69905 (AlphaFold model).';
  let assembly: number | null = null;
  if (rest.length) {
    if (!/^(assembly|bio|biounit)$/i.test(rest[0]) || rest.length > 2) throw new Error(usage);
    const n = rest.length === 2 ? rest[1] : "1";
    if (!/^[0-9]+$/.test(n) || Number(n) < 1 || Number(n) > MAX_ASSEMBLY)
      throw new Error(`The assembly number must be a whole number from 1 to ${MAX_ASSEMBLY}.`);
    assembly = Number(n);
  }
  if (/^[1-9][a-z0-9]{3}$/i.test(id)) return { id, assembly };
  if (UNIPROT.test(id)) {
    if (assembly !== null) throw new Error("A predicted model (AlphaFold) has no biological assembly: it is one chain per accession.");
    return { id: id.toUpperCase(), assembly: null };
  }
  throw new Error(usage);
}

/** The identifier alone (kept for callers that never fetch assemblies). */
export function parseFetchInput(text: string): string {
  return parseFetchRequest(text).id;
}

/**
 * A fetch failure, said so a person can act on it.
 *
 * The backend reports `backend error [StructureFetchError]: PDB identifier was not found at RCSB (HTTP 404)`.
 * That is accurate and useless: someone who typed the example they were shown (once `1abc`, which does not
 * exist) read it as "Fetch is broken". Say what happened to *their* code and what to try next.
 */
export function explainFetchError(raw: string, pdbId: string): string {
  const text = raw.replace(/^Error:\s*/, "").replace(/^backend error \[[^\]]*\]:\s*/, "").trim();
  const id = pdbId.toUpperCase();
  if (/not in the AlphaFold DB/i.test(text))
    return `${id} is not in the AlphaFold DB: UniProt has no predicted model for that accession. Check the code (for example P69905 is human haemoglobin alpha).`;
  if (/has no assembly \d+/i.test(text))
    return `${text.replace(/\s*\(HTTP 404\)/, "")}.`;
  if (/HTTP 404|not found at RCSB/i.test(text))
    return `${id} is not in the PDB: RCSB has no entry with that code. Check the four characters, or try 1crn, 1ubq or 4hhb.`;
  if (/exceeds \d+ byte limit/i.test(text))
    return `${id} is bigger than the 32 MB download limit (ribosomes, capsids and other huge assemblies). Try a smaller entry, or open a local file.`;
  if (/Cannot reach RCSB|connection was interrupted|interrupted before completion/i.test(text))
    return `Could not reach RCSB. Check the internet connection and press Fetch again. (${text})`;
  if (/timed out|deadline exceeded/i.test(text))
    return `RCSB took too long to answer (timed out). Try again in a moment.`;
  return text;
}
