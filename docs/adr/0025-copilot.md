# ADR 0025 — The copilot: a model that acts through typed tools

## Decision

A language model can drive TITAN, and it can do so only through a registry of
typed tools in the Python sidecar (`backend/src/titan/copilot/`). The
model, the API key, the tools and the memory all live behind the sidecar; the
desktop shell sends text in and applies the effects a finished turn returns.

## Why this shape

- **One mechanism.** Tools call the same `WorkspaceService` entry points a click
  does (`select`, `analyse`, `set_selection`). A sentence and a click cannot
  diverge, and the backend's selection is the single source of truth.
- **No path from model text to a side effect except a declared tool.** Arguments
  are validated against the tool's JSON Schema before the handler runs and
  unknown fields are refused. There is no shell, `eval`, file or network tool.
- **`success` is earned.** Selection tools read the selection back and compare it
  with what was requested. Viewport-only commands return `dispatched`, because
  the backend cannot see pixels, and the model is told to say so.
- **Ambiguity is a result.** Chains that reuse numbers, insertion codes and
  alternate locations return `needs_disambiguation` with candidates; nothing is
  selected or measured until the reference is unique.
- **Provider-agnostic.** `llm.py` is the entire seam: OpenAI-compatible
  (OpenAI, OpenRouter, Ollama, LM Studio, vLLM…) and Anthropic, via `urllib`.
  The key lives in memory in the adapter and is excluded from status, audit
  log and error text.
- **Memory has two kinds of entry.** *Observations* are written by code when a
  tool returns (a measurement); *notes/cases/preferences* are claims. Both are
  keyed by a hash of the chain sequences, so the same protein opened from
  another path is the same protein. Search is SQLite FTS5; no embeddings.
- **The turn is answered from a task** so the sidecar keeps serving the
  interface while the model thinks. Tools still run on the sidecar's event loop
  (except read-only heavy ones), so they never race a click.

## Water coordination

`analysis_water_coordination` counts water oxygens within a stated radius of the
selection, for the static structure or per frame over the loaded trajectory
(minimum image applied for periodic boxes). It refuses when the scene omits
solvent at its level of detail, when the open scene is not the one the
trajectory was exported from, and when topology and trajectory disagree on atom
count.

## Not done

- Literature/RAG (Camada B of the master prompt). The copilot says it has none.
- `expected_revision` conflict detection; a revision counter is returned.
- Undo for viewport-side changes (colour/representation); only selection undoes.
- Key persistence (OS keychain); the key is entered per session.
- Trajectory analyses other than water coordination (RMSD, RMSF, H-bond series).
- Validation against the real OpenAI/Anthropic APIs: the adapters are tested
  against local HTTP servers that mimic the documented wire format.
