/**
 * Knot (the copilot), from the shell's side.
 *
 * Same rule as `backend.ts` and `workspace.ts`: nothing is decided here. The
 * language model, its key, its tools and its memory all live in the Python
 * sidecar; this file sends text in and receives a finished turn out. A turn
 * carries `ui` — the selection, analysis overlay and viewer commands the tools
 * actually produced — and the shell applies exactly those. It never parses the
 * model's prose to work out what to draw.
 *
 * The API key crosses once, in `configure`, and is not stored by the shell
 * (no `localStorage`, no state beyond the input that is cleared on connect).
 */

import { invoke } from "@tauri-apps/api/core";

import type { AnalysisResult, Selection } from "./workspace";

async function call<T>(method: string, params: Record<string, unknown> = {}): Promise<T> {
  return (await invoke("backend_call", { method, params })) as T;
}

export type ToolStatus =
  | "success" | "partial" | "failed" | "unsupported" | "needs_disambiguation" | "dispatched" | "cancelled" | string;

/** What the backend says while a turn is running (event `copilot.progress`). */
export type CopilotProgress =
  | { kind: "thinking" }
  | { kind: "step_start"; tool: string; arguments: Record<string, unknown> }
  | { kind: "step_end"; tool: string; status: ToolStatus; summary: string };

export interface CopilotStep {
  tool: string;
  arguments: Record<string, unknown>;
  status: ToolStatus;
  summary: string;
}

export interface ViewerAction {
  command_id: string;
  parameters: Record<string, unknown>;
  atoms: number[];
}

/** One trajectory measurement, complete, for the chart. The model only ever sees its first values. */
export interface SeriesResult {
  metric: "rmsd" | "rmsf" | "rg" | "distance" | "hbonds";
  title: string;
  unit: string;
  method: string;
  /** What the frames were fitted on, or "" when they were not fitted. */
  fit: string;
  values: number[];
  mean: number;
  maximum: number;
  x_axis: "frame" | "atom";
  frames: number[];
  times: string[];
  labels: string[];
}

/** One tool's effect on the interface, in the order the tools ran. */
export interface CopilotEffect {
  tool: string;
  selection?: Selection;
  analysis?: AnalysisResult;
  series?: SeriesResult;
  viewer_actions?: ViewerAction[];
  /** A tool saved or changed a named selection; the list must be re-read. */
  named_changed?: boolean;
}

export interface CopilotTurn {
  text: string;
  steps: CopilotStep[];
  ui: CopilotEffect[];
  usage: { input: number; output: number };
  error: string;
  /** "" | "max_steps" | "cancelled" */
  stopped: string;
  revision: number;
}

export interface CopilotStatus {
  configured: boolean;
  provider: string | null;
  model: string | null;
  tools: string[];
  messages: number;
  /** The key is in the system keychain at the user's request (never the key itself). */
  remembered?: boolean;
  /** A system keychain exists on this computer, so "remember" can work. */
  keychain?: boolean;
  /** Present when remembering was asked for and could not be done. */
  remember_note?: string;
}

export interface MemoryEntry {
  id: number;
  kind: string;
  text: string;
  tags: string[];
  protein: string;
  created: number;
}

export interface CopilotConfig {
  provider: "openai" | "anthropic";
  model: string;
  base_url: string;
  api_key: string;
  /** Keep the key in the system keychain. Off unless the user asks for it. */
  remember?: boolean;
}

export interface LoginState {
  login_id: string;
  state: "pending" | "connected" | "failed" | "expired" | "cancelled";
  error: string;
  url: string;
  status?: CopilotStatus;
}

export interface ChatGPTAccountStatus {
  signed_in: boolean;
  email: string;
  plan_usage_enabled: boolean;
  expires_in: number;
  needs_sign_in: boolean;
}

export type KeyPage = "openrouter" | "openai_keys" | "anthropic_keys";

export const copilot = {
  /** One-click sign-in (OpenRouter). The key is issued to the backend, never to this code. */
  login: (model: string, provider: "openrouter" | "chatgpt" = "openrouter") =>
    call<LoginState>("copilot.login", { provider, model }),
  /** The saved ChatGPT account: tokens never cross to this side, only whether it is usable. */
  chatgptStatus: () => call<{ account: ChatGPTAccountStatus }>("copilot.chatgpt"),
  chatgptUse: (model = "") =>
    call<{ model: string; status: CopilotStatus }>("copilot.chatgpt", { action: "use", model }),
  chatgptSignOut: () =>
    call<{ revoked: boolean; status: CopilotStatus }>("copilot.chatgpt", { action: "signout" }),
  loginStatus: (loginId: string, cancel = false) =>
    call<LoginState>("copilot.login_status", { login_id: loginId, cancel }),
  /** Open one of a fixed list of pages (where to create a key) in the system browser. */
  openLink: (which: KeyPage) => call<{ opened: string }>("copilot.open_link", { which }),
  status: () => call<CopilotStatus>("copilot.status"),
  configure: (config: CopilotConfig) => call<CopilotStatus>("copilot.configure", { ...config }),
  reset: () => call<CopilotStatus>("copilot.reset"),
  /** Ask the running turn to stop at its next step. The model call in flight finishes first. */
  cancel: () => call<{ cancelling: boolean }>("copilot.cancel"),
  /** Forget the model and the conversation. */
  disconnect: () => call<CopilotStatus>("copilot.disconnect"),
  chat: (text: string) =>
    call<{ turn: CopilotTurn; status: CopilotStatus }>("copilot.chat", { text }),
  memory: () =>
    call<{ protein: string; entries: MemoryEntry[]; proteins_seen: { key: string; label: string }[] }>(
      "copilot.memory",
    ),
  forget: (id: number) => call<{ forgotten: boolean }>("copilot.memory", { forget: id }),
};

/**
 * A provider's raw error, said in a way a person can act on.
 *
 * The raw text is kept (it is what you paste into a bug report) and shown under
 * a closed "detalhes"; what the person reads first is what to do.
 */
export function explainError(raw: string): { title: string; hint: string } {
  const text = raw.toLowerCase();
  if (/\b(401|403)\b|unauthori[sz]ed|invalid.*(key|token)|incorrect api key|authentication/.test(text))
    return { title: "O modelo recusou a credencial", hint: "A chave ou o login não foi aceito. Abra Modelo e conta e conecte de novo." };
  if (/\b429\b|rate.?limit|quota|too many requests|insufficient/.test(text))
    return { title: "Limite de uso atingido", hint: "A conta ou a chave chegou no limite. Espere um pouco, troque de modelo ou confira o saldo." };
  if (/\b404\b|model.*(not found|does not exist|unknown)|no such model/.test(text))
    return { title: "Esse modelo não existe nessa conta", hint: "Confira o nome do modelo em Modelo e conta." };
  if (/timed? ?out|timeout|connection|refused|unreachable|network|dns|resolve/.test(text))
    return { title: "Sem conexão com o modelo", hint: "Não consegui falar com o servidor. Confira a internet (ou o servidor local) e tente de novo." };
  if (/\b5\d\d\b|overloaded|server error|bad gateway/.test(text))
    return { title: "O provedor está com problema", hint: "O erro veio do lado do provedor. Tente de novo em instantes." };
  return { title: "Algo deu errado", hint: "Tente de novo. Se repetir, os detalhes abaixo ajudam a entender." };
}
