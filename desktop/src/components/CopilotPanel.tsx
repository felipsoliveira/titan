/**
 * Knot, the assistant drawer.
 *
 * What it shows is what the backend reported, not what the model said it did:
 * every tool call appears under the answer with the status the tool returned,
 * and the effects (selection, overlay, viewer commands) are applied from the
 * turn's `ui`, which the tools produced. A step that is `needs_disambiguation`
 * or `failed` is shown as such however confident the prose around it sounds.
 *
 * While a turn runs, the backend streams `copilot.progress` events and this
 * panel shows them as they arrive (thinking, each tool starting and ending), with
 * a Stop button. Stopping takes effect at the next step: a model call already in
 * flight finishes first, and the panel says so.
 *
 * Open, it docks: the app makes room on the right (`html.copilot-open`) rather
 * than floating over the inspector, so a selection Knot makes is visible next to
 * the answer that announced it. Its width is the user's to drag.
 *
 * The API key is typed here, sent once and cleared. It is not persisted by the
 * shell.
 */

import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { onBackendEvent } from "../lib/backend";
import {
  copilot,
  explainError,
  type ChatGPTAccountStatus,
  type CopilotConfig,
  type CopilotEffect,
  type CopilotProgress,
  type CopilotStatus,
  type CopilotStep,
  type LoginState,
  type MemoryEntry,
} from "../lib/copilot";
import { renderMarkdown } from "../lib/markdown";
import { useResizableRail } from "../lib/useResizableRail";
import { KnotMark } from "./KnotMark";

interface Message {
  role: "user" | "assistant";
  text: string;
  steps?: CopilotStep[];
  error?: string;
  note?: string;
}

/** A step as it is happening: `running` until the tool reports. */
interface LiveStep { tool: string; status: string; summary: string }
interface Live { thinking: boolean; steps: LiveStep[] }

const TOOL_LABELS: Record<string, string> = {
  scene_get_state: "Lendo o estado da cena",
  structure_find_residues: "Procurando resíduos",
  structure_get_sequence: "Lendo a sequência",
  selection_select_residues: "Selecionando resíduos",
  selection_select_component: "Selecionando componente",
  selection_select_near: "Selecionando vizinhança",
  selection_clear: "Limpando seleção",
  selection_undo: "Desfazendo seleção",
  selection_get: "Lendo a seleção",
  selection_save_named: "Salvando seleção",
  selection_use_named: "Recuperando seleção salva",
  analysis_run: "Rodando análise",
  analysis_water_coordination: "Contando águas",
  trajectory_metric: "Medindo a trajetória",
  command_script: "Rodando uma sequência de comandos",
  undo_last: "Desfazendo a última alteração",
  measurement_distance: "Medindo distância",
  viewer_apply: "Alterando a visualização",
  memory_remember: "Guardando na memória",
  memory_recall: "Consultando a memória",
};

const STATUS_WORDS: Record<string, string> = {
  success: "feito",
  partial: "parcial",
  dispatched: "enviado ao viewer",
  needs_disambiguation: "precisa de você",
  failed: "falhou",
  unsupported: "indisponível",
  cancelled: "não rodou",
};

const SUGGESTIONS = [
  "Quais cadeias e ligantes tem nessa estrutura?",
  "Seleciona os resíduos 10 a 15 da cadeia A",
  "Quantas águas coordenam o Mg a 2,7 Å?",
  "Salva a seleção atual como sítio ativo",
  "O que a gente já viu parecido antes?",
];

const PRESETS: { label: string; config: Omit<CopilotConfig, "api_key"> }[] = [
  { label: "OpenAI", config: { provider: "openai", model: "gpt-4o", base_url: "" } },
  { label: "Anthropic", config: { provider: "anthropic", model: "claude-sonnet-4-5", base_url: "" } },
  { label: "Local (Ollama)", config: { provider: "openai", model: "llama3.1", base_url: "http://localhost:11434/v1" } },
];

type IconName = "new" | "memory" | "close" | "send" | "stop" | "check" | "alert" | "dots" | "plug" | "copy" | "retry" | "down" | "chevron";

function Icon({ name }: { name: IconName }) {
  const common = {
    width: 16, height: 16, viewBox: "0 0 24 24", fill: "none", stroke: "currentColor",
    strokeWidth: 1.8, strokeLinecap: "round" as const, strokeLinejoin: "round" as const,
    "aria-hidden": true,
  };
  switch (name) {
    case "new": return <svg {...common}><path d="M12 5v14M5 12h14" /></svg>;
    case "memory": return <svg {...common}><path d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v16H6.5A2.5 2.5 0 0 0 4 21.5z" /><path d="M8 7h8" /></svg>;
    case "close": return <svg {...common}><path d="M6 6l12 12M18 6L6 18" /></svg>;
    case "send": return <svg {...common}><path d="M12 19V6M6 11l6-6 6 6" /></svg>;
    case "stop": return <svg {...common}><rect x="7" y="7" width="10" height="10" rx="2" fill="currentColor" /></svg>;
    case "check": return <svg {...common} width={13} height={13}><path d="M5 12.5l4.5 4.5L19 7.5" /></svg>;
    case "alert": return <svg {...common} width={13} height={13}><path d="M12 8v5M12 17h.01" /><circle cx="12" cy="12" r="9" /></svg>;
    case "dots": return <svg {...common} width={13} height={13}><path d="M5 12h.01M12 12h.01M19 12h.01" /></svg>;
    case "plug": return <svg {...common}><path d="M9 3v5M15 3v5M7 8h10v4a5 5 0 0 1-10 0zM12 17v4" /></svg>;
    case "copy": return <svg {...common} width={14} height={14}><rect x="9" y="9" width="11" height="11" rx="2" /><path d="M5 15V6a2 2 0 0 1 2-2h9" /></svg>;
    case "retry": return <svg {...common} width={14} height={14}><path d="M4 12a8 8 0 1 0 2.6-5.9M4 4v4h4" /></svg>;
    case "down": return <svg {...common} width={14} height={14}><path d="M12 5v14M6 13l6 6 6-6" /></svg>;
    case "chevron": return <svg {...common} width={13} height={13}><path d="M9 6l6 6-6 6" /></svg>;
  }
}

const toneOf = (status: string) =>
  status === "success" ? "ok" : status === "failed" || status === "unsupported" ? "bad" : "warn";

/** Copy to the clipboard; WebKitGTK's async clipboard is not always available, so fall back. */
async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    const area = document.createElement("textarea");
    area.value = text; area.style.position = "fixed"; area.style.opacity = "0";
    document.body.appendChild(area); area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  }
}

function StepRow({ step }: { step: CopilotStep }) {
  const [open, setOpen] = useState(false);
  const tone = toneOf(step.status);
  return (
    <li className={`cp-step ${tone}`}>
      <button type="button" className="cp-step-row" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <span className="cp-step-icon"><Icon name={tone === "ok" ? "check" : tone === "bad" ? "alert" : "dots"} /></span>
        <span className="cp-step-label">{TOOL_LABELS[step.tool] ?? step.tool}</span>
        <span className="cp-step-status">{STATUS_WORDS[step.status] ?? step.status}</span>
      </button>
      {step.summary && <p className="cp-step-summary">{step.summary}</p>}
      {open && <pre className="cp-step-args">{step.tool}({JSON.stringify(step.arguments, null, 1)})</pre>}
    </li>
  );
}

/** What was done, in one line; open by itself only when something did not go well. */
function StepsGroup({ steps }: { steps: CopilotStep[] }) {
  const problems = steps.filter((s) => toneOf(s.status) !== "ok").length;
  const [open, setOpen] = useState(problems > 0);
  const label = `${steps.length} ${steps.length === 1 ? "passo" : "passos"}`;
  return (
    <div className={`cp-group${problems ? " has-problem" : ""}`}>
      <button type="button" className="cp-group-head" onClick={() => setOpen((v) => !v)} aria-expanded={open}>
        <span className={`cp-chev${open ? " open" : ""}`}><Icon name="chevron" /></span>
        <span>{label}</span>
        <span className="cp-group-sum">{problems ? `${problems} com atenção` : "tudo certo"}</span>
      </button>
      {open && <ul className="cp-steps">{steps.map((s, j) => <StepRow key={j} step={s} />)}</ul>}
    </div>
  );
}

/** The turn in progress: what Knot is doing right now. */
function LiveCard({ live, stopping }: { live: Live; stopping: boolean }) {
  return (
    <div className="cp-msg assistant cp-live" role="status">
      <div className="cp-live-head">
        <span className="cp-spin" aria-hidden="true" />
        <span>{stopping ? "Parando no próximo passo…" : live.thinking ? "Pensando…" : "Trabalhando…"}</span>
      </div>
      {live.steps.length > 0 && (
        <ul className="cp-steps">
          {live.steps.map((s, i) => {
            const running = s.status === "running";
            const tone = running ? "run" : toneOf(s.status);
            return (
              <li key={i} className={`cp-step ${tone}`}>
                <div className="cp-step-row">
                  <span className="cp-step-icon">
                    {running ? <span className="cp-spin sm" aria-hidden="true" /> : <Icon name={tone === "ok" ? "check" : tone === "bad" ? "alert" : "dots"} />}
                  </span>
                  <span className="cp-step-label">{TOOL_LABELS[s.tool] ?? s.tool}</span>
                  <span className="cp-step-status">{running ? "rodando" : STATUS_WORDS[s.status] ?? s.status}</span>
                </div>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

function ErrorBlock({ raw, onRetry }: { raw: string; onRetry?: () => void }) {
  const { title, hint } = explainError(raw);
  return (
    <div className="cp-err" role="alert">
      <strong>{title}</strong>
      <p>{hint}</p>
      <details><summary>detalhes</summary><pre>{raw}</pre></details>
      {onRetry && <button type="button" className="cp-retry" onClick={onRetry}><Icon name="retry" /> Tentar de novo</button>}
    </div>
  );
}

export function CopilotPanel({
  apply, hasStructure,
}: {
  apply: (effects: CopilotEffect[]) => Promise<void>;
  hasStructure: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [status, setStatus] = useState<CopilotStatus | null>(null);
  const [view, setView] = useState<"chat" | "setup" | "memory">("chat");
  const [config, setConfig] = useState<CopilotConfig>({ ...PRESETS[0].config, api_key: "" });
  // Off until the user turns it on: a key goes into the system keychain only when they ask for that.
  const [remember, setRemember] = useState(false);
  const [messages, setMessages] = useState<Message[]>([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [live, setLive] = useState<Live | null>(null);
  const [copied, setCopied] = useState<number | null>(null);
  const [behind, setBehind] = useState(false);
  const [setupError, setSetupError] = useState("");
  const [memory, setMemory] = useState<{ protein: string; entries: MemoryEntry[] } | null>(null);
  const [routerModel, setRouterModel] = useState("anthropic/claude-sonnet-4.5");
  const [login, setLogin] = useState<LoginState | null>(null);
  const [gptModel, setGptModel] = useState("");
  const [gpt, setGpt] = useState<ChatGPTAccountStatus | null>(null);
  const log = useRef<HTMLDivElement>(null);
  const composer = useRef<HTMLTextAreaElement>(null);
  const panel = useRef<HTMLElement>(null);
  const stick = useRef(true);              // is the reader at the bottom? then follow new text
  const lastUser = useRef("");
  const rail = useResizableRail("titan.knot.width", { initial: 420, min: 340, max: 760, edge: "right" });

  // The start screen's launcher, and anything else that wants Knot, asks for the drawer.
  useEffect(() => {
    const show = () => setOpen(true);
    window.addEventListener("titan:open-copilot", show);
    return () => window.removeEventListener("titan:open-copilot", show);
  }, []);

  // Ctrl/Cmd+K opens and closes it; Escape closes it from inside.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") { e.preventDefault(); setOpen((v) => !v); }
      else if (e.key === "Escape" && panel.current?.contains(document.activeElement)) setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Make room for the drawer instead of covering the inspector, at the width the user chose.
  useEffect(() => {
    const root = document.documentElement;
    root.classList.toggle("copilot-open", open);
    if (open) root.style.setProperty("--cp-width", `${rail.width}px`);
    return () => { root.classList.remove("copilot-open"); root.style.removeProperty("--cp-width"); };
  }, [open, rail.width]);
  useEffect(() => {
    document.documentElement.classList.toggle("knot-resizing", rail.dragging);
    return () => document.documentElement.classList.remove("knot-resizing");
  }, [rail.dragging]);

  useEffect(() => {
    if (!open) return;
    copilot.status().then((s) => {
      setStatus(s);
      if (!s.configured) setView("setup");
    }).catch((e) => setSetupError(String(e)));
    copilot.chatgptStatus().then((r) => setGpt(r.account)).catch(() => setGpt(null));
  }, [open]);

  // Work in progress, as the backend reports it.
  useEffect(() => {
    let off: (() => void) | undefined;
    let gone = false;
    onBackendEvent((event) => {
      if (event.type !== "copilot.progress") return;
      const p = event.payload as unknown as CopilotProgress;
      setLive((cur) => {
        const base = cur ?? { thinking: false, steps: [] };
        if (p.kind === "thinking") return { ...base, thinking: true };
        if (p.kind === "step_start") return { thinking: false, steps: [...base.steps, { tool: p.tool, status: "running", summary: "" }] };
        const steps = [...base.steps];
        for (let i = steps.length - 1; i >= 0; i--) {
          if (steps[i].tool === p.tool && steps[i].status === "running") { steps[i] = { tool: p.tool, status: p.status, summary: p.summary }; break; }
        }
        return { ...base, steps };
      });
    }).then((un) => { if (gone) un(); else off = un; }).catch(() => {});
    return () => { gone = true; off?.(); };
  }, []);

  // Follow new text only while the reader is at the bottom; otherwise offer a way down.
  const nearBottom = () => {
    const el = log.current;
    return !el || el.scrollHeight - el.scrollTop - el.clientHeight < 90;
  };
  useEffect(() => {
    const el = log.current;
    if (!el) return;
    if (stick.current) { el.scrollTo({ top: el.scrollHeight, behavior: "smooth" }); setBehind(false); }
    else setBehind(true);
  }, [messages, busy, live]);
  const jumpDown = () => { stick.current = true; setBehind(false); log.current?.scrollTo({ top: log.current.scrollHeight, behavior: "smooth" }); };

  // grow the composer with its content, up to a cap
  useEffect(() => {
    const el = composer.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
  }, [draft, view, open]);

  useEffect(() => {
    if (open && view === "chat" && status?.configured) composer.current?.focus();
  }, [open, view, status?.configured]);

  const connect = useCallback(async () => {
    setSetupError("");
    try {
      const next = await copilot.configure({ ...config, remember });
      setStatus(next);
      if (next.remember_note) setSetupError(next.remember_note);
      setConfig((c) => ({ ...c, api_key: "" })); // the key does not stay in the interface
      setMessages([]);
      setView("chat");
    } catch (e) { setSetupError(String(e)); }
  }, [config, remember]);

  const signIn = useCallback(async () => {
    setSetupError("");
    try { setLogin(await copilot.login(routerModel)); } catch (e) { setSetupError(String(e)); }
  }, [routerModel]);

  const signInChatGPT = useCallback(async () => {
    setSetupError("");
    try { setLogin(await copilot.login(gptModel, "chatgpt")); } catch (e) { setSetupError(String(e)); }
  }, [gptModel]);

  const useSavedChatGPT = useCallback(async () => {
    setSetupError("");
    try {
      const { status: next } = await copilot.chatgptUse(gptModel);
      setStatus(next);
      setMessages([]);
      setView("chat");
    } catch (e) { setSetupError(String(e)); }
  }, [gptModel]);

  const signOutChatGPT = useCallback(async () => {
    try {
      const out = await copilot.chatgptSignOut();
      setStatus(out.status);
      setGpt((await copilot.chatgptStatus()).account);
      if (!out.revoked) setSetupError("Saiu localmente, mas o acesso não foi revogado na OpenAI — desconecte o app em ChatGPT › Configurações.");
    } catch (e) { setSetupError(String(e)); }
  }, []);

  const disconnect = useCallback(async () => {
    try { setStatus(await copilot.disconnect()); setMessages([]); setLive(null); } catch (e) { setSetupError(String(e)); }
  }, []);

  // While the browser tab is open, ask the backend how the sign-in is going.
  useEffect(() => {
    if (!login || login.state !== "pending") return;
    const timer = window.setInterval(async () => {
      try {
        const next = await copilot.loginStatus(login.login_id);
        setLogin(next);
        if (next.state === "connected") copilot.chatgptStatus().then((r) => setGpt(r.account)).catch(() => {});
        if (next.state === "connected" && next.status) {
          setStatus(next.status);
          setMessages([]);
          setView("chat");
        }
      } catch (e) {
        setSetupError(String(e));
        setLogin(null);
      }
    }, 1500);
    return () => window.clearInterval(timer);
  }, [login]);

  const send = useCallback(async (override?: string) => {
    const text = (override ?? draft).trim();
    if (!text || busy) return;
    lastUser.current = text;
    stick.current = true;
    setDraft("");
    setBusy(true);
    setStopping(false);
    setLive({ thinking: true, steps: [] });
    setMessages((m) => [...m, { role: "user", text }]);
    try {
      const { turn, status: next } = await copilot.chat(text);
      setStatus(next);
      // Effects first: the selection should be on screen when the answer appears.
      if (turn.ui.length) await apply(turn.ui);
      setMessages((m) => [...m, {
        role: "assistant", text: turn.text, steps: turn.steps, error: turn.error,
        note: turn.stopped === "cancelled" ? "Você parou esta resposta."
          : turn.stopped ? "Parei no limite de passos sem uma resposta final." : undefined,
      }]);
    } catch (e) {
      setMessages((m) => [...m, { role: "assistant", text: "", error: String(e) }]);
    } finally {
      setBusy(false);
      setStopping(false);
      setLive(null);
      composer.current?.focus();
    }
  }, [apply, busy, draft]);

  const stop = useCallback(async () => {
    setStopping(true);
    try { await copilot.cancel(); } catch { /* the turn ends on its own; nothing to undo here */ }
  }, []);

  const retry = useCallback(() => {
    if (lastUser.current) void send(lastUser.current);
  }, [send]);

  const copy = useCallback(async (index: number, text: string) => {
    if (await copyText(text)) { setCopied(index); window.setTimeout(() => setCopied((c) => (c === index ? null : c)), 1400); }
  }, []);

  const showMemory = useCallback(async () => {
    setView("memory");
    try { setMemory(await copilot.memory()); } catch (e) { setMemory(null); setSetupError(String(e)); }
  }, []);

  // Rendered into <body>, not into the app: an ancestor with a `transform` (the screen-entry
  // animation leaves one behind in WebKit) turns `position: fixed` into "fixed inside that
  // ancestor", which put this drawer in the middle of the window.
  const host = (node: JSX.Element) => createPortal(node, document.body);

  if (!open) {
    return host(
      <button className="cp-launch" onClick={() => setOpen(true)} aria-label="Abrir o Knot (Ctrl+K)" title="Knot  ·  Ctrl+K">
        <KnotMark size={22} />
        <span>Knot</span>
        {status?.configured && <i className="cp-dot" aria-hidden="true" />}
      </button>,
    );
  }

  const modelName = status?.model ? status.model.replace(/^.*\//, "") : "";
  const pending = login?.state === "pending";
  const lastIsError = messages.length > 0 && !!messages[messages.length - 1].error;

  return host(
    <aside className="cp" aria-label="Knot" ref={panel} style={{ width: rail.width }}>
      <div className={`cp-resize${rail.dragging ? " dragging" : ""}`} {...rail.handleProps} aria-label="Largura do Knot" title="Arraste para mudar a largura · duplo clique restaura" />
      <header className="cp-head">
        <span className="cp-mark"><KnotMark size={24} /></span>
        <div className="cp-title">
          <strong>Knot</strong>
          <button type="button" className="cp-model" onClick={() => setView("setup")}
                  title="Trocar de modelo ou conta">
            <i className={`cp-dot${status?.configured ? "" : " off"}`} aria-hidden="true" />
            {status?.configured ? `${status.provider} · ${modelName}` : "sem modelo conectado"}
          </button>
        </div>
        <div className="cp-actions">
          <button type="button" title="Nova conversa" disabled={busy || !status?.configured}
                  onClick={() => { void copilot.reset(); setMessages([]); setView("chat"); }}>
            <Icon name="new" />
          </button>
          <button type="button" title="O que o Knot lembra desta proteína" disabled={!hasStructure}
                  onClick={showMemory} className={view === "memory" ? "on" : ""}>
            <Icon name="memory" />
          </button>
          <button type="button" title="Modelo e conta" onClick={() => setView("setup")}
                  className={view === "setup" ? "on" : ""}>
            <Icon name="plug" />
          </button>
          <button type="button" title="Fechar (Esc)" onClick={() => setOpen(false)}><Icon name="close" /></button>
        </div>
      </header>

      {view === "setup" && (
        <div className="cp-body cp-setup">
          {status?.configured ? (
            <section className="cp-connected">
              <div>
                <strong>Conectado</strong>
                <span>{status.provider} · {modelName}</span>
              </div>
              <div className="cp-row">
                <button onClick={() => setView("chat")}>Voltar à conversa</button>
                <button onClick={disconnect}>Desconectar</button>
              </div>
            </section>
          ) : (
            <>
              <h3>Conectar um modelo</h3>
              <p className="cp-lead">A chave nunca fica salva na interface. Escolha o caminho mais simples para você.</p>
            </>
          )}

          <section className="cp-card">
            <div className="cp-card-head">
              <strong>Conta do ChatGPT</strong>
              <span className="cp-tag">usa o seu plano</span>
            </div>
            <p>Login oficial da OpenAI. Sem chave e sem cobrança à parte — conta no limite do seu plano.</p>
            {gpt?.signed_in && gpt.plan_usage_enabled ? (
              <div className="cp-row">
                <button className="cp-primary" onClick={useSavedChatGPT}>Usar {gpt.email || "conta salva"}</button>
                <button onClick={signOutChatGPT}>Sair</button>
              </div>
            ) : (
              <button className="cp-primary" onClick={signInChatGPT} disabled={pending}>Continuar com ChatGPT</button>
            )}
            <label className="cp-field">Modelo <span>(vazio = o primeiro da sua conta)</span>
              <input value={gptModel} placeholder="ex.: gpt-6.2-sol" onChange={(e) => setGptModel(e.target.value)} />
            </label>
          </section>

          <section className="cp-card">
            <div className="cp-card-head">
              <strong>OpenRouter</strong>
              <span className="cp-tag">Claude, GPT, Gemini…</span>
            </div>
            <p>Você aprova no navegador e ganha uma chave sua, paga por uso, com limite que você controla.</p>
            <label className="cp-field">Modelo
              <input value={routerModel} onChange={(e) => setRouterModel(e.target.value)} />
            </label>
            <button className="cp-primary" onClick={signIn} disabled={pending || !routerModel}>Entrar com OpenRouter</button>
          </section>

          {pending && (
            <div className="cp-waiting" role="status">
              <span className="cp-spin" aria-hidden="true" />
              <span>Aguardando você aprovar no navegador…</span>
              <button onClick={() => void copilot.loginStatus(login!.login_id, true).then(setLogin)}>Cancelar</button>
            </div>
          )}
          {login && !pending && login.state !== "connected" && (
            <p className="cp-error">Login {login.state}{login.error ? `: ${login.error}` : ""}</p>
          )}
          {login?.error && pending && <p className="cp-error">{login.error}: {login.url}</p>}

          <details className="cp-card cp-api">
            <summary><strong>Chave de API</strong> <span className="cp-tag">OpenAI, Anthropic ou servidor local</span></summary>
            <div className="cp-row">
              <button onClick={() => void copilot.openLink("openai_keys")}>Criar chave OpenAI ↗</button>
              <button onClick={() => void copilot.openLink("anthropic_keys")}>Criar chave Anthropic ↗</button>
            </div>
            <div className="cp-row">
              {PRESETS.map((p) => (
                <button key={p.label} onClick={() => setConfig((c) => ({ ...p.config, api_key: c.api_key }))}>{p.label}</button>
              ))}
            </div>
            <label className="cp-field">Provedor
              <select value={config.provider}
                      onChange={(e) => setConfig({ ...config, provider: e.target.value as CopilotConfig["provider"] })}>
                <option value="openai">OpenAI-compatível</option>
                <option value="anthropic">Anthropic</option>
              </select>
            </label>
            <label className="cp-field">Modelo
              <input value={config.model} onChange={(e) => setConfig({ ...config, model: e.target.value })} />
            </label>
            <label className="cp-field">Endereço base <span>(opcional)</span>
              <input value={config.base_url} placeholder="https://api.openai.com/v1"
                     onChange={(e) => setConfig({ ...config, base_url: e.target.value })} />
            </label>
            <label className="cp-field">Chave
              <input type="password" autoComplete="off" value={config.api_key}
                     onChange={(e) => setConfig({ ...config, api_key: e.target.value })} />
            </label>
            <label className="cp-check" title={status?.keychain === false
              ? "Não há chaveiro do sistema neste computador (GNOME Keyring, KWallet). A chave vale só nesta sessão."
              : "Guarda a chave no chaveiro do sistema operacional, não em arquivo. Desconectar apaga."}>
              <input type="checkbox" data-testid="knot-remember" checked={remember && status?.keychain !== false}
                     disabled={status?.keychain === false}
                     onChange={(e) => setRemember(e.target.checked)} />
              Lembrar a chave neste computador (chaveiro do sistema)
            </label>
            <button className="cp-primary" onClick={connect} disabled={!config.model}>Conectar</button>
          </details>

          {setupError && <p className="cp-error">{setupError}</p>}
          <p className="cp-fine">
            Conta do Claude (Pro/Max): a Anthropic não permite que apps de terceiros usem esse login.
            Para usar o Claude, passe pelo OpenRouter ou por uma chave de API.
          </p>
        </div>
      )}

      {view === "chat" && (
        <>
          <div className="cp-log-wrap">
            <div className="cp-body cp-log" ref={log} role="log" aria-live="polite"
                 onScroll={() => { stick.current = nearBottom(); if (stick.current) setBehind(false); }}>
              {messages.length === 0 && !busy && (
                <div className="cp-empty">
                  <span className="cp-empty-mark"><KnotMark size={40} /></span>
                  <h3>{hasStructure ? "O que vamos olhar?" : "Abra uma estrutura primeiro"}</h3>
                  <p>{hasStructure
                    ? "Peça em português. Eu seleciono, meço, rodo análises e lembro do que já vimos — e mostro cada passo que dei."
                    : "Busque um código do PDB ou abra um arquivo; aí é só conversar."}</p>
                  {hasStructure && (
                    <div className="cp-suggest">
                      {SUGGESTIONS.map((s) => (
                        <button key={s} type="button" disabled={busy || !status?.configured} onClick={() => void send(s)}>{s}</button>
                      ))}
                    </div>
                  )}
                  {!status?.configured && <button type="button" className="cp-connect-cta" onClick={() => setView("setup")}>Conectar um modelo</button>}
                </div>
              )}
              {messages.map((m, i) => (
                <div key={i} className={`cp-msg ${m.role}`}>
                  {m.role === "user" ? <p>{m.text}</p> : (
                    <>
                      {m.steps && m.steps.length > 0 && <StepsGroup steps={m.steps} />}
                      {m.text && <div className="cp-md">{renderMarkdown(m.text)}</div>}
                      {m.error && <ErrorBlock raw={m.error} onRetry={i === messages.length - 1 && lastIsError && !busy ? retry : undefined} />}
                      {m.note && <p className="cp-fine">{m.note}</p>}
                      {m.text && (
                        <div className="cp-msg-tools">
                          <button type="button" onClick={() => void copy(i, m.text)} aria-label="Copiar a resposta">
                            <Icon name={copied === i ? "check" : "copy"} /> {copied === i ? "Copiado" : "Copiar"}
                          </button>
                        </div>
                      )}
                    </>
                  )}
                </div>
              ))}
              {busy && live && <LiveCard live={live} stopping={stopping} />}
            </div>
            {behind && <button type="button" className="cp-jump" onClick={jumpDown}><Icon name="down" /> Ir para o fim</button>}
          </div>
          <form className="cp-composer" onSubmit={(e) => { e.preventDefault(); if (busy) void stop(); else void send(); }}>
            <textarea
              ref={composer} rows={1} value={draft} disabled={!hasStructure || !status?.configured}
              placeholder={!status?.configured ? "Conecte um modelo primeiro" : hasStructure ? "Peça algo ao Knot…" : "Abra uma estrutura primeiro"}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (!busy) void send(); } }}
            />
            {busy ? (
              <button type="submit" className="cp-send stop" disabled={stopping} aria-label="Parar" title="Parar"><Icon name="stop" /></button>
            ) : (
              <button type="submit" className="cp-send" disabled={!draft.trim()} aria-label="Enviar" title="Enviar (Enter)"><Icon name="send" /></button>
            )}
          </form>
          <p className="cp-hint">Enter envia · Shift+Enter quebra a linha · Ctrl+K abre e fecha</p>
        </>
      )}

      {view === "memory" && (
        <div className="cp-body">
          <h3>Memória</h3>
          {memory ? (
            <>
              <p className="cp-lead">Guardado para <strong>{memory.protein}</strong>. Uma <em>observação</em> veio de uma ferramenta;
                <em> nota</em>, <em>caso</em> e <em>preferência</em> foram escritos e não são verificados.</p>
              {memory.entries.length === 0 && <p className="cp-fine">Nada ainda.</p>}
              <ul className="cp-memory">
                {memory.entries.map((e) => (
                  <li key={e.id}>
                    <span className="cp-tag">{e.kind}</span>
                    <p>{e.text}</p>
                    <button className="cp-link" onClick={async () => { await copilot.forget(e.id); await showMemory(); }}>esquecer</button>
                  </li>
                ))}
              </ul>
            </>
          ) : <p className="cp-fine">{setupError || "Carregando…"}</p>}
          <button className="cp-link" onClick={() => setView("chat")}>← voltar à conversa</button>
        </div>
      )}
    </aside>,
  );
}
