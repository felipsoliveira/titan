/**
 * Every pipeline state, rendered side by side.
 *
 * Not a demo: a fixture for visual validation. `class="active"` is not proof
 * that a control is on screen — an undefined CSS variable shipped a white
 * button on a white panel for two slices — so the states have to be looked at,
 * and their computed styles measured.
 *
 * This entry is never part of the desktop bundle; `vite build` emits
 * `index.html` only.
 */

import ReactDOM from "react-dom/client";

import { PipelineStrip } from "./components/PipelineStrip";
import { StepPanel } from "./components/StepPanel";
import { DiagnosticList } from "./components/DiagnosticList";
import { RUN_STATES, type ProjectView, type RunRecord, type RunState } from "./lib/protocol";
import "./styles.css";

function artifact(kind: string, bytes: number, description: string) {
  return {
    artifact_id: `a-${kind}`,
    kind,
    stage: "inspect",
    producer_run_id: "run0",
    path: `/p/${kind}.json`,
    sha256: "c186dd48b913aa5f0e2b7c94d1a3e6f8",
    bytes,
    schema_version: 1,
    input_hashes: { structure: "d9966f603c98e692e4e6207d0218103b" },
    created_at: "2026-07-26T10:00:07+00:00",
    description,
  };
}

function runFor(state: RunState, index: number): RunRecord {
  // `failed` is the state this fixture exists for. It has to be looked at
  // beside `blocked` — same panel, same width, same glyph slot — because the
  // question the preview answers is whether a user can tell them apart at a
  // glance, and no assertion about class names can answer that.
  const failed = state === "failed";
  return {
    run_id: `run${index}`,
    step: "inspect",
    state,
    protocol_version: 1,
    depends_on: [],
    input_hashes: { structure: "d9966f603c98e692e4e6207d0218103b" },
    configuration_hash: "8f1c2ab340de91cc",
    tools: [{ name: "toolkit", version: "MD toolkit 25", executable: "", installation_id: "f0cbeab" }],
    progress: state === "running" ? 0.42 : 1,
    progress_label: state === "running" ? "Inspecting" : "",
    diagnostics: failed
      ? [
          { code: "SESSION.RUN_FAILED", severity: "critical" as const,
            title: "Inspect failed: PermissionError", detail: "/p/runs/run5: read-only file system",
            source: "session.project", location: null,
            hint: "Nothing was concluded about the science; the run did not complete." },
        ]
      : [],
    artifacts: failed
      ? []
      : [artifact("inspection_scene", 12341, "The structure and its findings, for the viewer")],
    started_at: "2026-07-26T10:00:00+00:00",
    finished_at: state === "running" ? null : "2026-07-26T10:00:07+00:00",
    stale_reason: state === "stale" ? "the structure changed since this ran" : "",
    stale_since: state === "stale" ? "2026-07-26T10:05:00+00:00" : null,

    cancellation_requested: state === "cancelled",
    execution_failure: failed
      ? {
          exception_type: "PermissionError",
          message: "/p/runs/run5: read-only file system",
          stage_label: "Inspect",
          traceback: "",
          at: "2026-07-26T10:00:07+00:00",
        }
      : null,
    artifact_validation: {
      stage: "inspect",
      applicable: true,
      satisfied: !failed,
      contract_version: 2,
      required_kinds: ["inspection_report", "inspection_scene"],
      present_kinds: failed ? [] : ["inspection_report", "inspection_scene"],
      missing_kinds: failed ? ["inspection_report", "inspection_scene"] : [],
      diagnostics: [],
      validated_at: "2026-07-26T10:00:07+00:00",
    },
    lifecycle_version: 2,
    artifact_contract_validated: !failed,
    settled_by_version: "lifecycle/2",
  };
}

/** A `passed` from before contracts existed: a tick nothing ever checked. */
const legacyPassed: RunRecord = {
  ...runFor("passed", 90),
  run_id: "legacy",
  lifecycle_version: 0,
  artifact_contract_validated: false,
  artifact_validation: null,
  settled_by_version: "",
};

/** Prepare, complete, with all four artifacts and its provenance. */
const preparedRun: RunRecord = {
  ...runFor("passed", 91),
  run_id: "prep",
  step: "prepare",
  artifacts: [
    artifact("prepared_structure", 84213, "The structure with the reviewed operations applied"),
    artifact("preparation_mapping", 19422, "Original -> prepared identity, residue by residue"),
    artifact("applied_operations", 6104, "Every proposed operation and what became of it"),
    artifact("preparation_provenance", 1877, "What this run consumed, decided and produced"),
  ],
  artifact_validation: {
    stage: "prepare",
    applicable: true,
    satisfied: true,
    contract_version: 2,
    required_kinds: [
      "prepared_structure", "preparation_mapping",
      "applied_operations", "preparation_provenance",
    ],
    present_kinds: [
      "prepared_structure", "preparation_mapping",
      "applied_operations", "preparation_provenance",
    ],
    missing_kinds: [],
    diagnostics: [],
    validated_at: "2026-07-26T10:02:00+00:00",
  },
};

const project: ProjectView = {
  protocol_version: 1,
  project_id: "preview",
  name: "State preview",
  root: "/tmp/preview",
  structure_path: "/tmp/preview/holo.pdb",
  steps: RUN_STATES.map((state, index) => ({
    step: "inspect",
    label: state[0].toUpperCase() + state.slice(1),
    state,
    depends_on: [],
    latest_run_id: `run${index}`,
    available: state !== "cancelled",
    unavailable_reason: state === "cancelled" ? "Not driven from the shell yet." : "",
  })) as ProjectView["steps"],
  runs: RUN_STATES.map(runFor),
  created_at: "2026-07-26T09:00:00+00:00",
  updated_at: "2026-07-26T10:05:00+00:00",
};

/** A long operation in flight: running, progressing, cancellable, not green. */
const midRun: ProjectView = {
  ...project,
  steps: [
    { step: "inspect", label: "Inspect", state: "running", depends_on: [],
      latest_run_id: "long", available: true, unavailable_reason: "" },
    { step: "prepare", label: "Prepare", state: "pending", depends_on: ["inspect"],
      latest_run_id: null, available: true, unavailable_reason: "" },
  ] as ProjectView["steps"],
  runs: [{ ...runFor("running", 99), run_id: "long", progress: 0.37,
           progress_label: "Processing frame 1,850 / 5,000", artifacts: [] }],
};

const diagnostics = [
  { code: "STRUCTURE.AMBIGUOUS_IDENTITY", severity: "critical" as const,
    title: "Four K+ share residue 704", detail: "tleap keys on (name, resseq, icode) and ignores the chain.",
    source: "structure.identity", location: "A/704", hint: "Renumber before building." },
  { code: "PROTONATION.HISTIDINE", severity: "warning" as const,
    title: "HIS 214 tautomer proposed as HIE", detail: "reduce placed the hydrogen on NE2.",
    source: "structure.protonation", location: "A/214", hint: null },
  { code: "INSPECT.COMPOSITION", severity: "info" as const,
    title: "2,748 residues · 4 chains", detail: "", source: "application.inspector",
    location: null, hint: null },
];

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <div className="app" data-preview="1">
    <header className="topbar">
      <div className="brand">
        <span className="brand-mark" aria-hidden="true" />
        <div><strong>TITAN</strong><span className="brand-sub">State preview</span></div>
      </div>
    </header>
    <PipelineStrip project={project} selected="inspect" onSelect={() => {}}
                   onRun={() => {}} onCancel={() => {}} />
    <div data-longrun="1">
      <PipelineStrip project={midRun} selected="inspect" onSelect={() => {}}
                     onRun={() => {}} onCancel={() => {}} />
    </div>
    <main className="stage">
      <div className="orbit"><div className="orbit-empty"><p>Scene omitted in the preview.</p></div></div>
      <aside className="rail">
        {RUN_STATES.map((state, index) => (
          <StepPanel key={state} run={runFor(state, index)} step="inspect"
                     project={project} onOpenArtifact={() => {}} />
        ))}
        <StepPanel run={legacyPassed} step="inspect"
                   project={project} onOpenArtifact={() => {}} />
        <StepPanel run={preparedRun} step="prepare"
                   project={project} onOpenArtifact={() => {}} />
        <DiagnosticList diagnostics={diagnostics} residuesFor={() => ["1/A/704#1"]}
                        activeCode={diagnostics[0].code} onSelect={() => {}} />
      </aside>
    </main>
  </div>,
);
