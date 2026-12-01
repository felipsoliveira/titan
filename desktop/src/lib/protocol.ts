/**
 * The wire contract, mirrored from `session/protocol.py`.
 *
 * Three peers agree on these shapes: the Python backend, the Rust shell and
 * this interface. The version is checked at the handshake, so a mismatch fails
 * before any field is misread.
 *
 * Nothing in this file decides anything scientific. Every state below arrives
 * from the backend, which read the artifacts it produced. An interface that
 * inferred `passed` from "the call returned" would put a green tick over a
 * tleap run that exited 0 having silently dropped three ions.
 */

export const PROTOCOL_VERSION = 1;

export type RunState =
  | "pending"
  | "running"
  | "passed"
  | "warning"
  | "blocked"
  | "failed"
  | "stale"
  | "cancelled";

export const RUN_STATES: RunState[] = [
  "pending",
  "running",
  "passed",
  "warning",
  "blocked",
  "failed",
  "stale",
  "cancelled",
];

/**
 * How each state reads and looks.
 *
 * `stale` is deliberately not a shade of `warning`. A warning is a finding
 * about the science; stale says the finding is about a different input
 * altogether. They get different colours, different glyphs and different words,
 * because a user who reads "stale" as "minor problem" will trust a topology
 * built from a file they replaced.
 *
 * `failed` is deliberately not a shade of `blocked`, for the same kind of
 * reason and with the opposite cost. Blocked is a scientific verdict — the step
 * ran, read its inputs and reported something that stops the pipeline; the
 * finding is the answer, and re-running will reach it again. Failed means the
 * step reached no verdict at all: it raised, a tool died, or a file it promised
 * is missing, unreadable or does not match its hash. A user who reads `failed`
 * as `blocked` goes looking for a chemistry problem that is not there.
 *
 * So they differ in every channel a user reads: colour (toolkit-red against
 * plain red), glyph (a broken circle against a solid stop), and word.
 */
export const STATE_META: Record<
  RunState,
  { label: string; glyph: string; description: string; tone: string }
> = {
  pending: {
    label: "Not run",
    glyph: "○",
    tone: "pending",
    description: "Not run yet.",
  },
  running: {
    label: "Running",
    glyph: "◐",
    tone: "running",
    description: "In progress.",
  },
  passed: {
    label: "Passed",
    glyph: "●",
    tone: "passed",
    description: "Completed; the backend verified its artifacts.",
  },
  warning: {
    label: "Warnings",
    glyph: "▲",
    tone: "warning",
    description: "Completed with findings that do not block the next step.",
  },
  blocked: {
    label: "Blocked",
    glyph: "■",
    tone: "blocked",
    description: "Completed with findings that stop the pipeline here.",
  },
  failed: {
    label: "Failed",
    glyph: "◍",
    tone: "failed",
    description:
      "Did not complete. The step errored, a tool failed, or a required " +
      "artifact is missing, unreadable or does not match its hash. " +
      "Nothing was concluded about the science.",
  },
  stale: {
    label: "Out of date",
    glyph: "⟳",
    tone: "stale",
    description:
      "An input or setting changed after this ran. The result describes " +
      "something other than the current project.",
  },
  cancelled: {
    label: "Cancelled",
    glyph: "×",
    tone: "cancelled",
    description: "Stopped before it finished. No result.",
  },
};

export type StepId =
  | "inspect" | "prepare" | "parameterize" | "build" | "protocol" | "trajectory";

/** The label for a step, for the moments before a project has supplied one. */
export const STEP_LABELS: Record<StepId, string> = {
  inspect: "Inspect",
  prepare: "Prepare",
  parameterize: "Parameterise",
  build: "Build",
  protocol: "Protocol",
  trajectory: "Trajectory",
};

export interface ToolRecord {
  name: string;
  version: string;
  executable: string;
  installation_id: string;
}

/** The closed set of things a run can produce. Mirrors `ArtifactKind`. */
export const ARTIFACT_KINDS = {
  inspectionReport: "inspection_report",
  inspectionScene: "inspection_scene",
  preparedStructure: "prepared_structure",
  preparationMapping: "preparation_mapping",
  appliedOperations: "applied_operations",
  preparationProvenance: "preparation_provenance",
  /** The only optional kind. Without it the Original/Prepared toggle is dead. */
  preparedScene: "prepared_scene",
  parameterizationManifest: "parameterization_manifest",
  componentInventory: "component_inventory",
  routeDecisions: "route_decisions",
  componentMappings: "component_mappings",
  parameterizationProvenance: "parameterization_provenance",
  validationReport: "validation_report",
} as const;

/**
 * What a component is, mirrored from `ComponentCategory`.
 *
 * Listed here so the panel can label and order them. **Nothing in TypeScript
 * decides which one a component belongs to** — the category arrives on the
 * inventory artifact, decided from the bond graph, the elements and the
 * covalent attachment. An interface that classified a molecule would be a
 * second answer to what it is.
 */
export const COMPONENT_CATEGORY_LABELS: Record<string, string> = {
  standard_protein: "Protein",
  modified_protein: "Modified protein",
  nucleic_acid: "Nucleic acid",
  carbohydrate: "Carbohydrate",
  lipid: "Lipid",
  ligand: "Ligand",
  cofactor: "Cofactor",
  covalent_cofactor: "Covalent cofactor",
  metal: "Metal centre",
  monoatomic_ion: "Ion",
  polyatomic_ion: "Polyatomic ion",
  solvent: "Solvent",
  structural_water: "Structural water",
  unknown_nonpolymer: "Unidentified",
  unknown_covalent_component: "Unidentified, covalent",
};

/** How each route reads. Again: the backend chose it; this only names it. */
export const ROUTE_LABELS: Record<string, string> = {
  polymer_template: "Force field template",
  library_component: "Library component",
  organic_ligand: "Organic parameterisation",
  monoatomic_ion: "Ion parameter set",
  metal_centre: "Metal centre — blocked",
  covalent_component: "Covalent — blocked",
  carbohydrate: "Carbohydrate force field",
  lipid: "Lipid force field",
  unidentified: "Unidentified — blocked",
};

export interface ComponentOccurrenceView {
  occurrence_id: string;
  residue_ids: string[];
  residue_names: string[];
  chain: string;
  atom_indices: number[];
  atom_mapping: Record<string, number>;
}

export interface ComponentAtomView {
  index: number;
  name: string;
  element: string;
  atom_type: string;
  partial_charge: number;
  formal_charge: number;
  parameter_source: string;
}

/** One component, as the manifest and the inventory describe it together. */
export interface ComponentView {
  component_id: string;
  formula: string;
  category: string;
  confidence: number;
  classification_source: string;
  competing: { category: string; confidence: number }[];
  evidence: { kind: string; statement: string }[];
  identity_key: string;
  graph_hash: string;
  net_charge: number;
  multiplicity: number;
  bond_orders_known: boolean;
  atom_count: number;
  heavy_atom_count: number;
  hydrogen_count: number;
  elements: Record<string, number>;
  bond_count: number;
  chemistry_source: string;
  chemistry_path: string;
  chemistry_sha256: string;
  covalent_attachment: boolean;
  library_candidate: string | null;
  library_identity_verified: boolean;
  library_rejection_reason: string;
  occurrences: ComponentOccurrenceView[];

  /** Filled from the manifest, when the component reached a result. */
  route?: string;
  cache_hit?: boolean;
  files?: Record<string, string>;
  references?: string[];
  atoms?: ComponentAtomView[];
  total_partial_charge?: number;
  executable?: boolean;
  reason?: string;
}

/**
 * Kinds written before the set was closed, and what they are now.
 *
 * A project on disk is history. The shell resolves old names when it reads one
 * rather than expecting the backend to have rewritten them.
 */
export const LEGACY_ARTIFACT_KINDS: Record<string, string> = {
  inspection: ARTIFACT_KINDS.inspectionReport,
  scene: ARTIFACT_KINDS.inspectionScene,
  mapping: ARTIFACT_KINDS.preparationMapping,
};

export function resolveKind(raw: string): string {
  return LEGACY_ARTIFACT_KINDS[raw] ?? raw;
}

export interface ArtifactRecord {
  artifact_id: string;
  kind: string;
  stage: string;
  producer_run_id: string;
  path: string;
  sha256: string;
  bytes: number;
  schema_version: number;
  input_hashes: Record<string, string>;
  created_at: string;
  description: string;
}

export interface ExecutionFailure {
  exception_type: string;
  message: string;
  stage_label: string;
  traceback: string;
  at: string;
}

export interface ArtifactValidation {
  stage: string;
  applicable: boolean;
  satisfied: boolean;
  contract_version: number;
  required_kinds: string[];
  present_kinds: string[];
  missing_kinds: string[];
  diagnostics: DiagnosticRecord[];
  validated_at: string;
}

export interface DiagnosticRecord {
  code: string;
  severity: "info" | "warning" | "error" | "critical";
  title: string;
  detail: string;
  source: string;
  location: string | null;
  hint: string | null;
}

export interface RunRecord {
  run_id: string;
  step: StepId;
  state: RunState;
  protocol_version: number;
  depends_on: string[];
  input_hashes: Record<string, string>;
  configuration_hash: string;
  tools: ToolRecord[];
  progress: number;
  progress_label: string;
  diagnostics: DiagnosticRecord[];
  artifacts: ArtifactRecord[];
  started_at: string | null;
  finished_at: string | null;
  stale_reason: string;
  stale_since: string | null;

  cancellation_requested: boolean;
  execution_failure: ExecutionFailure | null;
  artifact_validation: ArtifactValidation | null;
  /**
   * 0 means the record was settled before artifact contracts existed. A
   * `passed` at version 0 is a weaker claim than a `passed` at the current
   * version, and the panel says so rather than showing an identical tick.
   */
  lifecycle_version: number;
  artifact_contract_validated: boolean;
  settled_by_version: string;
}

/**
 * Whether this run's green tick was earned by reading its artifacts back.
 *
 * The one question the interface is allowed to ask about a `passed`: not
 * whether it succeeded — the backend decided that — but whether anything
 * checked. A run settled by an older lifecycle reached `passed` from its
 * diagnostics alone.
 */
export function verified(run: RunRecord): boolean {
  return run.artifact_contract_validated;
}

export interface StepView {
  step: StepId;
  label: string;
  state: RunState;
  depends_on: string[];
  latest_run_id: string | null;
  available: boolean;
  unavailable_reason: string;
}

export interface ProjectView {
  protocol_version: number;
  project_id: string;
  name: string;
  root: string;
  structure_path: string | null;
  /** A scratch project from "New project", not yet saved anywhere. */
  temporary?: boolean;
  steps: StepView[];
  runs: RunRecord[];
  created_at: string;
  updated_at: string;
}

export type EventType =
  | "hello"
  | "project.opened"
  | "project.updated"
  | "project.closed"
  | "copilot.progress"
  | "run.started"
  | "run.progress"
  | "run.phase"
  | "run.log"
  | "run.finished"
  | "run.cancelled"
  | "run.invalidated"
  | "structure.opened"
  | "error";

export interface BackendEvent {
  protocol_version: number;
  type: EventType;
  at: string;
  run_id: string | null;
  project_id: string | null;
  payload: Record<string, unknown>;
}

export function isBlocking(diagnostic: DiagnosticRecord): boolean {
  return diagnostic.severity === "error" || diagnostic.severity === "critical";
}

/** Whether a later step may consume this one's artifacts. */
export function consumable(state: RunState): boolean {
  return state === "passed" || state === "warning";
}
