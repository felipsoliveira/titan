/**
 * The Inspect workspace, from the shell's side.
 *
 * Types mirroring the backend's `titan.workspace` contracts, and the
 * calls that reach them. One rule governs this file and it is the same one that
 * governs `backend.ts`: **no chemistry is decided here.**
 *
 * A context menu item is not a handler in this file — it is an `InspectCommand`
 * the backend described, with a `mutability` that says who executes it. The
 * shell reads that field and either forwards the command to the viewport or
 * sends it to the backend. It never has a `switch` on a command id that does
 * chemistry, because the set of things it can do is whatever the catalogue
 * says, and the catalogue lives in Python.
 */

import { invoke } from "@tauri-apps/api/core";

import type { CopilotEffect } from "./copilot";

async function call<T>(method: string, params: Record<string, unknown> = {}): Promise<T> {
  return (await invoke("backend_call", { method, params })) as T;
}

/* ------------------------------------------------------------- geometry */

export interface Buffer {
  dtype: "f32" | "u8" | "u16" | "u32" | "i16";
  length: number;
  components: number;
  data: string;
}

export interface LevelOfDetail {
  tier: string;
  atoms_total: number;
  atoms_drawn: number;
  omitted_solvent_atoms: number;
  omitted_solvent_residues: number;
  omitted_hydrogen_atoms: number;
  omitted_sidechain_atoms: number;
  automatic: boolean;
  reason: string;
}

export interface ResidueEntry {
  id: string;
  name: string;
  chain: string;
  resseq: number;
  icode: string;
  occurrence: number;
  model: number;
  role: string;
  label: string;
  atom_start: number;
  atom_end: number;
  chain_index: number;
  is_polymer: boolean;
  sequence_index: number;
  atom_count_total: number;
  truncated: boolean;
}

export interface GeometryPayload {
  schema_version: number;
  label: string;
  source: string;
  atom_count: number;
  bond_count: number;
  residues: ResidueEntry[];
  chains: unknown[];
  detail: LevelOfDetail;
  bond_orders_known: boolean;
  non_bonding_atom_count: number;
  [key: string]: unknown;
}

/* ------------------------------------------------------------ selection */

export type SelectionLevel =
  | "atom" | "residue" | "segment" | "chain" | "polymer"
  | "component" | "model" | "named" | "set";

export interface AtomAnchor {
  residue_id: string;
  atom_name: string;
  altloc: string;
}

export interface Selection {
  level: SelectionLevel;
  atom_indices: number[];
  anchors: AtomAnchor[];
  residue_ids: string[];
  space: string;
  unresolved: AtomAnchor[];
  label: string;
}

/** One saved selection, described for a list: what it is, not its atoms. */
export interface NamedSelectionSummary {
  name: string;
  note: string;
  origin: string;
  level: string;
  atoms: number;
  residues: number;
  preview: string[];
  color: string;
}

/* ------------------------------------------------------------- commands */

export type Mutability = "renderer_only" | "backend_analysis" | "workflow_proposal";
export type CommandGroup =
  | "view" | "representation" | "color" | "select" | "measure" | "analysis" | "workflow";

export interface Availability {
  available: boolean;
  reason: string;
}

export interface InspectCommand {
  command_id: string;
  label: string;
  group: CommandGroup;
  mutability: Mutability;
  scope: string[];
  parameters: Record<string, unknown>;
  executor: string;
  availability: Availability;
  description: string;
  interactive: boolean;
  destructive: boolean;
  shortcut: string;
  /** Shown on the menu's first level rather than inside its group's submenu. */
  promoted: boolean;
  /**
   * Acts on the scene, so the scene panel offers it and the context menu does
   * not. See `ContextMenu`, and the note on `InspectCommand.scene` in
   * `workspace/commands.py` for why the two that carry it carry it.
   */
  scene: boolean;
}

export interface Menu {
  header: string;
  subtitle: string;
  context: Record<string, unknown>;
  commands: InspectCommand[];
}

/**
 * Menu order, and the heading each group gets.
 *
 * Each of these is a *submenu*. Clicking one residue leaves 46 of the 55
 * commands available, and a flat list of 46 is not a menu — no reference
 * presents one. ChimeraX's context menu is about five entries and everything
 * else lives in the menu bar, a toolbar or the command line; PyMOL has as many
 * actions as we do, behind five buttons that each open a submenu. The handful
 * that stay on the first level carry `promoted` in the catalogue.
 */
export const GROUP_ORDER: { group: CommandGroup; title: string }[] = [
  { group: "view", title: "View" },
  { group: "representation", title: "Representation" },
  { group: "color", title: "Colour" },
  // "Select", the verb: every other group acts *on* the selection, and this
  // is the only one that changes what it is. "Selection" named none of that.
  { group: "select", title: "Select" },
  { group: "measure", title: "Measure" },
  { group: "analysis", title: "Analyse" },
  { group: "workflow", title: "Workflow" },
];

/* -------------------------------------------------------------- panels */

export interface Known {
  value: unknown | null;
  source: string;
  reason: string;
}

export interface BondedNeighbour {
  atom_index: number;
  name: string;
  element: string;
  residue_id: string;
  distance: number;
  order: number;
  order_source: string;
}

export interface AtomPanel {
  scene_index: number;
  /** Position in the file's atom ordering — stable across detail tiers. */
  topology_index: number;
  canonical_id: string;
  name: string;
  element: string;
  residue_id: string;
  residue_label: string;
  chain: string;
  x: number; y: number; z: number;
  occupancy: number;
  bfactor: number;
  altloc: string;
  role: string;
  is_hydrogen: boolean;
  is_backbone: boolean;
  is_polymer: boolean;
  is_solvent: boolean;
  is_metal: boolean;
  mass: number | null;
  display_radius: number;
  vdw_radius: number | null;
  covalent_radius: number | null;
  formal_charge: Known;
  partial_charge: Known;
  atom_type: Known;
  hybridisation: Known;
  bonded: BondedNeighbour[];
  diagnostics: string[];
  notes: string[];
}

export interface ResiduePanel {
  residue_index: number;
  id: string; name: string; label: string; chain: string;
  resseq: number; icode: string; occurrence: number; model: number;
  role: string; is_polymer: boolean;
  sequence_index: number; segment_index: number; segment_length: number;
  one_letter: string;
  polymer_id: string;
  segment_id: string;
  original_resseq: number;
  prepared_resseq: Known;
  formal_charge: Known;
  net_charge: Known;
  classification_source: string;
  classification_confidence: string;
  atom_names: string[];
  atom_count: number; atom_count_total: number; hydrogen_count: number;
  not_drawn: number;
  missing_atoms: Known;
  altlocs: string[];
  protonation: Known; termini: Known;
  modifications: string[];
  secondary_structure: Known; solvent_exposure: Known;
  neighbours_in_sequence: string[];
  covalent_links: string[];
  diagnostics: string[];
  mean_bfactor: number | null;
  mean_occupancy: number | null;
  notes: string[];
}

export interface ComponentPanel {
  name: string; role: string; formula: string;
  occurrences: number; occurrence_ids: string[];
  atoms_per_occurrence: number;
  net_charge: Known; chemistry_source: Known;
  classification_confidence: string;
  route_decision: Known;
  associated_metals: string[];
  bond_orders_known: boolean;
  diagnostics: string[];
  notes: string[];
}

export interface ChainPanel {
  chain_index: number; id: string; name: string;
  is_polymer: boolean;
  residue_count: number; polymer_residue_count: number; hetero_residue_count: number;
  atom_count: number;
  sequence: string[]; sequence_letters: string;
  segments: [number, number][];
  gaps: string[]; termini: string[];
  missing_residues: Known;
  composition: Record<string, number>;
  diagnostics: string[];
}

/* ------------------------------------------------------ sequence & tree */

export interface HierarchyNode {
  kind: string;
  label: string;
  detail: string;
  selection_level: string;
  selection_key: string;
  residue_index: number;
  chain_index: number;
  atom_count: number;
  residue_count: number;
  role: string;
  has_findings: boolean;
  children: HierarchyNode[];
  collapsed: boolean;
}

export interface SequenceResidue {
  residue_index: number;
  id: string;
  letter: string;
  name: string;
  resseq: number;
  icode: string;
  role: string;
  has_findings: boolean;
  modified: boolean;
  truncated: boolean;
}

export interface SequenceGap {
  after_index: number;
  from_resseq: number;
  to_resseq: number;
  missing: number;
  label: string;
}

export interface SequenceTrack {
  chain_index: number;
  chain: string;
  is_polymer: boolean;
  residues: SequenceResidue[];
  gaps: SequenceGap[];
  letters: string;
  components: SequenceResidue[];
}

/* ------------------------------------------------------------ analysis */

export interface AnalysisHit {
  atom_indices: number[];
  residue_ids: string[];
  value: number | null;
  unit: string;
  label: string;
  severity: string;
  detail: string;
}

export interface AnalysisResult {
  kind: string;
  method: string;
  parameters: Record<string, number>;
  hits: AnalysisHit[];
  atom_indices: number[];
  residue_ids: string[];
  segments: [number, number][];
  summary: string;
  limitations: string[];
  truncated: boolean;
}

export interface DepictionAtom {
  local_index: number;
  scene_index: number;
  name: string;
  element: string;
  formal_charge: number;
  missing: boolean;
  attachment: boolean;
  /** Position in the file's atom ordering — stable across detail tiers. */
  topology_index: number;
  /** Position within the component — the same for every occurrence of it. */
  component_index: number;
}

export interface SurfaceEstimate {
  atoms: number;
  spacing: number;
  grid_cells: number;
  estimated_vertices: number;
  estimated_megabytes: number;
  feasible: boolean;
  reason: string;
}

export interface SurfaceMesh {
  kind: string;
  method: string;
  vertex_count: number;
  triangle_count: number;
  spacing: number;
  probe_radius: number;
  atoms_included: number;
  grid_cells: number;
  smoothing_passes: number;
  unavailable: string;
  elapsed_seconds: number;
  notes: string[];
  [key: string]: unknown;
}

export interface MonatomicView {
  symbol: string;
  element: string;
  role: string;
  charge: string;
  charge_known: boolean;
  mass: number | null;
  coordination: string[];
  coordination_number: number;
  note: string;
}

export interface Depiction {
  svg: string;
  style: string;
  subject: string;
  title: string;
  subtitle: string;
  atoms: DepictionAtom[];
  bond_orders_known: boolean;
  bond_order_source: string;
  hydrogens: string;
  unavailable: string;
  cache_key: string;
  notes: string[];
  /** Present instead of `svg` for a metal or other single-atom species. */
  monatomic: MonatomicView | null;
}

export interface MeasurementValue {
  id: string;
  kind: string;
  value: number | null;
  unit: string;
  text: string;
  space: string;
  periodic_applied: boolean;
  atom_indices: number[];
  points: [number, number, number][];
  unavailable: string;
}

export interface Measurement {
  id: string;
  kind: string;
  label: string;
  atoms: AtomAnchor[];
  groups: AtomAnchor[][];
  space: string;
  periodic: boolean;
  visible: boolean;
  color: string;
  note: string;
}

/* ------------------------------------------------------------ findings */

export interface Overlay {
  kind: string;
  segments: [number, number][];
  points: [number, number, number][];
  radius: number;
  color: string;
  label: string;
}

export interface FindingAction {
  command_id: string;
  label: string;
  mutability: string;
  parameters: Record<string, unknown>;
  reason: string;
}

export interface InteractiveFinding {
  id: string;
  code: string;
  severity: string;
  title: string;
  detail: string;
  hint: string | null;
  source: string;
  blocking: boolean;
  atom_indices: number[];
  residue_ids: string[];
  chain_ids: string[];
  component_names: string[];
  overlay: Overlay;
  actions: FindingAction[];
  provenance: Record<string, string>;
  focus_atom_indices: number[];
}

export interface WorkspaceState {
  structure_label: string;
  atom_count: number;
  bond_count: number;
  residue_count: number;
  detail: LevelOfDetail;
  selection: Selection;
  named_selections: string[];
  measurements: string[];
  review: string[];
  proposals: string[];
  inspect_complete: boolean;
}

/* --------------------------------------------------------------- calls */

export const workspace = {
  /**
   * Parse a structure and get drawable geometry. No tool runs, no run starts.
   *
   * This is the call that separates opening from inspecting. It returns in the
   * time a file read and a bonding pass take, and the viewport draws from it
   * while Inspect is still running.
   */
  open: (path?: string, options: { tier?: string; bonds?: boolean } = {}) =>
    call<{ geometry: GeometryPayload; timing: Record<string, number>; model?: ModelInfo }>(
      "structure.open",
      { path, tier: options.tier, bonds: options.bonds ?? true },
    ),

  fetch: (pdb_id: string, assembly?: number | null) =>
    call<{ geometry: GeometryPayload; timing: Record<string, number>; path: string; model?: ModelInfo }>(
      "workspace.fetch", assembly ? { pdb_id, assembly } : { pdb_id },
    ),

  /** One line of the command line. The backend parses it and runs the copilot's tools; `ui` is applied like a Knot turn. */
  command: (text: string) =>
    call<{ ok: boolean; lines: string[]; ui: CopilotEffect[] }>("command.run", { text }),

  state: () => call<{ state: WorkspaceState }>("workspace.state"),

  select: (params: {
    level: string;
    atom_index?: number;
    residue_id?: string;
    component?: string;
    mode?: "replace" | "toggle" | "add" | "remove";
    radius?: number;
    depth?: number;
    name?: string;
  }) => call<{ selection: Selection; menu: Menu }>("workspace.select", params),

  clearSelection: () => call<{ selection: Selection }>("workspace.clear_selection"),
  expandSelection: () =>
    call<{ selection: Selection; reason: string }>("workspace.expand_selection"),
  narrowSelection: () =>
    call<{ selection: Selection; reason: string }>("workspace.narrow_selection"),
  invertSelection: () => call<{ selection: Selection }>("workspace.invert_selection"),

  menu: () => call<Menu>("workspace.menu"),

  panel: (params: {
    level: "atom" | "residue" | "component" | "chain";
    atom_index?: number;
    residue_index?: number;
    chain_index?: number;
    name?: string;
    role?: string;
  }) =>
    call<{ panel: AtomPanel | ResiduePanel | ComponentPanel | ChainPanel }>(
      "workspace.panel",
      params,
    ),

  hierarchy: () => call<{ tree: HierarchyNode }>("workspace.hierarchy"),
  sequence: () => call<{ tracks: SequenceTrack[] }>("workspace.sequence"),

  analyse: (kind: string, options: Record<string, unknown> = {}) =>
    call<{ analysis: AnalysisResult }>("workspace.analyse", { kind, ...options }),

  depiction: (params: {
    residue_index?: number;
    atom_index?: number;
    hydrogens?: "none" | "polar" | "all";
  } = {}) => call<{ depiction: Depiction }>("workspace.depiction", params),

  startMeasurement: (kind: string) =>
    call<{ measurement: Measurement }>("workspace.measure_start", { kind }),
  extendMeasurement: (measurementId: string, atomIndex: number) =>
    call<{ measurement: Measurement; value: MeasurementValue }>(
      "workspace.measure_extend",
      { measurement_id: measurementId, atom_index: atomIndex },
    ),
  /** Drop the last point of a measurement in progress. Bound to Backspace. */
  retractMeasurement: (measurementId: string) =>
    call<{ measurement: Measurement }>(
      "workspace.measure_retract", { measurement_id: measurementId },
    ),
  readMeasurements: () =>
    call<{ values: MeasurementValue[] }>("workspace.measure_read"),
  removeMeasurement: (measurementId: string) =>
    call<{ removed: boolean }>("workspace.measure_remove", {
      measurement_id: measurementId,
    }),

  named: () => call<{ named: NamedSelectionSummary[] }>("workspace.named"),
  useNamed: (name: string) =>
    call<{ selection: Selection; menu: Menu }>("workspace.use_named", { name }),
  deleteNamed: (name: string) => call<{ deleted: boolean }>("workspace.delete_named", { name }),
  renameNamed: (oldName: string, newName: string) =>
    call<{ name: string }>("workspace.rename_named", { old: oldName, new: newName }),
  nameSelection: (name: string, note = "", origin = "") =>
    call<{ named: unknown }>("workspace.name_selection", { name, note, origin }),
  review: (label: string, note = "", findingId = "") =>
    call<{ item: unknown }>("workspace.review", {
      label, note, finding_id: findingId,
    }),
  propose: (kind: string, note = "", origin = "", command = "") =>
    call<{ proposal: unknown }>("workspace.propose", { kind, note, origin, command }),

  /** What a surface would cost, asked before one is built. */
  surfaceEstimate: (params: {
    selection_only?: boolean; spacing?: number; probe?: number;
  } = {}) => call<{ estimate: SurfaceEstimate }>("workspace.surface_estimate", params),

  /** Build the surface. Seconds for a whole protein, instant for a site. */
  surface: (params: {
    selection_only?: boolean; kind?: string; spacing?: number;
    probe?: number; smoothing?: number;
  } = {}) => call<{ surface: SurfaceMesh }>("workspace.surface", params),

  findings: (findingId?: string) =>
    call<{ findings?: InteractiveFinding[]; finding?: InteractiveFinding }>(
      "workspace.findings",
      findingId ? { finding_id: findingId } : {},
    ),
};

/**
 * How many atoms each measurement kind needs before it reads a value.
 *
 * Mirrors the backend's `ARITY` and is used only to say "click one more atom".
 * The value itself is always computed in Python; this number decides a label.
 */
export const MEASUREMENT_ARITY: Record<string, number> = {
  distance: 2,
  angle: 3,
  dihedral: 4,
  coordination_distance: 2,
};


/** What the backend knows about where the coordinates came from. A prediction's B-factors are pLDDT. */
export interface ModelInfo {
  predicted: boolean;
  /** Where experimental coordinates came from, so the shell can offer the other unit. */
  source?: "rcsb";
  pdb_id?: string | null;
  assembly?: number | null;
  coordinate_set?: "deposited_asymmetric_unit" | "biological_assembly" | null;
  accession?: string | null;
  description?: string | null;
  organism?: string | null;
  model_version?: number | null;
  confidence?: {
    residues: number;
    mean: number;
    bands: Partial<Record<"very_high" | "confident" | "low" | "very_low", number>>;
    labels: Record<string, string>;
  } | null;
}
