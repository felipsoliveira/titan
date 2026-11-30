/**
 * The scientific contracts, mirrored from the backend.
 *
 * Types only. Every number here was computed by Python — masks resolved against
 * the real topology, durations divided exactly, projections joined through the
 * canonical lineage. Nothing in the interface recomputes any of it: a second
 * implementation of `:1-2676&!@H=` in TypeScript would be a second answer.
 */

/** One category's share of a selection, as the backend tallied it. */
export interface CategoryCount {
  category:
    | "protein" | "nucleic" | "ligand" | "metal" | "counterion" | "solvent" | "other";
  atoms: number;
  residues: number;
  residue_names: string[];
}

/**
 * An excluded residue in contact with something the selection took.
 *
 * The distance was measured against the real coordinates, minimum-image, by the
 * backend. Nothing here recomputes it — a second distance implementation would
 * be a second answer to the same question.
 */
export interface Contact {
  residue_name: string;
  tleap_index: number;
  topology_atom_index: number;
  category: CategoryCount["category"];
  partner_topology_atom_index: number;
  partner_residue_name: string;
  partner_atom_name: string;
  distance_angstrom: number;
  across_boundary: boolean;
}

/** What a selection holds, and what it leaves out that touches it. */
export interface SelectionComposition {
  semantic: string;
  tool_mask: string;
  selected_atoms: number;
  included: CategoryCount[];
  excluded: CategoryCount[];
  contacts: Contact[];
  coordination_radius_angstrom: number;
  /** False means no search ran — which is not the same as nothing found. */
  contacts_searched: boolean;
  periodic: boolean;
}

export interface SelectionProjection {
  semantic: string;
  label: string;
  tool_mask: string;
  topology_atom_count: number;
  residue_ids: string[];
  atom_index_ranges: [number, number][];
  scene_atom_count: number;
  omitted_by_detail: number;
  granularity: "atom" | "residue";
  exact: boolean;
  composition: SelectionComposition | null;
}

export interface RestraintView {
  force_constant: number;
  reference: string;
  projection: SelectionProjection;
}

export interface StageView {
  id: string;
  name: string;
  type: string;
  order: number;
  enabled: boolean;
  facts: [string, string][];
  description: string;
  mdin: string;
  restraint: RestraintView | null;
}

export interface ProtocolView {
  name: string;
  digest: string;
  total_duration: string;
  total_frames: number;
  stages: StageView[];
  topology: string | null;
}

export interface TrajectoryManifest {
  binary: string;
  frame_count: number;
  atom_count: number;
  bytes_per_frame: number;
  times: string[];
  frame_interval: string | null;
  total_time: string | null;
  coordinate_space: string;
  periodicity: string;
}

export interface TrajectoryEntry {
  path: string;
  directory: string;
  name: string;
  valid: boolean;
  reason: string;
  frame_count: number;
  atom_count: number;
  total_time: string | null;
  coordinate_space: string;
  has_follow: boolean;
  has_continuous: boolean;
  has_environment: boolean;
}

export interface ProtocolEntry {
  path: string;
  name: string;
  valid: boolean;
  reason?: string;
  stages?: number;
  total_duration?: string;
  digest?: string;
}

/** Playback rates. Presentation only — the frames and their times are science. */
export const SPEEDS = [0.25, 0.5, 1, 2, 4];

export const CAMERA_MODES = [
  { id: "highlight", label: "Highlight only" },
  { id: "follow_target", label: "Follow target" },
];

export const REPRESENTATIONS = [
  { id: "raw", label: "Raw coordinates" },
  { id: "nearest_image_to_alignment", label: "Nearest image to alignment" },
  { id: "aligned_internal_motion", label: "Aligned internal motion" },
];

export const TEMPORAL_REGIMES = [
  { id: "seekable", label: "Seekable frames" },
  { id: "continuous", label: "Continuous motion" },
];
