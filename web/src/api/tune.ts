// Shapes read from tenet/cli/commands/{tune,compare}.py, tenet/extract/calibrate.py
// (calibration_block, sweep, edit_layers) and tenet/extract/similarity.py (compare_files).
import type { Manifest } from "./workspace";

/** [strength, mean, 95% low, 95% high] at one measured strength. */
export type CurvePoint = [number, number, number, number];
export interface Curve { metric: string; suite_digest: string; monotone: "inc" | "dec" | "none"; points: CurvePoint[]; op?: string; "x-fit"?: number[] }
export interface Cliff { metric: string; s_threshold: number; note?: string; op?: string }
export interface OperatingPoints { default?: number; conservative?: number; max_safe?: number }

/** A manifest's `calibration` block, or the block `tenet tune sweep` returns. */
export interface Calibration {
  curves?: Curve[]; operating_points?: OperatingPoints; cliffs?: Cliff[];
  "x-validated-range"?: [number, number] | null; "x-strength-unit"?: string; "x-status"?: string;
  "x-requested"?: { point: keyof OperatingPoints; target: number | null; reached: boolean };
  "x-unreached"?: string[]; "x-budgets"?: Record<string, number>; "x-targets"?: Record<string, number>;
  "x-behavior-metric"?: string; "x-selection-rule"?: string;
  "x-bootstrap"?: { seed: number; resamples: number; n: number; confidence: number };
  "x-measurement"?: { prompt_sha256: string; n: number; max_new_tokens: number; behavior_digest: string };
}

export interface Digests { tensor_digest: string; behavior_digest: string; content_digest: string }
/** `tenet tune sweep|set|auto|reset` data. Exit 6 (no feasible default) still carries it. */
export interface TuneResult { output: string; digests: Digests; calibration: Calibration | null }

/** Manifest fields the Tune page reads; `x-tune-*` are written by edit_layers. */
export type TunedManifest = Manifest & {
  calibration?: Calibration | null;
  "x-tune-layer-scales"?: Record<string, number>;
  "x-tune-original-ops"?: { layers: number[] }[];
};

export interface SimilarityRow {
  site: string; layer: number; role: "read" | "write"; comparable: boolean;
  principal_angle_cosines?: number[]; rank_a?: number; rank_b?: number;
}
/** `tenet compare files A B` data. */
export interface SimilarityResult { a: string; b: string; layers: SimilarityRow[]; interpretation: string }
