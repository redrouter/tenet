// Shapes of `tenet inspect --json` (tenet/extract/inspect.py, tenet/extract/metrics.py, tenet/extract/lens.py)
// and the workspace routes the Inspect page reads (tenet/app/routes/workspace.py, catalog.py).
import type { Client } from "./client";

export interface WorkspaceFile {
  name: string;
  valid?: false;
  error_code?: string;
  behavior_digest?: string;
  binding?: { source?: { hf_repo?: string; revision?: string } };
  ops?: { id: string; kind: string; site: string; layers: number[] }[];
}
export interface ModelSpec { name: string; repo: string; revision: string; layers: number; d_model: number }
export interface ConceptSummary { definition_digest?: string; effective_scorer?: string; name: string; title?: string; track?: string; valid?: false }

/** Provenance written by inspect's `_provenance` helper. */
export interface SeriesProvenance {
  prompt_set_hash: string;
  token_position: string;
  hook_site: string;
  layer_numbering: string;
  layer_indices: number[];
  n: number;
  measurement?: string;
  operation?: string;
  harmless_prompt_set_hash?: string;
  n_harmless?: number;
}

/** Provenance from metrics.Provenance (the layer report). */
export interface ReportProvenance {
  prompt_set: string;
  token_position: string;
  hook_site: string;
  layer_numbering: string;
  layer_indices: number[];
  n_pos: number;
  n_neg: number;
  directions_source: string;
}

export type Inapplicable = { applicable: false; reason: string };
/** A pointwise 2.5/97.5 percentile band; the arrays have the metric's own shape. */
export type NullSummary =
  | { applicable: true; mean: unknown; low: unknown; high: unknown; inferential?: boolean; p_value?: unknown; reason?: string }
  | Inapplicable;

export interface LayerReport {
  provenance: ReportProvenance;
  metrics: {
    auroc: number[];
    probe_accuracy: number[];
    probe_cosine: number[];
    norm: number[];
    relative_norm: number[];
    median_residual_norm: number[];
    layer_cosine: number[][];
    reference_cosine: number[][];
  };
  nulls: { random_direction: Record<string, NullSummary>; shuffled_labels: Record<string, NullSummary> };
  reference_names: string[];
  settings: Record<string, unknown>;
}

export interface Series<V, N> {
  values: V;
  provenance: SeriesProvenance;
  unit: string;
  nulls: {
    random_direction: { values: N; n: number };
    shuffled_labels: ({ applicable: true; n: number; reason: string } & Record<string, unknown>) | Inapplicable;
  };
}

export interface LensToken { id: number; token: string; logit: number }
export interface LensLayer { promoted: LensToken[]; suppressed: LensToken[] }
export interface CausalLayer {
  applied_at_measured_position: boolean;
  final_projection_shift_proxy: number | null;
  first_token_kl_nats: number | null;
  refusal_opening_mass_shift_proxy?: number | null;
  reason?: string;
}
export interface LiveToken { id: number; token: string; value: number }

export interface ProjectionGroups { positive: number[]; negative: number[] }

export interface InspectRun {
  /** Behavior digest of a file, or the prompt-set hash of a capture. */
  source: string;
  layers: number[];
  alignment: (number | null)[];
  metrics: LayerReport;
  histogram: Series<ProjectionGroups[], ProjectionGroups[]>;
  lens: Series<LensLayer[], LensLayer[]>;
  causal: Series<CausalLayer[], CausalLayer[]>;
  live: Series<LiveToken[], number[]> | null;
}

export interface InspectOverlay {
  runs: [number, number];
  layers: number[];
  cosine: number[];
  provenance: SeriesProvenance;
  nulls: { random_direction: { mean: number; standard_deviation: number; kind: string } };
}

export interface InspectResult {
  schema_version: 1;
  layers: number[];
  runs: InspectRun[];
  overlays: InspectOverlay[];
  model: { repo: string; revision: string };
  settings: Record<string, number>;
  caveats: string[];
}

export function matchingInspectRunCount(runs: readonly Pick<InspectRun, "source">[], digest: string): number {
  return runs.filter((run) => run.source === digest).length;
}

const isObj = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** Unwrap a CLI JSON envelope from GET /api/jobs/{id}/result and check the inspect shape. */
export function parseInspectEnvelope(envelope: unknown): InspectResult {
  if (!isObj(envelope)) throw new Error("The job result is not a JSON envelope");
  if (envelope.ok !== true) {
    const err = isObj(envelope.error) ? `${String(envelope.error.code)}: ${String(envelope.error.message)}` : "unknown error";
    throw new Error(`tenet inspect failed: ${err}`);
  }
  const data = envelope.data;
  if (!isObj(data) || data.schema_version !== 1) throw new Error("Unsupported inspect result: expected schema_version 1");
  if (!Array.isArray(data.runs) || !data.runs.length || !Array.isArray(data.layers)) throw new Error("Inspect result has no runs");
  const array = (v: unknown, n: number, path: string) => {
    if (!Array.isArray(v) || v.length !== n) throw new Error(`Inspect result ${path}: expected ${n} entries`);
  };
  if (!Array.isArray(data.overlays)) throw new Error("Inspect result overlays: expected an array");
  for (const run of data.runs) {
    if (!isObj(run) || !Array.isArray(run.layers) || !isObj(run.metrics) || !isObj(run.metrics.metrics))
      throw new Error("Inspect result run is missing layers or metrics");
    const n = run.layers.length;
    array(run.alignment, data.layers.length, "alignment");
    if (!(run.alignment as unknown[]).every((v) => v === null || (Number.isInteger(v) && Number(v) >= 0 && Number(v) < n)))
      throw new Error("Inspect result alignment: invalid layer index");
    for (const key of ["auroc", "probe_accuracy", "probe_cosine", "norm", "relative_norm", "median_residual_norm", "layer_cosine", "reference_cosine"])
      array(run.metrics.metrics[key], n, `metrics.${key}`);
    for (const key of ["causal", "lens", "histogram"]) {
      const series = run[key];
      if (!isObj(series)) throw new Error(`Inspect result run is missing ${key}`);
      array(series.values, n, `${key}.values`);
      if (!isObj(series.nulls) || !isObj(series.nulls.random_direction)) throw new Error(`Inspect result ${key}: missing nulls`);
      array(series.nulls.random_direction.values, n, `${key}.nulls.random_direction.values`);
    }
  }
  return data as unknown as InspectResult;
}

export const inspectApi = (client: Client) => ({
  files: async () => (await client.get<{ files: WorkspaceFile[] }>("/api/files")).files,
  models: async () => (await client.get<{ models: ModelSpec[] }>("/api/models")).models,
  concepts: async () => (await client.get<{ concepts: ConceptSummary[] }>("/api/concepts")).concepts,
  file: (name: string) => client.get<{ manifest: unknown; audit: unknown }>(`/api/files/${encodeURIComponent(name)}`),
});
