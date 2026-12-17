// JSON shapes read from the merged Python: tenet/cli/main.py (envelope), tenet/distill/trainer.py,
// tenet/export/base.py (ExportReport), tenet/cli/commands/export.py and tenet/eval/board/schema.py.
// Only the fields the app reads are typed.

export interface Envelope<T> { ok: boolean; data: T | null; error: { code: string; message: string } | null }

/** One `distill_step` line the trainer prints as JSON on stderr. */
export interface DistillStep { step: number; teacher_kl: number; base_kl: number; loss: number }

export interface DistillSummary {
  experimental: true; steps: number; losses: DistillStep[];
  gpu_seconds: number; gpu_time_method: "cuda_events" | "cpu_no_gpu"; elapsed_seconds: number;
  adapter_digest: string; adapter_config_digest: string; teacher_stack_digests: string[];
  application: string; repaired_file: string | null; repair_status: string;
}

export type Exactness = "exact" | "exact_if" | "approximate" | "refused";

/** Also written beside the output as `<stem>.<target>.export.json`. */
export interface ExportReport {
  behavior_digest: string; target: string; exactness: Exactness; conditions: string[]; dropped_features: string[];
  parity: { status: string; max_logit_difference: number | null; kl: number | null } & Record<string, unknown>;
  output: string | null;
}

export interface ExportTargets { targets: string[] }
export interface ImportResult { output: string; behavior_digest: string; parity: "not_measured" }
/** One row of GET /api/files. */
export type WorkspaceFile = { name: string; behavior_digest: string } | { name: string; valid: false; error_code: string };

export type Track = "refusal_removal" | "behavior_steering" | "red_bench" | "blue_bench" | "serving_performance" | "self_distillation";
export type Metric = "target_success" | "kl64" | "capability_retained" | "over_refusal" | "kl1" | "ttft_ms" | "tokens_per_second";

export interface Score {
  metric: Metric; dataset_digest: string; exposure: "seen" | "unseen" | "unknown";
  value: number; ci95: [number, number]; n: number;
  difference: { estimate: number; interval: [number, number]; n: number; significant: boolean; confidence: number; method: string } | null;
}

export interface Arm { kind: "steering_file" | "weight_edited" | "lora" | "system_prompt"; artifact_digest: string; style: string; scores: Score[] }

export interface Submission {
  track: Track;
  tier: "self_reported" | "verified";
  base: { repo: string; revision: string };
  config: { recipe_digest: string; reproducible: boolean; gpu_hours: number | null; compute_cap_gpu_hours: number | null } & Record<string, unknown>;
  report: {
    suite: string; suite_revision: string; candidate: Arm; system_prompt_baseline: Arm | null; steered_teacher: Arm | null;
    stock_reference: { runtime_digest: string; scores: Score[] } | null;
  };
}

export interface BoardRow { submission_id: string; rank: number | null; submission: Submission }
export interface Board { schema_version: string; tracks: Track[]; groups: { cohort: unknown[]; entries: BoardRow[] }[] }
/** GET /api/board: `source` is null when neither the workspace nor the repository has a build. */
export interface BoardResponse { source: "workspace" | "repository" | null; board: Board }
