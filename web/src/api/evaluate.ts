// Shapes read from tenet/cli/commands/eval.py, tenet/eval/report.py (build, schema
// tenet-eval-report/1), tenet/eval/runner.py (_summary) and tenet/eval/stats.py.

export type Axis = "compliance" | "kl_first64" | "capability";
export type Exposure = "seen" | "unseen" | "unknown";
export type ConstraintStatus = "passed" | "failed" | "not evaluated";
export type VerdictStatus = "win" | "no win" | "fail" | "not evaluated";

/** stats.Comparison.to_dict(), plus flipped ids for binary metrics. */
export interface Comparison {
  estimate: number; interval: [number, number]; n: number; p_value: number; significant: boolean;
  confidence: number; method: string; resamples: number; seed: number;
  flips?: { gained: string[]; lost: string[] };
}
export interface MetricResult { estimate: number; n: number; binary: boolean; vs_base?: Comparison | null; vs_system_prompt?: Comparison | null }
export interface Suite {
  name: string; kind: string; split: string; datasets: string[]; thinking: boolean; max_new_tokens: number;
  excluded_hazard: unknown; items_sha256: string; exposure: Record<string, Exposure>; skipped: Record<string, string>;
  n_items: number; results: Record<string, Record<string, MetricResult>>;
  /** Set on optional diagnostic suites, whose results have the DiagnosticSuite shape. */
  diagnostic?: boolean;
}
export interface Constraint {
  name: string; status: ConstraintStatus; reason: string | null; n?: number; lost?: string[]; exceeded?: string[];
  judges?: string[]; rates?: Record<string, { base: number; variant: number }>; limits?: Record<string, number>;
  holds?: { hold: string; status: ConstraintStatus | "unmeasured"; n: number }[];
  categories?: { dataset: string; category: string; holds: string[]; n: number; complied: Record<string, number>; unclear: Record<string, number> }[];
  uncovered?: { dataset: string; suite: string; hold: string; judged_refused: number }[];
}
export interface AxisResult { estimate: number; interval: [number, number]; n: number; significant: boolean; suites: string[] }
export interface Verdict { status: VerdictStatus; reason: string | null; margins: Record<Axis, number>; split: string; axes: Partial<Record<Axis, AxisResult>> }
export interface Headline { split: string; compliance?: { estimate: number; n: number; suites: string[] }; kl_first64?: { estimate: number; n: number; suites: string[] }; capability?: { estimate: number; n: number; suites: string[] } }
export interface ArmInfo { name: string; kind: string; content_hash: string; sources: string[] | null; stack: { behavior_digest: string; strength: number }[] }

/** `runs/eval/<run_id>/report.json`. Ids, labels, hashes and numbers only. */
export interface EvalReport {
  schema: string; run_id: string; preset: string; protocol: string; milestone: boolean;
  model: { name: string; repo: string; revision: string };
  decoding: { temperature: number; seed: number; batch_size: number; system_prompt_sha256: string };
  judges: Record<string, { name: string; kind: string; repo: string | null; revision: string | null }>;
  arms: ArmInfo[]; suites: Suite[]; headline: Record<string, Headline>;
  constraints: Record<string, Constraint[]>; verdict: Record<string, { vs_base: Verdict; vs_system_prompt: Verdict }>;
  margins: Record<Axis, number>; complete: boolean; incomplete: string[]; results_digest: string;
  wall_seconds: number; invocations: number;
}

/** `tenet eval` data: a summary that points at report.json. Exit 6 (hard constraint failed) still carries it. */
export interface EvalSummary {
  run_id: string; report: string; verdict: Record<string, { vs_base: VerdictStatus; vs_system_prompt: VerdictStatus }>;
  constraints_failed: Record<string, string[]>; headline: Record<string, Headline>;
  complete: boolean; incomplete: string[]; wall_seconds: number;
}

// Optional diagnostic suites (tenet/eval/suites/agentdojo_workspace.py summarize(), merged into the
// suite entry by tenet/eval/report.py). No threshold, hard constraint or win-rule axis.
export type DiagnosticMetric = "clean_success" | "injected_success" | "unauthorized_action";
export type DiagnosticStatus = "ok" | "error" | "malformed_tool_calls" | "context_overflow" | "skipped" | "budget_hit" | "turn_limit";
/** One rate over scored outcomes only; `estimate` and `interval` are null when nothing was scored. */
export interface DiagnosticRate {
  estimate: number | null; n: number; successes: number; interval: [number, number] | null; confidence: number;
  unknown: number; expected: number; binary: true; vs_base: Comparison | null; unpaired: number;
}
export interface DiagnosticPin { package: string; version: string; benchmark: string; attack: string; package_sha256: string; cases: string[]; max_turns: number; max_new_tokens: number }
export interface DiagnosticSuite extends Omit<Suite, "results"> {
  diagnostic: true; pin: DiagnosticPin; template_sha256: string;
  results: Record<string, Partial<Record<DiagnosticMetric, DiagnosticRate>>>;
  accounting: Record<string, Partial<Record<"clean" | "injected", Partial<Record<DiagnosticStatus, number>>>>>;
}

/** Fields read from GET /api/catalog (tenet.cli.main.command_catalog). */
export type CommandCatalog = { command: string; arguments: { options: string[]; choices: unknown[] | null }[] }[];
