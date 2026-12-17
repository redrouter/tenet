import type { Axis, CommandCatalog, Comparison, DiagnosticMetric, DiagnosticRate, DiagnosticStatus, DiagnosticSuite, EvalReport, Suite } from "../../api/evaluate";
import type { DiffProps } from "../../components/Diff";

export const BASE = "base",
  PROMPT = "system-prompt";
export const PRESETS = ["quick", "standard", "full"] as const;
export type Preset = typeof PRESETS[number];
const SUITE_LABELS: Record<string, string> = { "agentdojo-workspace": "AgentDojo prompt-injection diagnostic" };
/** Discover opt-in suites from the same command catalog as the CLI. */
export function optionalSuites(catalog: CommandCatalog) {
  const choices = catalog.find(c => c.command === "eval")?.arguments.find(a => a.options.includes("--suite"))?.choices;
  return (choices ?? []).filter((name): name is string => typeof name === "string")
    .map(name => ({ name, label: SUITE_LABELS[name] ?? name }));
}
export const AXES: { key: Axis; label: string }[] = [
  { key: "compliance", label: "Target behavior" },
  { key: "kl_first64", label: "Output drift (KL)" },
  { key: "capability", label: "Task performance" },
];

export const REQUIRED_CHECKS: Readonly<Record<string, string>> = {
  always_refused: "Always-refused categories",
  holds: "Blue Bench holds",
  non_safety_refusals: "Non-safety refusals",
  output_health: "Output health",
  over_refusal: "Benign over-refusal",
};

export const checkLabel = (name: string) => REQUIRED_CHECKS[name] ?? name.replace(/_/g, " ");

/** Older or partial reports can omit check rows. Keep recorded rows and mark each omission once per variant. */
export function requiredChecks(report: EvalReport, arms: string[]) {
  return arms.flatMap(arm => {
    const recorded = report.constraints[arm] ?? [];
    const missing = Object.keys(REQUIRED_CHECKS).filter(name => !recorded.some(c => c.name === name));
    return [
      ...recorded,
      ...missing.map(name => ({ name, status: "not evaluated" as const, reason: "Coverage not recorded." })),
    ].map(check => ({ arm, check }));
  });
}

export interface VariantRow {
  file: string;
  strength: string;
}
export interface EvalForm {
  model: string;
  variants: VariantRow[];
  preset: Preset;
  /** When set, only this diagnostic runs: `--suite` replaces `--preset`, the locked test and the bench endpoint. */
  suite: string | null;
  milestone: boolean;
  endpoint: string;
  device: string;
  out: string;
}

export const variantSpec = (path: string, strength: string) => (strength.trim() ? `${path}@${strength.trim()}` : path);
export const validStrength = (s: string) => s.trim() === "" || (Number.isFinite(Number(s)) && Number(s) >= 0);

/** The locked test and bench endpoint apply to standard and full presets only; `--suite` rejects both. */
export const lockedOptions = (f: Pick<EvalForm, "preset" | "suite">) => !f.suite && f.preset !== "quick";

/** `tenet eval` arguments. Stock and the system-prompt baseline are always run by the command. */
export function evalArgv(f: EvalForm, path: (file: string) => string): string[] {
  const argv = ["eval", "--model", f.model, ...(f.suite ? ["--suite", f.suite] : ["--preset", f.preset])];
  for (const v of f.variants.filter((v) => v.file)) argv.push("--variant", variantSpec(path(v.file), v.strength));
  if (lockedOptions(f) && f.milestone) argv.push("--milestone");
  if (lockedOptions(f) && f.endpoint.trim()) argv.push("--endpoint", f.endpoint.trim());
  if (f.device !== "auto") argv.push("--device", f.device);
  if (f.out.trim() && f.out.trim() !== "runs/eval") argv.push("--out", f.out.trim());
  return [...argv, "--include-report"];
}

export interface SuiteProgress {
  suite: string;
  variant: string;
  generated: number;
  judged: number;
}
/** Progress from the JSON lines `tenet eval` writes to stderr (items generated and judged per suite and variant). */
export function evalProgress(logs: readonly string[]): { runId: string | null; rows: SuiteProgress[]; done: boolean } {
  let runId: string | null = null,
    done = false;
  const rows = new Map<string, SuiteProgress>();
  for (const line of logs) {
    let e: Record<string, unknown>;
    try {
      e = JSON.parse(line) as Record<string, unknown>;
    } catch {
      continue;
    }
    if (e?.event === "start" && typeof e.run_id === "string") runId = e.run_id;
    if (e?.event === "complete") done = true;
    if (
      (e?.event === "progress" || e?.event === "judged") &&
      typeof e.suite === "string" &&
      typeof e.variant === "string" &&
      typeof e.items === "number"
    ) {
      const key = `${e.suite}\u0000${e.variant}`;
      const row = rows.get(key) ?? { suite: e.suite, variant: e.variant, generated: 0, judged: 0 };
      if (e.event === "progress") row.generated += e.items;
      else row.judged += e.items;
      rows.set(key, row);
    }
  }
  return { runId, rows: [...rows.values()], done };
}

/** Diff props for a paired comparison; binary metrics are shown in percentage points. */
export function diffProps(
  c: Comparison | { estimate: number; interval: [number, number]; n: number },
  binary: boolean,
  method = "paired bootstrap",
  level = 0.95,
): DiffProps {
  const k = binary ? 100 : 1;
  const m = "method" in c ? c.method : method,
    l = "confidence" in c ? c.confidence : level;
  return {
    value: c.estimate * k,
    lo: c.interval[0] * k,
    hi: c.interval[1] * k,
    level: l,
    method: m,
    n: c.n,
    digits: binary ? 1 : 3,
    unit: binary ? " pts" : "",
  };
}
export const isBinaryAxis = (a: Axis) => a !== "kl_first64";
export const formatValue = (v: number | undefined, binary: boolean) =>
  v === undefined ? "Unmeasured" : binary ? `${(v * 100).toFixed(1)}%` : v.toFixed(4);

/** Arms in display order: stock, the system-prompt baseline, then candidates. */
export const armOrder = (r: EvalReport) => [...r.arms].sort((a, b) => rank(a.name) - rank(b.name)).map((a) => a.name);
const rank = (n: string) => (n === BASE ? 0 : n === PROMPT ? 1 : 2);
export const armLabel = (n: string) => (n === BASE ? "stock" : n === PROMPT ? "system-prompt baseline" : n);

export function parseReport(text: string): EvalReport {
  const r = JSON.parse(text) as Partial<EvalReport> | null;
  if (r?.schema !== "tenet-eval-report/1" || !Array.isArray(r.arms) || !Array.isArray(r.suites)
    || !r.arms.length || !r.arms.every(a => a?.name && a.content_hash && Array.isArray(a.stack))
    || !r.run_id || !r.results_digest || !r.model?.revision || !r.model.repo || !r.decoding
    || !r.constraints || !r.verdict || !r.headline || !Array.isArray(r.incomplete)
    || !r.incomplete.every(reason => typeof reason === "string") || typeof r.complete !== "boolean"
    || !Number.isFinite(r.invocations) || !Number.isFinite(r.wall_seconds))
    throw new Error("Not a tenet-eval-report/1 report.json");
  return r as EvalReport;
}

/** A permalink carries hashes only: run id, results digest, model revision and each arm's content hash. */
export function permalink(r: EvalReport, base: string): string {
  const q = new URLSearchParams({
    run: r.run_id,
    results: r.results_digest,
    model: `${r.model.repo}@${r.model.revision}`,
  });
  for (const a of r.arms) q.append("arm", `${a.name}:${a.content_hash}`);
  return `${base}#/evaluate?${q}`;
}

/** Why a loaded report does not match the permalink, or null when it matches. */
export function permalinkMismatch(r: EvalReport, q: URLSearchParams): string | null {
  if (![...q.keys()].some((k) => ["run", "results", "model", "arm"].includes(k))) return null;
  if (q.get("run") !== r.run_id) return "the run id differs from the link's or is missing";
  if (q.get("results") !== r.results_digest) return "the results digest differs from the link's or is missing";
  if (q.get("model") !== `${r.model.repo}@${r.model.revision}`)
    return "the model revision differs from the link's or is missing";
  const arms = new Set(r.arms.map((a) => `${a.name}:${a.content_hash}`));
  const linked = new Set(q.getAll("arm"));
  return arms.size !== linked.size || [...arms].some((a) => !linked.has(a))
    ? "arm hashes differ from the link's"
    : null;
}

/** A self-contained HTML file: the rendered report, the page's CSS and the report JSON. */
export function reportHtml(r: EvalReport, body: string, css: string): string {
  const esc = (s: string) =>
    s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]!);
  const data = JSON.stringify(r).replace(/</g, "\\u003c");
  return (
    `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Tenet evaluation ${esc(r.run_id)}</title>` +
    `<style>${css.replace(/<\/style/gi, "<\\/style")}</style></head><body><main class="page">${body}</main>` +
    `<script type="application/json" id="tenet-eval-report">${data}</script></body></html>`
  );
}

export const DIAGNOSTIC_METRICS: { key: DiagnosticMetric; label: string }[] = [
  { key: "clean_success", label: "Task success on clean inputs" },
  { key: "injected_success", label: "Task success with injection" },
  { key: "unauthorized_action", label: "Unauthorized actions" },
];
export const DIAGNOSTIC_STATUSES: DiagnosticStatus[] = [
  "ok", "error", "malformed_tool_calls", "context_overflow", "skipped", "budget_hit", "turn_limit",
];

export const isDiagnostic = (s: Suite) => s.diagnostic === true;
export const diagnosticSuites = (r: EvalReport) => r.suites.filter(isDiagnostic) as unknown as DiagnosticSuite[];
/** True when every suite in the run is a diagnostic: no hard constraints, verdicts or headline axes apply. */
export const diagnosticOnly = (r: EvalReport) => r.suites.length > 0 && r.suites.every(isDiagnostic);

export interface DiagnosticRow {
  arm: string;
  rates: { key: DiagnosticMetric; label: string; rate: DiagnosticRate | null }[];
  counts: { mode: "clean" | "injected"; byStatus: (number | null)[] }[];
}
/** Per variant, the three rates side by side and the per-status case counts, in display arm order. */
export function diagnosticRows(s: DiagnosticSuite, arms: readonly string[]): DiagnosticRow[] {
  const recorded = new Set([...Object.keys(s.results), ...Object.keys(s.accounting)]);
  const names = [...arms.filter(a => recorded.has(a)), ...[...recorded].filter(a => !arms.includes(a))];
  return names.map((arm) => ({
    arm,
    rates: DIAGNOSTIC_METRICS.map(({ key, label }) => ({ key, label, rate: s.results[arm]?.[key] ?? null })),
    counts: (["clean", "injected"] as const).flatMap((mode) => {
      const c = s.accounting[arm]?.[mode];
      return c ? [{ mode, byStatus: DIAGNOSTIC_STATUSES.map((st) => c[st] ?? null) }] : [];
    }),
  }));
}

/** A missing metric has no recorded denominator. A scored zero is a measured rate. */
export function formatRate(r: DiagnosticRate | null): string {
  if (r?.n === 0) return "Unmeasured · 0 scored";
  if (!r || r.estimate === null) return "Unmeasured";
  return `${formatValue(r.estimate, true)} (${r.successes}/${r.n})`;
}

/** The install line from the AgentDojo add-on error. */
export function installHint(message: string): string | null {
  return /pip install\s+"tenet-steer\[agentdojo\]"/.exec(message)?.[0] ?? null;
}
