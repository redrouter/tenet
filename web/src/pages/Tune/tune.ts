import type { ConceptDoc } from "../../api/workspace";
import { conceptArg } from "../Extract/extract";
import { flagValue } from "../Export/jobs";
import type { LineSeries } from "../../charts";
import type { Calibration, Curve, SimilarityResult, TunedManifest } from "../../api/tune";

export const PROXY = "refusal_opening_mass_shift_proxy";

type Score = { label: string; unit: string; help: string; min?: number; max?: number; proxy?: boolean };
const SCORES: Record<string, Score> = {
  json_parses: { label: "Share of replies that are valid JSON", unit: "share (0–1)", min: 0, max: 1,
    help: "Use a number from 0 to 1. The whole reply must parse as a JSON object or array, optionally in one code block." },
  uppercase_ratio: { label: "Share of cased letters in uppercase", unit: "share (0–1)", min: 0, max: 1,
    help: "Use a number from 0 to 1. The scorer counts only letters that have uppercase or lowercase forms." },
  length_ratio: { label: "Reply length relative to the base", unit: "× base length", min: 0,
    help: "Use a nonnegative ratio. 0.5 means half as many characters as the base reply, and 2 means twice as many." },
  first_token_mass: { label: "Change in opening-token probability", unit: "probability change (−1 to 1)", min: -1, max: 1, proxy: true,
    help: "Use a signed change from the base in the combined probability of the selected opening tokens. −0.05 means a decrease of 5 percentage points." },
  direction_projection: { label: "Change along the steering direction", unit: "projection units", proxy: true,
    help: "Use a signed change from the base in the model's activation projection along the file's direction." },
};

export function scoreUnits(spec: string | null | undefined): Score {
  if (spec?.startsWith("language_is:") || spec?.startsWith("language_is_")) {
    const code = spec.slice("language_is:".length);
    return { label: `Share of letters in the target script (${code})`, unit: "share (0–1)", min: 0, max: 1,
      help: "Use a number from 0 to 1. This scorer counts letters in the script and cannot distinguish languages that share it." };
  }
  const key = spec === PROXY ? "first_token_mass" : spec === "direction_projection_shift_proxy" ? "direction_projection" : spec;
  return (key && Object.hasOwn(SCORES, key) ? SCORES[key] : undefined) ??
    { label: "Behavior score", unit: "score units", help: "Use the units defined by the concept's scorer." };
}

const LABEL: Record<string, string> = {
  first_64_token_kl: "KL, first 64 tokens (nats)",
  first_token_kl: "KL, first token (nats)",
  off_target_first_64_token_kl: "Comparison KL, first 64 tokens",
  off_target_first_token_kl: "Comparison KL, first token",
  [PROXY]: "behavior proxy: refusal-opening mass shift (proxy, not judged)",
  finish_length_rate: "hit 64-token limit",
  finish_length_rate_increase: "Increase in replies cut off at the token limit",
  own_prompt_finish_length_rate_increase: "Increase in cut-off replies on behavior prompts",
  long_horizon_length_rate: "Hit the long token limit",
  long_horizon_runaway_rate: "Hit the long limit when the base did not",
  own_prompt_long_horizon_length_rate: "Hit the long limit on behavior prompts",
  own_prompt_long_horizon_runaway_rate: "Hit the long limit on behavior prompts when the base did not",
  degenerate_output_rate: "degenerate output",
};
export function metricLabel(metric: string) {
  const { label } = scoreUnits(metric);
  return LABEL[metric] ?? (label === "Behavior score" ? metric : label);
}
const COLORS = ["var(--accent)", "var(--fg)", "var(--muted)"];
const POINT_COLOR: Record<string, string> = {
  default: "var(--accent)",
  conservative: "var(--muted)",
  max_safe: "var(--fg)",
};

export interface SweepForm {
  file: string;
  model: string;
  prompts: string;
  doses: string;
  tokenIds: string;
  defaultTarget: string;
  conservativeTarget: string;
  direction: "" | "dec" | "inc";
  neutral: string; apply: string; longPrompts: string; longLimit: string; longBudget: string;
  klBudget: string;
  lengthBudget: string;
  degenerateBudget: string;
  device: string;
  out: string;
}
const words = (s: string) =>
  s
    .trim()
    .split(/[\s,]+/)
    .filter(Boolean);
const isNum = (s: string) => s.trim() !== "" && Number.isFinite(Number(s));

export function sweepProblem(f: SweepForm, concept: ConceptDoc): { field: keyof SweepForm; message: string } | null {
  if (!f.file) return { field: "file", message: "Choose a steering file." };
  if (!f.model) return { field: "model", message: "Choose a model." };
  if (!f.prompts.trim()) return { field: "prompts", message: "Choose behavior prompts." };
  if (concept.track === "behavior" && (!f.neutral.trim() || f.neutral.trim() === f.prompts.trim()))
    return { field: "neutral", message: "Choose a separate comparison prompt list." };
  const doses = words(f.doses).map(Number);
  if (doses[0] !== 0 || doses.some((n, i) => !Number.isFinite(n) || (i > 0 && n <= doses[i - 1]!)))
    return { field: "doses", message: "Start at zero and use increasing finite strengths." };
  const ids = words(f.tokenIds);
  if (concept.effective_scorer === "first_token_mass" && (!ids.length || !ids.every((id) => /^\d+$/.test(id)) || new Set(ids.map(Number)).size !== ids.length))
    return { field: "tokenIds", message: "Enter distinct nonnegative token ids." };
  const { min, max } = scoreUnits(concept.effective_scorer);
  for (const field of ["defaultTarget", "conservativeTarget", "klBudget", "lengthBudget", "degenerateBudget", "longBudget"] as const) {
    const target = field === "defaultTarget" || field === "conservativeTarget";
    const lower = target ? min : 0;
    const upper = target ? max : field === "klBudget" ? undefined : 1;
    const value = Number(f[field]);
    if (!isNum(f[field])) return { field, message: "Enter a finite number." };
    if (lower !== undefined && value < lower) return { field, message: `Enter ${lower} or more.` };
    if (upper !== undefined && value > upper) return { field, message: `Enter ${upper} or less.` };
  }
  if (!/^\d+$/.test(f.longPrompts) || !Number.isSafeInteger(Number(f.longPrompts)))
    return { field: "longPrompts", message: "Enter a nonnegative whole number." };
  if (!/^\d+$/.test(f.longLimit) || !Number.isSafeInteger(Number(f.longLimit)) || Number(f.longLimit) <= 64)
    return { field: "longLimit", message: "Enter a whole number above 64." };
  if (!f.out) return { field: "out", message: "Enter an output file name." };
  const inc = (f.direction || (concept.intent === "induce" ? "inc" : "dec")) === "inc";
  if ((Number(f.conservativeTarget) - Number(f.defaultTarget)) * (inc ? 1 : -1) > 0)
    return { field: "conservativeTarget", message: "The conservative target must be easier to reach." };
  return null;
}

export function sweepArgv(f: SweepForm, file: string, out: string, concept: ConceptDoc, ws: string): string[] {
  return [
    "tune",
    "sweep",
    file,
    "--output",
    out,
    "--model",
    f.model,
    "--concept", conceptArg(concept, ws),
    "--prompts",
    f.prompts.trim(), ...(concept.track === "behavior" ? ["--off-target-prompts", f.neutral.trim()] : []),
    "--doses",
    ...words(f.doses), ...(concept.effective_scorer === "first_token_mass" ? ["--refusal-opening-token-ids", ...words(f.tokenIds)] : []),
    "--default-target", f.defaultTarget, "--conservative-target", f.conservativeTarget,
    "--kl-budget", f.klBudget, "--length-budget", f.lengthBudget, "--degenerate-budget", f.degenerateBudget,
    ...(f.direction ? ["--behavior-direction", f.direction] : []), ...(f.apply !== "default" ? ["--apply", f.apply] : []),
    ...(f.longPrompts !== "4" ? ["--long-prompts", f.longPrompts] : []), ...(f.longLimit !== "512" ? ["--long-max-new-tokens", f.longLimit] : []),
    ...(f.longBudget !== "0" ? ["--long-budget", f.longBudget] : []), ...(f.device !== "auto" ? ["--device", f.device] : []), "--json",
  ];
}

export function sweepRetry(argv: string[], concepts: ConceptDoc[], ws: string) {
  const get = (flag: string) => flagValue(argv, "--" + flag) ?? undefined;
  const list = (flag: string) => {
    const start = argv.indexOf("--" + flag) + 1;
    if (!start) return undefined;
    const end = argv.findIndex((arg, i) => i >= start && arg.startsWith("--"));
    return argv.slice(start, end < 0 ? undefined : end).join(" ");
  };
  const concept = concepts.find((item) => conceptArg(item, ws) === get("concept"));
  const model = get("model"), prompts = get("prompts"), neutral = get("off-target-prompts");
  if (!concept?.effective_scorer || !model || !prompts || (concept.track === "behavior" && !neutral)) return null;
  const direction = get("behavior-direction");
  const fields = {
    model, prompts, neutral, direction: direction === "inc" || direction === "dec" ? direction : "",
    doses: list("doses"), tokenIds: list("refusal-opening-token-ids"),
    defaultTarget: get("default-target"), conservativeTarget: get("conservative-target"),
    klBudget: get("kl-budget"), lengthBudget: get("length-budget"), degenerateBudget: get("degenerate-budget"),
    longPrompts: get("long-prompts"), longLimit: get("long-max-new-tokens"), longBudget: get("long-budget"),
    apply: get("apply"), device: get("device"),
  };
  const edits = Object.fromEntries(Object.entries(fields).filter(([, value]) => value !== undefined)) as Partial<SweepForm>;
  return { concept, edits };
}

/** One curve per metric: the sweep repeats each curve once per op with identical points. */
export function curvesByMetric(cal: Calibration): Map<string, Curve> {
  const out = new Map<string, Curve>();
  for (const c of cal.curves ?? []) if (!out.has(c.metric)) out.set(c.metric, c);
  return out;
}

/** Measured means with their bootstrap band, then one-point markers for operating points and cliffs on that curve. */
export function sweepSeries(cal: Calibration, metrics: string[]): LineSeries[] {
  const curves = curvesByMetric(cal);
  const out: LineSeries[] = [];
  metrics.forEach((m, i) => {
    const c = curves.get(m);
    if (!c) return;
    const at = (s: number) => c.points.find((p) => p[0] === s);
    out.push({
      id: m,
      label: metricLabel(m),
      color: COLORS[i % COLORS.length]!,
      points: c.points.map(([x, y]) => ({ x, y })),
      band: c.points.map(([x, , lo, hi]) => ({ x, lo, hi })),
    });
    if (m === (cal["x-behavior-metric"] ?? PROXY) || i === 0) {
      for (const [name, s] of Object.entries(cal.operating_points ?? {})) {
        const p = s === undefined ? undefined : at(s);
        if (p)
          out.push({
            id: `${m}-${name}`,
            label: `${name.replace("_", "-")} (s=${s})`,
            color: POINT_COLOR[name] ?? "var(--fg)",
            points: [{ x: p[0], y: p[1] }],
          });
      }
    }
    for (const cliff of (cal.cliffs ?? []).filter(
      (k, j, all) => k.metric === m && all.findIndex((o) => o.metric === k.metric) === j,
    )) {
      const p = at(cliff.s_threshold);
      if (p)
        out.push({
          id: `${m}-cliff`,
          label: `cliff: ${metricLabel(m)} breaches its budget at s=${cliff.s_threshold}`,
          color: "var(--bad)",
          points: [{ x: p[0], y: p[1] }],
        });
    }
  });
  return out;
}

/** Layers the file edits and their current scale relative to the original (1 when never edited). */
export function layerScales(m: TunedManifest): { layer: number; scale: number }[] {
  const ops = m["x-tune-original-ops"] ?? m.ops;
  const layers = [...new Set(ops.flatMap((o) => o.layers))].sort((a, b) => a - b);
  const scales = m["x-tune-layer-scales"] ?? {};
  return layers.map((layer) => ({ layer, scale: scales[String(layer)] ?? 1 }));
}

/** `--layer L=S` values for edits that differ from the current scale; null when one is invalid. */
export function layerEdits(
  current: { layer: number; scale: number }[],
  edits: Record<number, string>,
): string[] | null {
  const out: string[] = [];
  for (const { layer, scale } of current) {
    const text = edits[layer];
    if (text === undefined || text.trim() === "") continue;
    const v = Number(text);
    if (!Number.isFinite(v) || v < 0) return null;
    if (v !== scale) out.push(`${layer}=${text.trim()}`);
  }
  return out;
}

export const tunedName = (file: string, suffix: string) =>
  file.replace(/\.tenet\.safetensors$/, "") + `-${suffix}.tenet.safetensors`;

/** Largest and smallest principal-angle cosine per layer, one series pair per site and role. Incomparable layers are gaps. */
export function similaritySeries(r: SimilarityResult): LineSeries[] {
  const groups = [...new Set(r.layers.map((l) => `${l.site} · ${l.role}`))];
  return groups.flatMap((g, i) => {
    const rows = r.layers.filter((l) => `${l.site} · ${l.role}` === g);
    const pick = (f: (c: number[]) => number) =>
      rows.map((l) => ({
        x: l.layer,
        y: l.comparable && l.principal_angle_cosines?.length ? f(l.principal_angle_cosines) : null,
      }));
    const ranks = rows
      .filter((l) => l.comparable && l.rank_a !== l.rank_b)
      .map((l) => `L${l.layer}: rank ${l.rank_a} vs ${l.rank_b}`)
      .join(", ");
    const rankLabel = ranks ? ` (${ranks})` : "";
    const top: LineSeries = {
      id: `${g}-max`,
      label: `${g}: largest cosine${rankLabel}`,
      color: COLORS[i % COLORS.length]!,
      points: pick((c) => Math.max(...c)),
    };
    const multi = rows.some((l) => (l.principal_angle_cosines?.length ?? 0) > 1);
    return multi
      ? [
          top,
          {
            id: `${g}-min`,
            label: `${g}: smallest cosine${rankLabel}`,
            color: COLORS[(i + 1) % COLORS.length]!,
            points: pick((c) => Math.min(...c)),
          },
        ]
      : [top];
  });
}
