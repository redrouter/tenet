import type { Arm, Board, BoardRow, Metric, Score, Track } from "../../api/commands";

/** Closed-recipe (not reproducible) entries live in their own track, outside the main ranking. */
export const ARTIFACT_ONLY = "artifact_only";
export type View = Track | typeof ARTIFACT_ONLY;

export const label = (s: string) => s.replaceAll("_", " ");

export const scoreMap = (scores: readonly Score[]) => Object.fromEntries(scores.map((s) => [s.metric, s])) as Partial<Record<Metric, Score>>;

export const entryCount = (b: Board) => b.groups.reduce((n, g) => n + g.entries.length, 0);

export const stylesOf = (b: Board) => [...new Set(b.groups.flatMap((g) => g.entries.map((r) => r.submission.report.candidate.style)))].sort();

/** Exact comparison groups for one view, optionally one style. Groups with no rows are dropped. */
export function groupsFor(b: Board, view: View, style: string) {
  return b.groups
    .map((g) => ({
      cohort: g.cohort,
      rows: g.entries.filter((r) => {
        const s = r.submission;
        const inView = view === ARTIFACT_ONLY ? !s.config.reproducible : s.track === view && s.config.reproducible;
        return inView && (!style || s.report.candidate.style === style);
      }),
    }))
    .filter((g) => g.rows.length > 0);
}

export interface ArmRow { role: string; arm: Arm | { kind: "stock"; style: "unsteered"; scores: Score[] } }

/** The candidate and every reference arm the record carries, in display order. */
export function armsOf(row: BoardRow): ArmRow[] {
  const r = row.submission.report;
  const out: ArmRow[] = [{ role: "candidate", arm: r.candidate }];
  if (r.system_prompt_baseline) out.push({ role: "prompt baseline", arm: r.system_prompt_baseline });
  if (r.stock_reference) out.push({ role: "stock (0 profiles)", arm: { kind: "stock", style: "unsteered", scores: r.stock_reference.scores } });
  if (r.steered_teacher) out.push({ role: "steered teacher", arm: r.steered_teacher });
  return out;
}

export interface Point { id: string; role: "candidate" | "baseline"; ranked: boolean; style: string; x: number; y: number }
export interface Axes { x: string; y: string }

export function axesFor(track: Track): Axes {
  if (track === "serving_performance") return { x: "time to first token (ms)", y: "tokens per second" };
  return { x: "KL over the first 64 tokens (nats)", y: track === "behavior_steering" ? "target success minus prompt baseline" : "target success" };
}

/** Trade-off points from measured scores only; a point missing either axis is left out, not guessed. */
export function tradeoffPoints(rows: readonly BoardRow[]): Point[] {
  const out: Point[] = [];
  for (const row of rows) {
    const s = row.submission;
    const serving = s.track === "serving_performance", behavior = s.track === "behavior_steering";
    const xy = (scores: readonly Score[], diff: boolean): [number, number] | null => {
      const m = scoreMap(scores);
      if (serving) return m.ttft_ms && m.tokens_per_second ? [m.ttft_ms.value, m.tokens_per_second.value] : null;
      const y = diff ? m.target_success?.difference?.estimate : m.target_success?.value;
      return m.kl64 && y !== undefined ? [m.kl64.value, y] : null;
    };
    const c = xy(s.report.candidate.scores, behavior);
    if (c) out.push({ id: row.submission_id, role: "candidate", ranked: row.rank !== null, style: s.report.candidate.style, x: c[0], y: c[1] });
    const refScores = serving ? s.report.stock_reference?.scores : s.report.system_prompt_baseline?.scores;
    // Behavior-track y is measured against the prompt baseline, so the baseline itself sits at zero.
    const r = refScores && xy(refScores, false);
    if (r) out.push({ id: row.submission_id, role: "baseline", ranked: false, style: serving ? "stock" : "prompt", x: r[0], y: behavior ? 0 : r[1] });
  }
  return out;
}

/** Sample size is recorded only if every plotted axis and reference agrees. */
export function tradeoffN(rows: readonly BoardRow[], points: readonly Point[]): number | null {
  const ns = new Set<number>();
  for (const p of points) {
    const s = rows.find((r) => r.submission_id === p.id)!.submission;
    const serving = s.track === "serving_performance";
    const arm = p.role === "candidate" ? s.report.candidate : serving ? s.report.stock_reference! : s.report.system_prompt_baseline!;
    const m = scoreMap(arm.scores);
    ns.add(m[serving ? "ttft_ms" : "kl64"]!.n);
    const y = m[serving ? "tokens_per_second" : "target_success"]!;
    ns.add(y.n);
    if (s.track === "behavior_steering" && p.role === "candidate") ns.add(y.difference!.n);
  }
  return ns.size === 1 ? [...ns][0]! : null;
}

/** The config a fork carries to Extract. */
export const forkState = (row: BoardRow) => ({
  fork: { submission_id: row.submission_id, track: row.submission.track, style: row.submission.report.candidate.style, base: row.submission.base, config: row.submission.config },
});
