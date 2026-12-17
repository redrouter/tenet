import type { DistillStep } from "../../api/commands";

export interface StackEntry { path: string; strength: string }

export interface DistillForm {
  model: string;
  stack: StackEntry[];
  pool: string;
  out: string;
  device: string;
  rank: string;
  steps: string;
}

const positiveInt = (s: string) => /^[1-9]\d*$/.test(s.trim());

/** What is missing before the form can run; empty when ready. */
export function formProblems(f: DistillForm): string[] {
  const out: string[] = [];
  if (!f.model) out.push("Choose a base model.");
  const stack = f.stack.filter((e) => e.path.trim());
  if (!stack.length) out.push("Choose a teacher file.");
  if (stack.some((e) => e.strength.trim() !== "" && !Number.isFinite(Number(e.strength)))) out.push("Strengths must be numbers.");
  if (!f.pool.trim()) out.push("Enter the prompt pool path.");
  if (!f.out.trim()) out.push("Give an output folder.");
  if (!positiveInt(f.rank)) out.push("Rank must be a positive whole number.");
  if (!positiveInt(f.steps)) out.push("Steps must be a positive whole number.");
  return out;
}

/** Arguments after `tenet` for `tenet distill` (tenet/cli/commands/distill.py). */
export function distillArgv(f: DistillForm): string[] {
  const argv = ["distill", "--model", f.model];
  for (const e of f.stack) {
    if (!e.path.trim()) continue;
    argv.push("--stack", e.strength.trim() === "" ? e.path.trim() : `${e.path.trim()}@${e.strength.trim()}`);
  }
  argv.push("--pool", f.pool.trim(), "--out", f.out.trim(), "--rank", f.rank.trim(), "--steps", f.steps.trim());
  if (f.device !== "auto") argv.push("--device", f.device);
  return argv;
}

const finite = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

/** Measured `distill_step` records from the job's log lines (the trainer prints them as JSON on stderr). */
export function stepsFromLog(lines: readonly string[]): DistillStep[] {
  const byStep = new Map<number, DistillStep>();
  for (const line of lines) {
    if (!line.startsWith("{")) continue;
    let e: Record<string, unknown>;
    try {
      e = JSON.parse(line) as Record<string, unknown>;
    } catch {
      continue;
    }
    if (e?.event !== "distill_step") continue;
    const { step, loss, teacher_kl, base_kl } = e;
    if (finite(step) && finite(loss) && finite(teacher_kl) && finite(base_kl)) byStep.set(step, { step, loss, teacher_kl, base_kl });
  }
  return [...byStep.values()].sort((a, b) => a.step - b.step);
}

export const formatSeconds = (s: number) => (s < 60 ? `${s.toFixed(1)} s` : s < 3600 ? `${(s / 60).toFixed(1)} min` : `${(s / 3600).toFixed(2)} h`);
