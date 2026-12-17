import { renderToStaticMarkup as html } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { DistillSummary } from "../../api/commands";
import { DistillSummaryView } from "./Distill";
import { distillArgv, formatSeconds, formProblems, stepsFromLog, type DistillForm } from "./distillForm";
import { LossChart, lossPaths } from "./LossChart";

const form: DistillForm = {
  model: "qwen3-0.6b", stack: [{ path: "a.tenet.safetensors", strength: "0.8" }, { path: "b c.tenet.safetensors", strength: "" }, { path: " ", strength: "1" }],
  pool: "pool.jsonl", out: "runs/d1", device: "auto", rank: "8", steps: "20",
};

describe("distill form", () => {
  it("builds the exact tenet distill argv", () => {
    expect(distillArgv(form)).toEqual([
      "distill", "--model", "qwen3-0.6b", "--stack", "a.tenet.safetensors@0.8", "--stack", "b c.tenet.safetensors",
      "--pool", "pool.jsonl", "--out", "runs/d1", "--rank", "8", "--steps", "20",
    ]);
    expect(distillArgv({ ...form, device: "cuda:1" })).toEqual([...distillArgv(form), "--device", "cuda:1"]);
    expect(formProblems(form)).toEqual([]);
  });

  it("names what is missing", () => {
    const bad = { ...form, model: "", stack: [{ path: "x", strength: "lots" }], rank: "0", steps: "1.5", pool: "", out: "" };
    expect(formProblems(bad)).toHaveLength(6);
  });

  it("reads measured steps from the job log and skips everything else", () => {
    const step = (n: number, loss: number) => JSON.stringify({ event: "distill_step", step: n, teacher_kl: loss / 2, base_kl: loss / 4, loss, gpu_seconds: 0 });
    const lines = ["loading", step(2, 0.5), JSON.stringify({ event: "teacher_compiled" }), "{not json", step(1, 0.9), step(2, 0.5), JSON.stringify({ event: "distill_step", step: 3, loss: "x" })];
    expect(stepsFromLog(lines)).toEqual([
      { step: 1, loss: 0.9, teacher_kl: 0.45, base_kl: 0.225 },
      { step: 2, loss: 0.5, teacher_kl: 0.25, base_kl: 0.125 },
    ]);
    expect([formatSeconds(12.34), formatSeconds(90), formatSeconds(7200)]).toEqual(["12.3 s", "1.5 min", "2.00 h"]);
  });
});

describe("distill views", () => {
  const steps = [{ step: 1, loss: 1, teacher_kl: 0.5, base_kl: 0.5 }, { step: 2, loss: 0.5, teacher_kl: 0.25, base_kl: 0.25 }];

  it("draws one path per series on a zero-based scale", () => {
    const { paths, maxY, maxStep } = lossPaths(steps);
    expect([paths.length, maxY, maxStep]).toEqual([3, 1, 2]);
    expect(paths[0]).toMatch(/^M[\d.]+,[\d.]+L/);
    const out = html(<LossChart steps={steps} pool="pool.jsonl" total={4} />);
    for (const s of ["2 of 4 steps", "pool.jsonl", "teacher divergence (target prompts)", "base divergence (benign prompts)",
      '<th scope="row">2</th><td>0.5</td><td>0.25</td><td>0.25</td>']) expect(out).toContain(s);
    expect(html(<LossChart steps={[]} pool={null} total={null} />)).toContain("No loss recorded yet");
  });

  it("shows the measured summary, the adapter digest and why no repaired file exists", () => {
    const summary: DistillSummary = {
      experimental: true, steps: 2, losses: steps, gpu_seconds: 0, gpu_time_method: "cpu_no_gpu", elapsed_seconds: 3.5,
      adapter_digest: "sha256:" + "a".repeat(64), adapter_config_digest: "sha256:" + "b".repeat(64), teacher_stack_digests: ["sha256:" + "c".repeat(64)],
      application: "base_plus_adapter_without_steering", repaired_file: null, repair_status: "repair is unavailable",
    };
    expect(html(<DistillSummaryView summary={{ ...summary, gpu_seconds: null, gpu_time_method: "unmeasured" }} job={null} out={null} />)).toContain("Unmeasured");
    const out = html(<DistillSummaryView summary={summary} job={null} out="runs/d1/" />);
    for (const s of ["3.5 s", "no GPU used", "a".repeat(64), "not produced: repair is unavailable", "runs/d1/adapter/adapter_model.safetensors"]) expect(out).toContain(s);
  });
});
