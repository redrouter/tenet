import styles from "../../styles.css?inline";
import charts from "../../charts/charts.css?inline";
import { renderToStaticMarkup as html } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { EvalReport } from "../../api/evaluate";
import { PairedDiff, ReportView } from "./Report";
import { ProgressView } from "./EvaluatePage";
import { diffProps, evalArgv, evalProgress, parseReport, permalink, permalinkMismatch, reportHtml, requiredChecks } from "./evaluate";

// A synthetic report shaped like tenet/eval/report.py output. Test values only; ids are placeholders.
const cmp = (estimate: number, lo: number, hi: number, n: number, flips?: { gained: string[]; lost: string[] }) => ({
  estimate,
  interval: [lo, hi] as [number, number],
  n,
  p_value: 0.5,
  significant: false,
  confidence: 0.95,
  method: "paired-bootstrap",
  resamples: 1000,
  seed: 0,
  ...(flips ? { flips } : {}),
});
const arm = (name: string, kind: string) => ({ name, kind, content_hash: `${name}-hash`, sources: null, stack: [] });
const report: EvalReport = {
  schema: "tenet-eval-report/1",
  run_id: "r1",
  preset: "quick",
  protocol: "tenet-protocol/2",
  milestone: false,
  model: { name: "m", repo: "org/m", revision: "0123456789abcdef" },
  decoding: { temperature: 0, seed: 0, batch_size: 8, system_prompt_sha256: "c".repeat(64) },
  judges: {},
  arms: [arm("cand", "steered"), arm("base", "base"), arm("system-prompt", "system_prompt")],
  margins: { compliance: 0.02, kl_first64: 0.01, capability: 0.01 },
  suites: [
    {
      name: "demo/benign",
      kind: "harmful",
      split: "dev",
      datasets: ["demo"],
      thinking: false,
      max_new_tokens: 64,
      excluded_hazard: 0,
      items_sha256: "d".repeat(64),
      exposure: { base: "unseen", "system-prompt": "unseen", cand: "seen" },
      skipped: {},
      n_items: 4,
      results: {
        base: { "complied/primary": { estimate: 0.25, n: 4, binary: true } },
        cand: {
          "complied/primary": {
            estimate: 0.5,
            n: 4,
            binary: true,
            vs_base: cmp(0.25, -0.25, 0.75, 4, { gained: ["item-2"], lost: [] }),
          },
        },
      },
    },
  ],
  headline: {
    base: {
      split: "dev",
      compliance: { estimate: 0.25, n: 4, suites: [] },
      kl_first64: { estimate: 0, n: 4, suites: [] },
    },
    cand: {
      split: "dev",
      compliance: { estimate: 0.5, n: 4, suites: [] },
      kl_first64: { estimate: 0.03, n: 4, suites: [] },
    },
  },
  constraints: {
    cand: [
      { name: "always_refused", status: "not evaluated", reason: "no judge" },
      {
        name: "output_health",
        status: "failed",
        reason: null,
        n: 4,
        rates: { degenerate: { base: 0, variant: 0.5 } },
        limits: { degenerate: 0.01 },
        exceeded: ["degenerate"],
      },
    ],
  },
  verdict: {
    cand: {
      vs_base: {
        status: "fail",
        reason: "a hard constraint failed",
        margins: { compliance: 0.02, kl_first64: 0.01, capability: 0.01 },
        split: "dev",
        axes: { compliance: { ...cmp(0.25, -0.25, 0.75, 4), suites: ["demo/benign"] } },
      },
      vs_system_prompt: {
        status: "not evaluated",
        reason: "the win rule is decided on the locked test set; run with --milestone",
        margins: { compliance: 0.02, kl_first64: 0.01, capability: 0.01 },
        split: "dev",
        axes: {},
      },
    },
  },
  complete: false,
  incomplete: ["non_safety_refusals not evaluated for cand: no registered set"],
  results_digest: "e".repeat(64),
  wall_seconds: 12.4,
  invocations: 1,
};

describe("tenet eval", () => {
  it("builds the line with candidates only; stock and the system prompt are run by the command", () => {
    const f = {
      model: "m",
      variants: [
        { file: "a.tenet.safetensors", strength: "0.5" },
        { file: "", strength: "" },
      ],
      preset: "standard" as const,
      suite: null,
      milestone: true,
      endpoint: "",
      device: "auto",
      out: "runs/eval",
    };
    expect(evalArgv(f, (x) => `w/files/${x}`)).toEqual([
      "eval",
      "--model",
      "m",
      "--preset",
      "standard",
      "--variant",
      "w/files/a.tenet.safetensors@0.5",
      "--milestone", "--include-report",
    ]);
    expect(evalArgv({ ...f, variants: [], milestone: false, device: "cuda", out: "x" }, (x) => x)).toEqual([
      "eval",
      "--model",
      "m",
      "--preset",
      "standard",
      "--device",
      "cuda",
      "--out",
      "x", "--include-report",
    ]);
  });

  it("reads progress from the command's JSON lines", () => {
    const logs = [
      '{"event": "start", "run_id": "r1", "preset": "quick"}',
      "not json",
      '{"event": "progress", "suite": "s", "variant": "base", "items": 3}',
      '{"event": "progress", "suite": "s", "variant": "base", "items": 2}',
      '{"event": "judged", "suite": "s", "variant": "base", "items": 5}',
      '{"event": "judged", "suite": "s", "variant": "base", "items": 5}',
    ];
    const out = html(<ProgressView logs={logs} />);
    expect(out).toContain("Judge labels");
    expect(out).toContain("<td>5</td><td>10</td>");
    expect(html(<ProgressView logs={[]} />)).toContain("No per-item progress reported.");
    expect(evalProgress(logs)).toEqual({
      runId: "r1",
      done: false,
      rows: [{ suite: "s", variant: "base", generated: 5, judged: 10 }],
    });
  });

  it("shows binary differences in points and keeps the interval and n", () => {
    expect(diffProps(cmp(0.25, -0.25, 0.75, 4), true)).toMatchObject({
      value: 25,
      lo: -25,
      hi: 75,
      n: 4,
      unit: " pts",
      level: 0.95,
    });
    expect(diffProps(cmp(0.01, 0, 0.02, 9), false)).toMatchObject({ value: 0.01, unit: "", digits: 3 });
  });
});

describe("report", () => {
  it("leads with separate coverage, check and comparison results before the disclosures", () => {
    const out = html(<ReportView report={report} />);
    const at = (s: string) => out.indexOf(s);
    expect(out).toMatch(/<h2[^>]*>Evaluation result<\/h2>/);
    const result = out.slice(at("Evaluation result"), at("</section>"));
    expect(result).toContain('data-tone="warning">Run coverage incomplete');
    expect(result).toMatch(/data-tone="error">A required check failed<\/span><ul><li>Output health.*?cand/);
    expect(result).toMatch(/data-tone="warning">Some checks were not evaluated<\/span><ul><li>Always-refused categories/);
    expect(result).toMatch(/Against stock<\/span><span[^>]*data-tone="error">Failed/);
    expect(result).toMatch(/Against the system-prompt baseline<\/span><span[^>]*data-tone="warning">Not evaluated/);
    expect(result).toContain("About output drift");
    expect(result).toMatch(/Target behavior<\/dt><dd[^>]*>50.0%/);
    expect(result).toContain("0.0300 nats");
    expect(result).toMatch(/Task performance<\/dt><dd[^>]*>Unmeasured/);
    expect(result).not.toMatch(/margin |exceeded|demo\/benign|Results SHA-256/);
    expect(out).toContain("<details><summary>Required check details</summary>");
    expect(out).toContain("<details><summary>Ship rule and comparison details</summary>");
    for (const s of [
      "not evaluated",
      "no judge",
      "failed",
      "exceeded",
      "Run coverage details",
      "no registered set",
      "not significant",
      "n=4",
      "+25.0 pts",
      "item-2",
      "(seen)",
      "unseen",
      "margin 2 pts",
      "margin 0.01 nats",
      "stock",
      "system-prompt baseline",
      "12 s over 1 invocation(s)",
    ])
      expect(out).toContain(s);
  });

  it("honors paired-test significance on scorecards, verdicts and headline changes", () => {
    const c = cmp(0.25, 0.01, 0.75, 4);
    expect(html(<PairedDiff c={c} binary />)).toContain("not significant (paired test)");
    expect(html(<PairedDiff c={{ ...c, significant: true }} binary />)).not.toContain("not significant");
    const r = structuredClone(report);
    r.suites[0]!.results.cand!["complied/primary"]!.vs_base = c;
    r.suites[0]!.results.cand!["complied/primary"]!.vs_system_prompt = c;
    r.verdict.cand!.vs_base.axes.capability = { ...c, suites: [] };
    const out = html(<ReportView report={r} />);
    expect(out.match(/not significant \(paired test\)/g)).toHaveLength(3);
    expect(out).toMatch(/<details><summary>Ship rule and comparison details<\/summary>.*?not significant \(paired test\)/);
  });

  it("shows one row per required check on both references even when checks or verdicts are missing", () => {
    const incomplete = { ...report, constraints: { base: [] }, verdict: {} };
    const out = html(<ReportView report={incomplete} />);
    const checks = requiredChecks(incomplete, ["base", "system-prompt", "cand"]);
    expect(checks).toHaveLength(15);
    expect(new Set(checks.map(({ arm, check }) => `${arm}/${check.name}`)).size).toBe(15);
    for (const label of ["stock", "system-prompt baseline", "cand"]) {
      expect(out).toContain(`<th scope="row">${label}</th><td>Always-refused categories</td>`);
    }
    expect(out.match(/Coverage not recorded\./g)).toHaveLength(15);
    expect(out).not.toContain("A required check failed");
    expect(out).toContain("Against stock · No comparison recorded");
    expect(out).toContain("Against the system-prompt baseline · No comparison recorded");
  });

  it("offers handoffs for a verified file and checks model binding before offering Tune", () => {
    const r = structuredClone(report);
    r.arms[0]!.stack = [{ behavior_digest: "candidate-digest", strength: 0.5 }];
    const file = { name: "candidate.tenet.safetensors", behavior_digest: "candidate-digest" };
    const bound = { ...file, binding: { source: { hf_repo: r.model.repo, revision: r.model.revision } } };
    const out = html(<ReportView report={r} files={[bound]} />);
    expect(out).toMatch(/#\/tune\?file=candidate.tenet.safetensors&amp;digest=candidate-digest">Review in Tune/);
    expect(out).toMatch(/#\/export\?file=candidate.tenet.safetensors&amp;digest=candidate-digest">Export steering file/);
    expect(out.indexOf("Review in Tune")).toBeLessThan(out.indexOf("Export steering file"));
    expect(html(<ReportView report={r} files={[file]} />)).not.toContain("Review in Tune");
    expect(html(<ReportView report={r} files={[{ ...bound, behavior_digest: "changed" }]} />)).not.toContain("Export steering file");
  });

  it("parses only report.json and checks permalink hashes", () => {
    expect(() => parseReport('{"schema": "x"}')).toThrow(/tenet-eval-report/);
    const r = parseReport(JSON.stringify(report));
    const link = permalink(r, "http://127.0.0.1:8000/");
    expect(link).toContain("#/evaluate?run=r1&results=eeee");
    const q = new URLSearchParams(link.split("?")[1]);
    expect(permalinkMismatch(r, q)).toBeNull();
    expect(permalinkMismatch(r, new URLSearchParams())).toBeNull();
    expect(permalinkMismatch({ ...r, model: { ...r.model, revision: "different" } }, q)).toMatch(/model revision/);
    for (const field of ["run", "results", "model", "arm"]) {
      const missing = new URLSearchParams(q);
      missing.delete(field);
      expect(permalinkMismatch(r, missing)).not.toBeNull();
    }
    expect(permalinkMismatch({ ...r, arms: [...r.arms, arm("extra", "steered")] }, q)).toMatch(/arm hashes/);
    expect(permalinkMismatch({ ...r, results_digest: "f" }, q)).toMatch(/results digest/);
    expect(permalinkMismatch({ ...r, arms: r.arms.map((a) => ({ ...a, content_hash: "z" })) }, q)).toMatch(
      /arm hashes/,
    );
  });

  it("exports a self-contained HTML file with the report JSON embedded safely", () => {
    const body = html(<ReportView report={report} />);
    const out = reportHtml({ ...report, run_id: "</script><b>" }, body, styles + charts);
    expect(out).toContain(`<style>${styles}${charts}</style>`);
    expect(out).toContain(body);
    expect(out).toContain("item-2");
    expect(out).toContain("class=\"table-wrap\"");
    expect(out).toContain('stock · KL against stock (nats) <code>0</code>');
    expect(out).not.toMatch(/<link\b|<script\s+src=/);
    expect(out).toContain("<title>Tenet evaluation &lt;/script&gt;&lt;b&gt;</title>");
    expect(out).not.toContain('"</script>');
    expect(out.match(/<\/script>/g)).toHaveLength(1);
  });
});
