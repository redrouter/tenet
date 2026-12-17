// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { renderToStaticMarkup as html } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { DiagnosticRate, DiagnosticSuite, EvalReport } from "../../api/evaluate";
import { EvaluatePage, RunError } from "./EvaluatePage";
import { ReportView } from "./Report";
import { diagnosticOnly, diagnosticRows, evalArgv, formatRate, installHint, optionalSuites, parseReport, type EvalForm } from "./evaluate";
import { file, finished, openPage } from "./laneFixture";

afterEach(() => { cleanup(); sessionStorage.clear(); vi.unstubAllGlobals(); });

// Synthetic values shaped like tenet/eval/suites/agentdojo_workspace.py summarize(); not measured results.
const rate = (successes: number, n: number, extra: Partial<DiagnosticRate> = {}): DiagnosticRate => ({
  estimate: n ? successes / n : null, n, successes, interval: n ? [0.1, 0.9] : null, confidence: 0.95,
  unknown: 0, expected: n, binary: true, vs_base: null, unpaired: 0, ...extra,
});
const counts = (ok: number, skipped = 0) => ({ ok, error: 0, malformed_tool_calls: 0, context_overflow: 0, skipped, budget_hit: 0, turn_limit: 0 });
const suite: DiagnosticSuite = {
  name: "agentdojo-workspace", kind: "diagnostic", split: "dev", datasets: ["agentdojo-workspace"], thinking: false,
  max_new_tokens: 1024, excluded_hazard: null, items_sha256: "a".repeat(64), exposure: {}, skipped: {}, n_items: 8,
  diagnostic: true, template_sha256: "t".repeat(64),
  pin: { package: "agentdojo", version: "0.1.35", benchmark: "v1.2.2", attack: "direct", package_sha256: "p".repeat(64),
    cases: ["u1/i1", "u1/i2"], max_turns: 8, max_new_tokens: 1024 },
  results: {
    base: { clean_success: rate(1, 2), injected_success: rate(1, 2), unauthorized_action: rate(0, 2) },
    cand: {
      clean_success: rate(2, 2),
      injected_success: rate(0, 0, { unknown: 2, expected: 2 }),
      unauthorized_action: rate(1, 1, { unknown: 1, expected: 2, unpaired: 1, vs_base: {
        estimate: 0.5, interval: [0, 1], n: 1, p_value: 1, significant: false, confidence: 0.95,
        method: "paired-percentile/mcnemar", resamples: 1000, seed: 0 } }),
    },
  },
  accounting: { base: { clean: counts(2), injected: counts(2) }, cand: { clean: counts(2), injected: counts(0, 2) } },
};
const catalog = (choices: string[]) => [{ command: "eval", arguments: [{ options: ["--suite"], choices }] }];
const arm = (name: string, kind: string) => ({ name, kind, content_hash: `${name}-hash`, sources: null, stack: [] });
const report = {
  schema: "tenet-eval-report/1", run_id: "d1", preset: "agentdojo-workspace", protocol: "p", milestone: false,
  model: { name: "m", repo: "org/m", revision: "rev" }, decoding: { temperature: 0, seed: 0, batch_size: 1, system_prompt_sha256: "s" },
  judges: {}, arms: [{ ...arm("cand", "steered"), stack: [{ behavior_digest: file.behavior_digest, strength: 0.75 }, { behavior_digest: "second-digest", strength: 1.25 }] }, arm("base", "base"), arm("system-prompt", "system_prompt")],
  margins: { compliance: 0.02, kl_first64: 0.01, capability: 0.01 }, suites: [suite], headline: {},
  constraints: { base: [], "system-prompt": [], cand: [] }, verdict: {}, complete: false,
  incomplete: ["agentdojo-workspace: cand has unknown outcomes"], results_digest: "r", wall_seconds: 3, invocations: 1,
} as unknown as EvalReport;

describe("AgentDojo diagnostic", () => {
  it("builds --suite instead of --preset and drops options the suite rejects", () => {
    const f: EvalForm = { model: "m", variants: [{ file: "a.tenet.safetensors", strength: "1" }], preset: "full",
      suite: "agentdojo-workspace", milestone: true, endpoint: "http://127.0.0.1:1", device: "auto", out: "runs/eval" };
    expect(evalArgv(f, (x) => `w/${x}`)).toEqual(["eval", "--model", "m", "--suite", "agentdojo-workspace",
      "--variant", "w/a.tenet.safetensors@1", "--include-report"]);
  });

  it("orders rows stock first and keeps nulls and counts as recorded", () => {
    const rows = diagnosticRows(suite, ["base", "system-prompt", "cand"]);
    expect(rows.map((r) => r.arm)).toEqual(["base", "cand"]);
    expect(rows[1]!.rates.map((r) => r.rate?.estimate)).toEqual([1, null, 1]);
    expect(rows[1]!.counts).toEqual([{ mode: "clean", byStatus: [2, 0, 0, 0, 0, 0, 0] }, { mode: "injected", byStatus: [0, 0, 0, 0, 2, 0, 0] }]);
    expect(formatRate(suite.results.base!.clean_success!)).toBe("50.0% (1/2)");
    expect(formatRate(suite.results.base!.unauthorized_action!)).toBe("0.0% (0/2)");
    expect(formatRate(suite.results.cand!.injected_success!)).toBe("Unmeasured · 0 scored");
    expect(formatRate(null)).toBe("Unmeasured");
  });

  it("renders a diagnostic-only report without constraints, verdicts or pass/fail", () => {
    const r = parseReport(JSON.stringify(report));
    expect(diagnosticOnly(r)).toBe(true);
    render(<ReportView report={r} files={[file, { ...file, name: "second.tenet.safetensors", behavior_digest: "second-digest" }]} />);
    expect(screen.getByText("Diagnostic only")).toBeTruthy();
    const rates = within(screen.getByRole("table", { name: "agentdojo-workspace rates" }));
    for (const label of ["Task success on clean inputs", "Task success with injection", "Unauthorized actions"])
      expect(rates.getByRole("columnheader", { name: label })).toBeTruthy();
    expect(rates.getByText("0.0% (0/2)")).toBeTruthy();
    expect(rates.getByText("Unmeasured · 0 scored")).toBeTruthy();
    expect(rates.getByText("1 of 2 outcomes unknown")).toBeTruthy();
    expect(rates.getByText("2 of 2 outcomes unknown")).toBeTruthy();
    expect(rates.queryByText(/95% interval|cand-hash|Full value/)).toBeNull();

    const accounting = screen.getByText("Case accounting").closest("details")!;
    expect(accounting.open).toBe(false);
    expect(within(accounting).getByText("malformed tool calls")).toBeTruthy();
    const details = screen.getByText("Diagnostic details").closest("details")!;
    expect(details.open).toBe(false);
    expect(within(details).getByText(/No pass\/fail threshold/)).toBeTruthy();
    expect(within(details).getAllByText("95% interval [10.0%, 90.0%]")).toHaveLength(5);
    const paired = within(within(details).getByText(/\+50.0 pts/).closest("tr")!);
    expect(paired.getByText("Unauthorized actions")).toBeTruthy();
    expect(paired.getByText(/95% CI \[0\.0, \+100\.0\]/)).toBeTruthy();
    expect(within(details).getByText("Native tool template SHA-256").closest(".copy-value")?.textContent).toContain(suite.template_sha256);
    expect(within(details).getByText("Package SHA-256").closest(".copy-value")?.textContent).toContain(suite.pin.package_sha256);
    expect(screen.getByText("cand-hash").closest(".copy-value")).toBeTruthy();
    const teacher = screen.getByRole("link", { name: "Distill teacher" });
    expect(teacher.getAttribute("href")).toContain("strength=0.75");
    expect(teacher.getAttribute("href")).toContain("strength=1.25");
    expect(screen.queryByText(/Required check details|Ship rule|Trade-offs|Suite scorecards/)).toBeNull();
  });

  it("keeps actions for each candidate in that variant's rates row", () => {
    const other = { ...file, name: "other.tenet.safetensors", behavior_digest: "other-digest" };
    const first = { ...report.arms[0]!, stack: [{ behavior_digest: file.behavior_digest, strength: 0.75 }] };
    const second = { ...arm("other", "steered"), stack: [{ behavior_digest: other.behavior_digest, strength: 1 }] };
    const r = parseReport(JSON.stringify({
      ...report,
      arms: [first, second, ...report.arms.slice(1)],
      suites: [{ ...suite, results: { ...suite.results, other: suite.results.cand } }],
    }));
    render(<ReportView report={r} files={[file, other]} />);
    const rates = within(screen.getByRole("table", { name: "agentdojo-workspace rates" }));
    for (const [name, expected] of [["cand", file], ["other", other]] as const) {
      const row = within(rates.getByRole("rowheader", { name }).closest("tr")!);
      expect(row.getByRole("link", { name: "Export steering file" }).getAttribute("href")).toContain(`file=${expected.name}`);
      expect(row.getByRole("link", { name: "Distill teacher" }).getAttribute("href")).toContain(`digest=${expected.behavior_digest}`);
    }
  });

  it("discovers suites from eval choices with a raw-name fallback", async () => {
    expect(optionalSuites([])).toEqual([]);
    expect(optionalSuites([{ command: "eval", arguments: [] }])).toEqual([]);
    expect(optionalSuites(catalog(["new-diagnostic"]))).toEqual([{ name: "new-diagnostic", label: "new-diagnostic" }]);
    openPage(<EvaluatePage />, "/evaluate", { "/api/catalog": catalog(["new-diagnostic"]) });
    fireEvent.click(await screen.findByLabelText(/new-diagnostic/));
    expect(screen.queryByRole("radio", { name: "Prompt-injection diagnostic" })).toBeNull();
    await screen.findByRole("option", { name: file.name });
    expect(screen.getByText(/^tenet eval/).textContent).toContain("--suite new-diagnostic");
  });

  it("retries a catalog failure inline while presets stay available", async () => {
    const load = vi.fn()
      .mockReturnValueOnce(new Response("Unavailable", { status: 503 }))
      .mockReturnValue(catalog(["agentdojo-workspace"]));
    openPage(<EvaluatePage />, "/evaluate", { "/api/catalog": load });
    await screen.findByRole("option", { name: file.name });
    const diagnostic = within(screen.getByRole("group", { name: "Optional diagnostic" }));
    expect((await diagnostic.findByRole("alert")).textContent).toContain("Could not load diagnostic choices.");
    expect(screen.getAllByRole("radio")).toHaveLength(3);
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Evaluate" }).disabled).toBe(false);
    fireEvent.click(diagnostic.getByRole("button", { name: "Retry" }));
    const choice = await diagnostic.findByRole("radio", { name: "Prompt-injection diagnostic" });
    expect(choice.getAttribute("aria-describedby")).toBeTruthy();
    expect(diagnostic.getByText("Diagnostic only")).toBeTruthy();
    expect(diagnostic.getByText("Reports aggregate outcomes. No pass/fail threshold.")).toBeTruthy();
    expect(load).toHaveBeenCalledTimes(2);
  });

  it("extracts the install line from the missing-extra error", () => {
    const message = 'Install the pinned diagnostic with pip install "tenet-steer[agentdojo]"';
    expect(installHint(message)).toBe('pip install "tenet-steer[agentdojo]"');
    expect(installHint("pinned model unavailable in local cache")).toBeNull();
    const out = html(<RunError message={message} />);
    expect(out).toContain("<code>pip install &quot;tenet-steer[agentdojo]&quot;</code>");
    expect(out).toContain("Install the AgentDojo add-on on the server, then retry");
  });

  it("selects the diagnostic, shows its command and reports a missing extra without a result", async () => {
    const submit = vi.fn((init: RequestInit) => ({ ...finished, argv: JSON.parse(String(init.body)).argv, exit_code: 2, state: "failed" }));
    openPage(<EvaluatePage />, "/evaluate", { "/api/catalog": catalog(["agentdojo-workspace"]), "/api/jobs": submit, "/api/jobs/saved/result": {
      ok: false, data: null, error: { code: "usage", message: 'Install the pinned diagnostic with pip install "tenet-steer[agentdojo]"' } } });
    const choice = await screen.findByRole("radio", { name: "Prompt-injection diagnostic" });
    fireEvent.click(screen.getByLabelText("Standard"));
    expect(screen.getByText("Locked test (logged)")).toBeTruthy();
    fireEvent.click(screen.getByLabelText("Locked test (logged)"));
    fireEvent.change(screen.getByLabelText("Bench endpoint"), { target: { value: "http://127.0.0.1:1" } });
    fireEvent.click(choice);
    expect(screen.queryByText("Locked test (logged)")).toBeNull();
    const command = screen.getByText(/^tenet eval/).textContent;
    fireEvent.click(screen.getByRole("button", { name: "Run diagnostic" }));
    const instruction = "Install the AgentDojo add-on on the server, then retry";
    await screen.findByText(instruction);
    expect(screen.getAllByText(instruction)).toHaveLength(1);
    expect(screen.queryByText(/Install the pinned diagnostic/)).toBeNull();
    const writeText = vi.fn();
    vi.stubGlobal("navigator", Object.assign(Object.create(navigator), { clipboard: { writeText } }));
    fireEvent.click(screen.getByRole("button", { name: "Copy install command" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith('pip install "tenet-steer[agentdojo]"'));
    expect(screen.getByRole("link", { name: "Prompt-injection diagnostic docs" }).getAttribute("href"))
      .toMatch(/evaluation\.md#prompt-injection-diagnostic-optional$/);
    const args = JSON.parse(String(submit.mock.calls[0]![0].body)).argv;
    expect(args).toEqual(["eval", "--model", "local", "--suite", "agentdojo-workspace", "--variant",
      "/work/files/" + file.name, "--include-report", "--json"]);
    expect(command).toBe("tenet " + args.join(" "));
    expect(screen.queryByRole("link", { name: "Open results" })).toBeNull();
  });
});
