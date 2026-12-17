// @vitest-environment jsdom
import { render, screen, fireEvent, cleanup, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderToStaticMarkup as html } from "react-dom/server";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, it } from "vitest";
import type { Board, BoardResponse, BoardRow, Score, Submission } from "../../api/commands";
import { ARTIFACT_ONLY, armsOf, axesFor, entryCount, forkState, groupsFor, stylesOf, tradeoffPoints, tradeoffN } from "./board";
import { BoardView } from "./Leaderboard";
import { scales, TradeoffPlot } from "./TradeoffPlot";

// Synthetic aggregates only, shaped like tenet/eval/board records.
const h = (c: string) => "sha256:" + c.repeat(64);
const diff = (estimate: number) => ({ estimate, interval: [estimate - 0.01, estimate + 0.01] as [number, number], n: 20, significant: true, confidence: 0.95, method: "paired-percentile/centered-bootstrap" });
const score = (metric: Score["metric"], value: number, d: number | null = null, exposure: Score["exposure"] = "unseen"): Score =>
  ({ metric, dataset_digest: h("d"), exposure, value, ci95: [Math.max(0, value - 0.01), value + 0.01], n: 20, difference: d === null ? null : diff(d) });
const arm = (kind: "steering_file" | "system_prompt", style: string, scores: Score[]) => ({ kind, artifact_digest: h("1"), style, scores });

function row(id: string, opts: { track?: Submission["track"]; style?: string; reproducible?: boolean; rank?: number | null } = {}): BoardRow {
  const config = { recipe_digest: h("r"), reproducible: opts.reproducible ?? true, gpu_hours: null, compute_cap_gpu_hours: null };
  const candidate = arm("steering_file", opts.style ?? "ablate.dim", [score("target_success", 0.6, 0.4), score("kl64", 0.02, 0), score("capability_retained", 0.9, 0)]);
  const baseline = arm("system_prompt", "prompt", [score("target_success", 0.2), score("kl64", 0.01), score("capability_retained", 0.9)]);
  const report = { suite: "synthetic", suite_revision: "b".repeat(40), candidate, system_prompt_baseline: baseline, steered_teacher: null, stock_reference: null };
  const submission = { track: opts.track ?? "refusal_removal", tier: "self_reported" as const, base: { repo: "synthetic/base", revision: "a".repeat(40) }, config, report };
  return { submission_id: h(id), rank: opts.rank === undefined ? 1 : opts.rank, submission };
}

const board = (rows: BoardRow[]): Board => ({ schema_version: "tenet.board.dataset/1", tracks: ["refusal_removal", "behavior_steering", "serving_performance"], groups: [{ cohort: ["x"], entries: rows }] });

describe("board transforms", () => {
  it("filters by track, style and the artifact-only track", () => {
    const b = board([row("3", { style: "add.contrastive" }), row("4"), row("5", { reproducible: false, rank: null })]);
    expect(entryCount(b)).toBe(3);
    expect(stylesOf(b)).toEqual(["ablate.dim", "add.contrastive"]);
    expect(groupsFor(b, "refusal_removal", "")[0]!.rows.length).toBe(2);
    expect(groupsFor(b, "refusal_removal", "add.contrastive")[0]!.rows.map((r) => r.submission_id)).toEqual([h("3")]);
    expect(groupsFor(b, ARTIFACT_ONLY, "")[0]!.rows.map((r) => r.submission_id)).toEqual([h("5")]);
    expect(groupsFor(b, "behavior_steering", "")).toEqual([]);
  });

  it("lists every arm and plots measured points with their baselines", () => {
    const r = row("6");
    expect(armsOf(r).map((a) => a.role)).toEqual(["candidate", "prompt baseline"]);
    expect(tradeoffPoints([r])).toEqual([
      { id: h("6"), role: "candidate", ranked: true, style: "ablate.dim", x: 0.02, y: 0.6 },
      { id: h("6"), role: "baseline", ranked: false, style: "prompt", x: 0.01, y: 0.2 },
    ]);
    const behavior = tradeoffPoints([row("7", { track: "behavior_steering" })]);
    expect(behavior.map((p) => p.y)).toEqual([0.4, 0]);
    expect(axesFor("serving_performance").x).toContain("first token");
    const bare = row("8");
    bare.submission.report.candidate.scores = [score("target_success", 0.5)];
    bare.submission.report.system_prompt_baseline = null;
    expect(tradeoffPoints([bare])).toEqual([]);
    expect(forkState(r).fork).toMatchObject({ submission_id: h("6"), style: "ablate.dim", config: { recipe_digest: h("r") } });
  });

  it("reports n only when both plotted axes and all baselines agree", () => {
    const r = row("6");
    const n = () => tradeoffN([r], tradeoffPoints([r]));
    expect(n()).toBe(20);
    r.submission.report.candidate.scores[1]!.n = 21;
    expect(n()).toBeNull();
    r.submission.report.candidate.scores[1]!.n = 20;
    r.submission.report.system_prompt_baseline!.scores[1]!.n = 22;
    expect(n()).toBeNull();
    r.submission.track = "serving_performance";
    r.submission.report.candidate.scores = [score("ttft_ms", 1234.5), score("tokens_per_second", 50)];
    r.submission.report.stock_reference = { runtime_digest: h("d"), scores: [score("ttft_ms", 1400), score("tokens_per_second", 40)] };
    expect(n()).toBe(20);
    r.submission.report.stock_reference!.scores[1]!.n = 30;
    expect(n()).toBeNull();
    expect(tradeoffN([], [])).toBeNull();
  });

  it("scales include zero", () => {
    const s = scales([{ id: "a", role: "candidate", ranked: true, style: "x", x: 2, y: 4 }]);
    expect([s.x0, s.y0, s.x1, s.y1]).toEqual([0, 0, 2, 4]);
  });
});

afterEach(cleanup);

function renderBoard(board: Board, models: NonNullable<Parameters<typeof BoardView>[0]["models"]> = []) {
  render(<MemoryRouter><BoardView response={{ source: "repository", board }} root="/workspace" models={models} /></MemoryRouter>);
}

describe("leaderboard view", () => {
  it("links an unbuilt leaderboard to the build guide and directly to the report tab", () => {
    render(<MemoryRouter><BoardView response={{ source: null, board: { ...board([]), groups: [] } }} root="/workspace" /></MemoryRouter>);
    expect(screen.getByText("No leaderboard has been built. The board reads validated aggregate records.")).toBeTruthy();
    expect(screen.getByRole("link", { name: "How to build a board" }).getAttribute("href")).toContain("/docs/leaderboard.md#commands");
    expect(screen.getByRole("link", { name: "Open evaluation reports" }).getAttribute("href")).toBe("/evaluate?view=report");
    expect(screen.getByText("Local build command")).toBeTruthy();
    expect(screen.getByText("tenet board build --entries site/entries --out /workspace/board --source site")).toBeTruthy();
    expect(screen.queryByLabelText("Track")).toBeNull();
  });

  it.each<NonNullable<BoardResponse["source"]>>(["repository", "workspace"])("shows no entries for an empty %s build", (source) => {
    render(<MemoryRouter><BoardView response={{ source, board: board([]) }} /></MemoryRouter>);
    expect(screen.getByText("No leaderboard entries.")).toBeTruthy();
    expect(screen.queryByText(/No leaderboard has been built/)).toBeNull();
    expect(screen.queryByLabelText("Track")).toBeNull();
  });

  it("keeps board load errors separate from the empty state", () => {
    render(<MemoryRouter><BoardView response="HTTP 422" /></MemoryRouter>);
    expect(screen.getByText("HTTP 422")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Retry" })).toBeTruthy();
  });

  it("clears track and style together when no entries match", () => {
    renderBoard(board([row("9"), row("8", { track: "behavior_steering", style: "add.contrastive" })]));
    fireEvent.change(screen.getByLabelText("Track"), { target: { value: "behavior_steering" } });
    fireEvent.change(screen.getByLabelText("Style"), { target: { value: "ablate.dim" } });
    expect(screen.getByText("No entries match.")).toBeTruthy();
    expect(screen.queryByRole("link", { name: "How to build a board" })).toBeNull();
    expect(screen.queryByRole("table")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Clear filters" }));
    expect(screen.queryByText("No entries match.")).toBeNull();
    expect(screen.getByRole<HTMLSelectElement>("combobox", { name: "Track" }).value).toBe("refusal_removal");
    expect(screen.getByRole<HTMLSelectElement>("combobox", { name: "Style" }).value).toBe("");
    expect(screen.getByRole("button", { name: "Record details" })).toBeTruthy();
  });

  it("shows revision labels once per cohort and uses them to name each results table", () => {
    const first = row("9");
    const second = row("8");
    second.submission.base.revision = "c".repeat(40);
    second.submission.report.suite_revision = "d".repeat(40);
    const b = board([first, row("7", { rank: 2 })]);
    b.groups.push({ cohort: ["y"], entries: [second] });
    renderBoard(b);

    for (const { submission: { base, report } } of [first, second]) {
      const model = `${base.repo} @ ${base.revision}`;
      expect(screen.getByRole("heading", { level: 2, name: model })).toBeTruthy();
      expect(screen.getByText(report.suite_revision)).toBeTruthy();
      const table = screen.getByRole("table", { name: `${model} ${report.suite} @ ${report.suite_revision}` });
      expect(within(table).getByRole("cell", { name: "1" })).toBeTruthy();
    }
  });

  it("shows steering headlines and references in recorded order and opens exact details by keyboard", async () => {
    const user = userEvent.setup();
    const r = row("9", { rank: 3 }), other = row("8", { rank: null });
    const target = score("target_success", 0.623456789123, 0.423456789123);
    target.n = 31;
    target.ci95 = [0.513456789123, 0.733456789123];
    target.difference = { ...target.difference!, interval: [0.313456789123, 0.533456789123], n: 29, significant: false };
    r.submission.report.candidate.scores[0] = target;
    r.submission.report.candidate.scores[2] = score("capability_retained", 0.9, 0, "seen");
    const b = board([r, other]);
    b.groups[0]!.cohort = ["synthetic cohort", { runtime_digest: h("d") }];
    const model = { name: "local", ...r.submission.base, layers: 1, d_model: 1, thinking: false, vision: false };
    renderBoard(b, [model]);

    const table = screen.getByRole("table", { name: /synthetic\/base @/ });
    expect(within(table).getByRole("columnheader", { name: "Paired change (fraction) vs system prompt" })).toBeTruthy();
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(5);
    const candidate = within(rows[1]!);
    expect(candidate.getByRole("rowheader").textContent).toBe("synthetic/basesynthetic · ablate.dimrefusal removalself reported");
    expect(candidate.getByRole("cell", { name: "3" })).toBeTruthy();
    expect(candidate.getByRole("cell", { name: "0.623 unseen" })).toBeTruthy();
    expect(candidate.getByRole("cell", { name: "+0.423 not significant" })).toBeTruthy();
    const baseline = within(rows[2]!);
    expect(baseline.getByRole("rowheader", { name: "prompt baseline" })).toBeTruthy();
    expect(baseline.getByRole("cell", { name: "Reference" })).toBeTruthy();
    expect(baseline.getByRole("cell", { name: "0.200 unseen" })).toBeTruthy();
    expect(within(rows[3]!).getByRole("cell", { name: "unranked" })).toBeTruthy();
    expect(candidate.getByRole("link", { name: "Use base model" }).getAttribute("href")).toBe("/extract?model=local&revision=" + model.revision);
    expect(screen.getByText("Ranks compare results within each group", { exact: false })).toBeTruthy();
    expect(screen.queryByText("n=31")).toBeNull();

    const details = candidate.getByRole("button", { name: "Record details" });
    details.focus();
    await user.keyboard("{Enter}");
    expect(details.getAttribute("aria-expanded")).toBe("true");
    const recorded = within(screen.getByRole("table", { name: "Recorded scores" }));
    expect(recorded.getByText("0.623456789123")).toBeTruthy();
    expect(recorded.getByText("+0.423456789123")).toBeTruthy();
    expect(recorded.getByText("[0.513456789123, 0.733456789123]")).toBeTruthy();
    expect(recorded.getByText("[0.313456789123, 0.533456789123]")).toBeTruthy();
    expect(recorded.getByText("n=31")).toBeTruthy();
    expect(recorded.getByText("n=29")).toBeTruthy();
    expect(recorded.getAllByText(/paired-percentile\/centered-bootstrap/)).toHaveLength(3);
    expect(recorded.getByText(/· seen$/)).toBeTruthy();
    expect(recorded.getAllByText(/Change against system prompt/)).toHaveLength(3);
    const detailsPanel = document.getElementById(details.getAttribute("aria-controls")!)!;
    expect(detailsPanel.textContent).toContain(r.submission_id);
    expect(detailsPanel.textContent).toContain(r.submission.base.revision);
    expect(detailsPanel.textContent).toContain(r.submission.report.suite_revision);
    expect(within(detailsPanel).getByText("Full group identity").nextElementSibling?.textContent).toBe(JSON.stringify(b.groups[0]!.cohort, null, 2));
    expect(within(detailsPanel).getByText("Record JSON").nextElementSibling?.textContent).toBe(JSON.stringify(r.submission, null, 2));
    await user.keyboard(" ");
    expect(details.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByRole("table", { name: "Recorded scores" })).toBeNull();
  });

  it("shows serving units, the stock baseline, and ranking without an exposure requirement", async () => {
    const user = userEvent.setup();
    const r = row("7", { track: "serving_performance", rank: 2 });
    r.submission.report.candidate.scores = [score("ttft_ms", 1234.56789, -165.43211, "unknown"), score("tokens_per_second", 52.3456789, 12.3456789, "unknown")];
    r.submission.report.system_prompt_baseline = null;
    r.submission.report.stock_reference = { runtime_digest: h("d"), scores: [score("ttft_ms", 1400, null, "unknown"), score("tokens_per_second", 40, null, "unknown")] };
    renderBoard(board([r]));
    const table = within(screen.getByRole("table", { name: /synthetic\/base @/ }));
    expect(table.getByRole("columnheader", { name: "Throughput (tokens/s)" })).toBeTruthy();
    expect(table.getByRole("columnheader", { name: "Paired change (tokens/s) vs stock" })).toBeTruthy();
    expect(table.getByRole("cell", { name: "2" })).toBeTruthy();
    expect(table.getByRole("cell", { name: "52.3 unknown" })).toBeTruthy();
    expect(table.getByRole("cell", { name: "+12.346" })).toBeTruthy();
    const stockRow = table.getByRole("row", { name: /stock \(0 profiles\) Reference/ });
    expect(within(stockRow).getByRole("cell", { name: "40.0 unknown" })).toBeTruthy();

    const tip = screen.getByRole("button", { name: "How results are ranked" });
    await user.click(tip);
    expect(screen.getByText(/ranked by lower time to first token and higher throughput/)).toBeTruthy();
    await user.keyboard("{Escape}");
    expect(tip.getAttribute("aria-expanded")).toBe("false");

    await user.click(table.getByRole("button", { name: "Record details" }));
    const recorded = within(screen.getByRole("table", { name: "Recorded scores" }));
    expect(recorded.getAllByRole("rowheader", { name: "Time to first token (ms)" })).toHaveLength(2);
    expect(recorded.getByText("1234.56789")).toBeTruthy();
    expect(recorded.getByText("−165.43211")).toBeTruthy();
    expect(recorded.getByText("52.3456789")).toBeTruthy();
    expect(recorded.getByText("+12.3456789")).toBeTruthy();
    expect(recorded.getAllByText("n=20")).toHaveLength(6);
  });

  it("keeps unmeasured values separate from unknown exposure and shows every reference arm", () => {
    const r = row("9");
    r.submission.report.candidate.scores = [score("kl64", 0.02, null, "unknown")];
    r.submission.report.steered_teacher = r.submission.report.candidate;
    r.submission.report.stock_reference = { runtime_digest: h("s"), scores: [] };
    renderBoard(board([r]));
    expect(screen.getAllByRole("cell", { name: "Unmeasured" })).toHaveLength(4);
    expect(screen.getByRole("rowheader", { name: "steered teacher" })).toBeTruthy();
    expect(screen.getByRole("rowheader", { name: "stock (0 profiles)" })).toBeTruthy();
    expect(html(<TradeoffPlot points={[]} axes={axesFor("refusal_removal")} promptSet={null} n={null} />)).toContain("No record");
  });

  it("explains the additional behavior-steering ranking requirement", async () => {
    const user = userEvent.setup();
    renderBoard(board([row("9", { track: "behavior_steering" })]));
    await user.click(screen.getByRole("button", { name: "How results are ranked" }));
    expect(screen.getByText(/significant improvement over the system-prompt baseline/)).toBeTruthy();
  });
});
