// @vitest-environment jsdom
// Synthetic stand-ins shaped like `tenet inspect --json`.
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderToStaticMarkup as html } from "react-dom/server";
import { MemoryRouter } from "react-router";
import { afterEach, describe, expect, it, vi } from "vitest";
import { parseInspectEnvelope, type InspectResult, type InspectRun } from "../../api/inspect";
import { JobsProvider } from "../../jobs/JobsProvider";
import { emptyForm, formProblem, inspectArgv } from "./form";
import { Inspect, RecoveryView } from "./index";
import { fileLabels } from "./Identifier";
import { Results } from "./Results";
import { causalSeries, cosineCellNote, klProvenance, lensAt, metricSeries, overlaySeries, referenceSeries, seriesProvenance, unmeasuredLayers } from "./transform";

const layers = [0, 1, 2];
const sprov = { prompt_set_hash: "a".repeat(64), token_position: "last:slot=-1", hook_site: "resid_post", layer_numbering: "zero-based decoder blocks", layer_indices: layers, n: 8 };
const band = (v: number) => ({ applicable: true as const, mean: layers.map(() => v), low: layers.map(() => v - 0.1), high: layers.map(() => v + 0.1) });
const lensLayer = { promoted: [{ id: 1, token: " sun", logit: 2 }], suppressed: [{ id: 2, token: " rain", logit: -1 }] };
const effect = (y: number, applied = true) => ({ applied_at_measured_position: applied, final_projection_shift_proxy: applied ? y : null, first_token_kl_nats: applied ? y / 10 : null, ...(applied ? {} : { reason: "op masked off during prefill" }) });

function run(source: string, refs: string[] = []): InspectRun {
  return {
    source, layers, alignment: [0, 1, 2],
    histogram: { values: layers.map(() => ({ positive: [0.1], negative: [-0.1] })), provenance: sprov, unit: "unit-direction projection",
      nulls: { random_direction: { values: layers.map(() => ({ positive: [0], negative: [0] })), n: 1 }, shuffled_labels: { applicable: false, reason: "label-invariant" } } },
    metrics: {
      provenance: { prompt_set: "a".repeat(64), token_position: "last:slot=-1", hook_site: "resid_post", layer_numbering: "zero-based decoder blocks", layer_indices: layers, n_pos: 4, n_neg: 4, directions_source: "same_samples" },
      metrics: { auroc: [0.6, 0.8, 0.9], probe_accuracy: [0.5, 0.75, 1], probe_cosine: [0, 0, 0], norm: [1, 2, 3], relative_norm: [0.1, 0.2, 0.3], median_residual_norm: [10, 10, 10],
        layer_cosine: [[1, 0.5, 0.2], [0.5, 1, 0.6], [0.2, 0.6, 1]], reference_cosine: layers.map(() => refs.map(() => 0.3)) },
      nulls: {
        random_direction: { auroc: band(0.5), probe_accuracy: { applicable: false, reason: "direction-invariant" }, relative_norm: band(0.01),
          layer_cosine: { applicable: true, mean: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], low: [[1, -0.1, -0.1], [-0.1, 1, -0.1], [-0.1, -0.1, 1]], high: [[1, 0.1, 0.1], [0.1, 1, 0.1], [0.1, 0.1, 1]] },
          reference_cosine: { applicable: true, mean: layers.map(() => refs.map(() => 0)), low: layers.map(() => refs.map(() => -0.1)), high: layers.map(() => refs.map(() => 0.1)) } },
        shuffled_labels: { auroc: band(0.5), probe_accuracy: band(0.5), relative_norm: { applicable: false, reason: "label-invariant" } },
      },
      reference_names: refs, settings: {},
    },
    lens: { values: layers.map(() => lensLayer), provenance: { ...sprov, n: 0, measurement: "direction readout; no prompt forward" }, unit: "zero-centered logits (heuristic)",
      nulls: { random_direction: { values: layers.map(() => ({ promoted: [{ id: 3, token: "x", logit: 0.4 }], suppressed: [{ id: 4, token: "y", logit: -0.3 }] })), n: 1 }, shuffled_labels: { applicable: false, reason: "label-invariant" } } },
    causal: { values: [effect(0.5), effect(0, false), effect(1.5)], provenance: { ...sprov, token_position: "last prompt token", operation: "add" }, unit: "projection units; KL nats; probability mass",
      nulls: { random_direction: { values: [effect(0.01), effect(0, false), effect(0.02)], n: 1 },
        shuffled_labels: { applicable: true, n: 1, reason: "descriptive label shuffle", final_projection_shift_proxy: [0.1, null, 0.2] } } },
    live: { values: [{ id: 5, token: "Hello", value: 0.7 }, { id: 6, token: " world", value: -0.2 }], provenance: { ...sprov, layer_indices: [2], n: 1, token_position: "every templated prompt token" },
      unit: "unit-direction projection", nulls: { random_direction: { values: [0.05, -0.02], n: 1 }, shuffled_labels: { applicable: false, reason: "label-invariant" } } },
  };
}

const result: InspectResult = {
  schema_version: 1, layers, runs: [run("b".repeat(64), ["c".repeat(64)]), run("d".repeat(64))],
  overlays: [{ runs: [0, 1], layers, cosine: [0.9, 0.95, 0.97], provenance: sprov, nulls: { random_direction: { mean: 0, standard_deviation: 0.05, kind: "analytic isotropic unit-vector expectation" } } }],
  model: { repo: "Qwen/Qwen3-0.6B", revision: "c1899de289a04d12100db370d81485cdf75e47ca" }, settings: { seed: 0 }, caveats: ["Behavior scores are prefill proxies."],
};

afterEach(() => { cleanup(); sessionStorage.clear(); vi.unstubAllGlobals(); });

it("distinguishes file choices and keeps completed results tied to the submitted source", async () => {
  const name = `uppercase-${"identifier".repeat(14)}.tenet.safetensors`;
  const baseline = "uppercase-replies-baseline-release.tenet.safetensors";
  const adjusted = "uppercase-replies-adjusted-release.tenet.safetensors";
  const files = [name, baseline, adjusted];
  const { repo, revision } = result.model;
  const digest = result.runs[0]!.source;
  const posts: string[][] = [];
  const responses: Record<string, unknown> = {
    "/api/files": { files: files.map((name) => ({ name, behavior_digest: digest, binding: { source: { hf_repo: repo, revision } } })) },
    ...Object.fromEntries(files.map((name) => ["/api/files/" + encodeURIComponent(name), { manifest: { digests: { behavior_digest: digest },
      provenance: { method: { params: { concept: { name: "uppercase" }, track: "behavior" } } } } }])),
    "/api/jobs/job/result": { ok: true, data: result },
    "/api/models": { models: [{ repo, revision, name: "base-model" }] },
    "/api/inference": { enabled: false },
    "/api/workspace": { root: "/workspace" },
    "/api/jobs?limit=100": { jobs: [] },
    "/api/concepts": { concepts: [{ name: "uppercase", title: "Uppercase replies", track: "behavior", origin: "bundled",
      counts: { positive: 2, negative: 2 } }] },
  };
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    if (path === "/api/jobs" && init?.method === "POST") {
      const { argv } = JSON.parse(String(init.body));
      posts.push(argv);
      return Response.json({ id: "job", argv, state: "done", started: 1, finished: 2, exit_code: 0 });
    }
    return path in responses ? Response.json(responses[path]) : new Response("", { status: 404 });
  });
  const user = userEvent.setup();
  const copy = vi.fn(async () => {});
  vi.spyOn(navigator.clipboard, "writeText").mockImplementation(copy);
  render(<MemoryRouter><JobsProvider><Inspect /></JobsProvider></MemoryRouter>);
  screen.getByRole("heading", { name: "Inspect a steering file" });
  expect((await screen.findByText("Base model base-model")).className).toBe("meta-chip");
  expect((await screen.findByText("Concept Uppercase replies")).className).toBe("meta-chip");
  const source = screen.getByRole<HTMLSelectElement>("combobox", { name: "Source" });
  expect(source.value).toBe(name);
  const option = within(source).getByRole("option", { selected: true });
  expect(option.textContent).toContain("…");
  expect(within(source).queryByRole("option", { name: /capture/i })).toBeNull();
  const fileDisclosure = screen.getByText("Full filenames");
  await user.click(fileDisclosure);
  expect(within(fileDisclosure.closest("details")!).getByText(baseline, { exact: false }).textContent).toContain(baseline);
  expect(within(fileDisclosure.closest("details")!).getByText(adjusted, { exact: false }).textContent).toContain(adjusted);
  expect(screen.getByRole("textbox", { name: "Prompt" }).closest("details")?.open).toBe(false);
  await user.click(screen.getByText("Token-level example"));
  expect(screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Prompt" }).value).toBe(emptyForm.prompt);
  await user.click(screen.getByText("Advanced"));
  for (const control of [source, ...screen.getAllByRole("combobox", { name: /Overlay/ })]) {
    for (const [file, marker] of [[baseline, "baseline"], [adjusted, "adjusted"]] as const) {
      const option = within(control).getByRole("option", { name: file });
      expect(option.textContent).toContain(marker);
      expect(option.getAttribute("title")).toBe(file);
    }
  }
  const references = within(screen.getByRole("group", { name: "References" }));
  for (const [file, marker] of [[baseline, "baseline"], [adjusted, "adjusted"]] as const) {
    const label = references.getByRole("checkbox", { name: file }).closest("label");
    expect(label?.textContent).toContain(marker);
    expect(label?.title).toBe(file);
  }
  await user.click(screen.getByRole("button", { name: /^Copy Steering file / }));
  expect(copy).toHaveBeenLastCalledWith(name);
  await user.click(screen.getByRole("button", { name: /^Copy Model revision .*…/ }));
  expect(copy).toHaveBeenLastCalledWith(revision);
  await user.click(screen.getByRole("button", { name: "Inspect file" }));
  expect(posts[0]?.slice(0, 6)).toEqual(["inspect", "/workspace/files/" + name, "--model", "base-model", "--concept", "uppercase"]);
  const currentHeading = { name: (heading: string) => heading.startsWith(`Inspection results for ${name}`) };
  await screen.findByRole("heading", currentHeading);
  await user.selectOptions(source, adjusted);
  screen.getByRole("heading", { name: (heading) => heading.startsWith(`Previous inspection of ${name}`) });
  const tune = screen.getByRole("link", { name: "Tune layers from this run" });
  expect(new URL(tune.getAttribute("href")!, "https://example.test").searchParams.get("file")).toBe(name);
  await user.selectOptions(source, name);
  screen.getByRole("heading", currentHeading);

  await user.click(screen.getByRole("button", { name: "Capture a new direction" }));
  screen.getByRole("heading", { name: "Capture a new direction" });
  expect(screen.queryByRole("combobox", { name: "Source" })).toBeNull();
  screen.getByRole("combobox", { name: "Base model" });
  expect(posts).toHaveLength(1);
  await user.click(screen.getByRole("button", { name: "Inspect capture" }));
  expect(posts[1]?.slice(0, 2)).toEqual(["inspect", "capture"]);
  await user.click(screen.getByRole("button", { name: "Back to steering files" }));
  expect(screen.getByRole<HTMLSelectElement>("combobox", { name: "Source" }).value).toBe(name);
});

it("keeps distinguishing text when shortening long stems would give identical labels", () => {
  const files = ["baseline", "adjusted"].map((variant) => `uppercase-replies-${variant}-long-release-build.tenet.safetensors`);
  const labels = fileLabels(files);
  expect(labels.get(files[0]!)).toContain("baseline");
  expect(labels.get(files[1]!)).toContain("adjusted");
});

describe("inspect command line", () => {
  it("builds the exact argv and refuses incomplete forms", () => {
    expect(formProblem(emptyForm, "w")).toMatch(/steering file/);
    const form = { ...emptyForm, source: "a.tenet.safetensors", model: "qwen3-0.6b", concept: "uppercase", overlays: ["b.tenet.safetensors"], references: ["r.tenet.safetensors"], layer: "3", refusalOpenings: "I can't\n\n" };
    expect(formProblem(form, "w")).toBeNull();
    expect(formProblem(form, " ")).toMatch(/workspace folder/);
    expect(inspectArgv(form, "w/")).toEqual(["inspect", "w/files/a.tenet.safetensors", "--model", "qwen3-0.6b", "--concept", "uppercase",
      "--overlay", "w/files/b.tenet.safetensors", "--prompt", emptyForm.prompt, "--layer", "3", "--reference", "w/files/r.tenet.safetensors", "--refusal-opening", "I can't"]);
    const bare = { ...form, source: "capture", prompt: " ", overlays: [], references: [], layer: "", refusalOpenings: "" };
    expect(inspectArgv(bare, "w", { name: "mine", origin: "workspace" })).toEqual(["inspect", "capture", "--model", "qwen3-0.6b", "--concept", "w/concepts/mine.json"]);
    expect(inspectArgv(bare, "w", { name: "uppercase", origin: "bundled" })).toContain("uppercase");
    expect(formProblem({ ...form, layer: "-1" }, "w")).toMatch(/whole number/);
  });
});

describe("inspect result parsing", () => {
  it("accepts the stand-in result (shape checks live in api/inspect.test.ts)", () => {
    expect(parseInspectEnvelope({ ok: true, data: result }).runs).toHaveLength(2);
  });

  it("shows the x-recovery writer rows", () => {
    const row = { name: "w", site: "mlp_out", layer: 3, rank: 1, status: "exact" as const, op_residual: 0, explained_fraction: 1, leading_direction_cosine: null };
    const report = { status: "exact" as const, limitations: ["benign limitation"], scope: "selected writers", unchanged_writers: 2, cross_layer_pairs: 0, writers: [row] };
    const out = html(<RecoveryView report={report} />);
    for (const s of ["mlp_out", "2 unchanged writers", "benign limitation"]) expect(out).toContain(s);
    expect(html(<RecoveryView report={{ ...report, writers: [] }} />)).toContain("no writer rows");
    expect(html(<RecoveryView report={undefined} />)).toContain("no weight-diff recovery report");
  });
});

describe("inspect transforms", () => {
  it("pairs causal effect with nulls and leaves unmeasured layers empty", () => {
    const s = causalSeries(result, "final_projection_shift_proxy");
    expect(s.map((x) => x.label)).toEqual(["run 1 · bbbbbbbb", "run 1 null: random direction", "run 1 null: shuffled labels", "run 2 · dddddddd", "run 2 null: random direction", "run 2 null: shuffled labels"]);
    expect(s[0]!.points).toEqual([{ x: 0, y: 0.5 }, { x: 1, y: null }, { x: 2, y: 1.5 }]);
    expect(causalSeries(result, "first_token_kl_nats").some((x) => x.label.includes("shuffled"))).toBe(false);
    expect(unmeasuredLayers(result.runs[0]!, "first_token_kl_nats")).toEqual(["Layer 1: Unmeasured (op masked off during prefill)"]);
  });

  it("draws applicable nulls as bands and names inapplicable ones", () => {
    const auroc = metricSeries(result, "auroc");
    expect(auroc.series.filter((s) => s.isNull)).toHaveLength(4);
    expect(auroc.series[1]!.band?.[0]).toEqual({ x: 0, lo: 0.4, hi: 0.6 });
    expect(metricSeries(result, "probe_accuracy").inapplicable).toEqual(["random direction null not drawn: direction-invariant"]);
  });

  it("reshapes references, overlays, heatmap notes, lens and provenance", () => {
    const refs = referenceSeries(result);
    const reference = "c".repeat(18) + "…" + "c".repeat(10);
    expect(refs.map((s) => s.label)).toEqual([`run 1 · bbbbbbbb vs ${reference}`, `run 1 null vs ${reference}: random direction`]);
    expect(refs[0]!.points[2]).toEqual({ x: 2, y: 0.3 });
    const ov = overlaySeries(result);
    expect(ov[1]!.band?.[0]).toEqual({ x: 0, lo: -0.098, hi: 0.098 });
    expect(cosineCellNote(result.runs[0]!)(0, 1)).toBe("random-direction null band [-0.100, 0.100]");
    expect(lensAt(result.runs[0]!, 2)).toEqual({ promoted: [{ label: " sun", value: 2 }], suppressed: [{ label: " rain", value: -1 }], nullPromoted: 0.4, nullSuppressed: -0.3 });
    expect(lensAt(result.runs[0]!, 9)).toBeNull();
    expect(seriesProvenance(sprov)).toEqual({ promptSet: `sha256 ${sprov.prompt_set_hash}`, tokenPosition: "last:slot=-1", hookSite: "resid_post", layerNumbering: "zero-based decoder blocks", n: 8 });
    expect(klProvenance(sprov)).toMatchObject({ promptSet: null, n: null });
  });

  it("leads with measured effects and keeps diagnostics and identifiers in closed disclosures", async () => {
    const data = structuredClone(result);
    const harmlessHash = "e".repeat(64);
    Object.assign(data.runs[0]!.causal.provenance, { harmless_prompt_set_hash: harmlessHash, n_harmless: 3 });
    data.runs[0]!.causal.values[0]!.first_token_kl_nats = null;
    data.runs[0]!.causal.values[0]!.refusal_opening_mass_shift_proxy = 0;
    const user = userEvent.setup();
    const copy = vi.fn(async () => {});
    vi.spyOn(navigator.clipboard, "writeText").mockImplementation(copy);
    render(<Results result={data} heading="Inspection results" />);
    const projection = within(screen.getByRole("figure", { name: "How strongly each layer responds" }));
    const drift = within(screen.getByRole("figure", { name: "Change from the base model on harmless prompts" }));
    projection.getByText("Projection shift by Layer.");
    drift.getByText("First-token KL (nats) by Layer.");
    projection.getByText("Layer 1: Unmeasured (op masked off during prefill)");
    drift.getByText("Layer 0: Unmeasured · Layer 1: Unmeasured (op masked off during prefill)");
    expect(projection.getAllByRole("columnheader").map((cell) => cell.textContent)).toEqual(["Layer", "Inspected direction"]);
    const layerDetails = screen.getByText("Layer metrics").closest("details");
    const tokenDetails = screen.getByText("Token effects").closest("details");
    expect(layerDetails?.open).toBe(false);
    expect(tokenDetails?.open).toBe(false);
    for (const name of [/across runs and baselines/, /Separation per layer/, /Cosine between overlaid runs/,
      /Refusal-opening probability/]) {
      const charts = screen.getAllByRole("figure", { name });
      expect(charts.every((chart) => chart.closest("details") === layerDetails)).toBe(true);
    }
    for (const name of [/Tokens the direction promotes/, /Projection of each prompt token/]) {
      const charts = screen.getAllByRole("figure", { name });
      expect(charts.every((chart) => chart.closest("details") === tokenDetails)).toBe(true);
    }
    expect(screen.getByRole("button", { name: /^Copy Model revision/ }).closest("details")).toBe(layerDetails);
    await user.click(screen.getByText("Layer metrics"));
    const expertKl = within(screen.getByRole("figure", { name: "First-token KL (nats) across runs and baselines" }));
    const expertProjection = within(screen.getByRole("figure", { name: "Projection shift across runs and baselines" }));
    const compactHash = (char: string) => `sha256 ${char.repeat(18)}…${char.repeat(10)}`;
    expertKl.getByText(compactHash("e"));
    expertKl.getByText("3", { selector: "dd" });
    expect(expertKl.queryByText(compactHash("a"))).toBeNull();
    expect(expertKl.queryByText("8", { selector: "dd" })).toBeNull();
    expect(expertProjection.getAllByText(compactHash("a"))).toHaveLength(2);
    await user.click(screen.getByRole("button", { name: /^Copy Run 1 harmless prompt set/ }));
    expect(copy).toHaveBeenLastCalledWith(harmlessHash);
    screen.getByRole("figure", { name: /Cosine between overlaid runs/ });
    screen.getByRole("figure", { name: /Refusal-opening probability/ });
    await user.click(screen.getByRole("button", { name: /^Copy Run 1 source .*…/ }));
    expect(copy).toHaveBeenLastCalledWith(data.runs[0]!.source);
    await user.click(screen.getByRole("button", { name: /^Copy Model revision .*…/ }));
    expect(copy).toHaveBeenLastCalledWith(data.model.revision);
    await user.click(screen.getByText("Token effects"));
    screen.getAllByRole("figure", { name: /Projection of each prompt token/ });
  });
});
