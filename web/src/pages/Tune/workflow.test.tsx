// @vitest-environment jsdom
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { createClient } from "../../api/client";
import { JobsProvider } from "../../jobs/JobsProvider";
import { formatCommand } from "../../components/CopyCommand";
import { TunePage } from "./TunePage";
import { Inspect } from "../Inspect";
import { Distill } from "../Distill/Distill";

const file = "style.tenet.safetensors", digest = "fixture-style", source = "/work/files/" + file;
const manifestDetail = (behavior_digest: string) => ({
  manifest: { ops: [{ layers: [0], site: "resid_post", strength: { default: 1 } }], digests: { behavior_digest } },
});
const concept = { name: "style", title: "Style", track: "behavior", origin: "workspace", intent: "induce",
  language: "en", effective_scorer: "uppercase_ratio", counts: { positive: 2, negative: 2 } };
const entry = (kind: string, value: string, origin = "workspace") => ({ name: value, kind, source: origin, language: "en", value });
function mount(page: React.ReactNode, route = "/", changes: Record<string, unknown> = {}) {
  const posts: string[][] = [];
  const resources: Record<string, unknown> = {
    "/api/jobs?limit=100": { jobs: [] }, "/api/inference": { enabled: false },
    "/api/workspace": { root: "/work", runs_root: "/runs" }, "/api/concepts": { concepts: [concept] },
    "/api/files": { files: [{ name: file, behavior_digest: digest, binding: { source: { hf_repo: "sample/base", revision: "fixture" } } }] },
    ["/api/files/" + file]: manifestDetail(digest),
    "/api/models": { models: [{ name: "base", repo: "sample/base", revision: "fixture" }] },
    "/api/inputs": { inputs: [entry("prompt-list", "behavior.json"), entry("prompt-list", "bundled:neutral", "bundled"), entry("training-pool", "pool.jsonl")] },
    ...changes,
  };
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    if (path === "/api/jobs" && init?.method === "POST") {
      const { argv } = JSON.parse(String(init.body)); posts.push(argv);
      return Response.json({ id: "submitted", argv, state: "done", exit_code: 0, finished: 2, started: 1 });
    }
    const resource = resources[path];
    if (typeof resource === "function") return resource();
    return resource !== undefined ? Response.json(resource) : new Response("", { status: 404 });
  });
  render(<MemoryRouter initialEntries={[route]}><JobsProvider client={createClient()}>{page}</JobsProvider></MemoryRouter>);
  return { posts, user: userEvent.setup() };
}
afterEach(() => { cleanup(); sessionStorage.clear(); vi.unstubAllGlobals(); });

it("requires an explicit legacy concept, separates prompt roles, and submits the displayed command", async () => {
  const { user, posts } = mount(<TunePage />, "/", {
    "/api/concepts": { concepts: [{ ...concept, effective_scorer: "json_parses" }] },
  });
  const choose = await screen.findByLabelText("Concept");
  expect((choose as HTMLSelectElement).value).toBe("");
  expect(screen.queryByRole("alert")).toBeNull();
  await user.selectOptions(choose, "style");
  screen.getByRole("heading", { name: "Choose test prompts" });
  screen.getByText("Behavior prompts check whether the file does what you want.");
  screen.getByText("Comparison prompts check for unintended changes.");
  const behavior = screen.getByLabelText<HTMLSelectElement>("Behavior prompts");
  const comparison = screen.getByLabelText<HTMLSelectElement>("Comparison prompts");
  expect(comparison.value).toBe("bundled:neutral");
  await user.selectOptions(behavior, "behavior.json");
  await user.selectOptions(comparison, "behavior.json");
  await user.click(screen.getByRole("button", { name: "Set targets and limits" }));
  screen.getByText("Choose a distinct prompt list.");
  expect(posts).toEqual([]);
  await user.selectOptions(comparison, "bundled:neutral");
  await user.click(screen.getByRole("button", { name: "Set targets and limits" }));
  expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Set targets and limits" }));
  expect(screen.queryByLabelText("Opening token IDs")).toBeNull();
  const labels = ["Target share of replies that are valid JSON", "Conservative target",
    "Allowed output drift (nats, first 64 tokens)", "Allowed increase in replies cut off at the token limit",
    "Allowed share of empty or repetitive replies"];
  const [target, , , length] = labels.map((label) => screen.getByLabelText<HTMLInputElement>(label));
  expect(target!.min).toBe("0");
  expect(target!.max).toBe("1");
  expect(screen.getByText("Use 0.05 for 5 percentage points.").id).toBe(length!.getAttribute("aria-describedby"));
  await user.click(screen.getByRole("button", { name: /About target share/ }));
  expect(screen.getByRole("link", { name: "Read the tuning guide" }).getAttribute("href")).toMatch(/\/tenet\/tune$/);
  for (const label of labels) {
    const input = screen.getByLabelText<HTMLInputElement>(label);
    expect(input.value).toBe("");
    await user.type(input, input === target ? "1.1" : "0");
  }
  await user.click(screen.getByRole("button", { name: "Run sweep" }));
  expect(document.activeElement).toBe(target);
  expect(screen.getByRole("alert").textContent).toBe("Enter 1 or less.");
  expect(posts).toEqual([]);
  await user.clear(target!);
  await user.type(target!, "1");
  const command = screen.getByText(/^tenet tune sweep/).textContent;
  await user.click(screen.getByText("Run sweep"));
  await waitFor(() => expect(posts).toHaveLength(1));
  expect(command).toBe(formatCommand(posts[0]!));
  expect(posts[0]).toContain("/work/concepts/style.json");
  expect(posts[0]).not.toContain("--refusal-opening-token-ids");
});
it.each(["success", "target_unreached", "point_at_zero", "point_above_max", "point_below_min", "hard_constraint_failed"])("renders the %s sweep envelope", async (code) => {
  const ok = code === "success", written = ok || code === "target_unreached", id = "test-" + code;
  sessionStorage.setItem("tenet.job.tune-sweep", id);
  const output = "/work/files/calibrated.tenet.safetensors";
  const argv = ["tune", "sweep", source, "--model", "base", "--concept", "/work/concepts/style.json",
    "--prompts", "behavior.json", "--off-target-prompts", "bundled:neutral", "--doses", "0", "0.5", "1",
    "--default-target", "0.9", "--conservative-target", "0.6", "--kl-budget", "1", "--length-budget", "0.05",
    "--degenerate-budget", "0.1", "--output", output, "--json"];
  const { user } = mount(<TunePage />, "/", {
    "/api/concepts": { concepts: [{ ...concept, effective_scorer: "json_parses" }] },
    "/api/jobs?limit=100": { jobs: [{ id, argv, finished: 2, started: 1, state: ok ? "done" : "failed", exit_code: ok ? 0 : code === "hard_constraint_failed" ? 6 : 1 }] },
    ["/api/files/calibrated.tenet.safetensors"]: manifestDetail("fixture-output"),
    ["/api/jobs/" + id + "/result"]: { ok, error: ok ? null : { code, message: code }, data: written ? { output, digests: { behavior_digest: "fixture-output" }, calibration: {
      operating_points: ok ? { default: 0.5 } : { max_safe: 0.5 },
      "x-strength-unit": "fraction", "x-targets": { default: 0.9 },
      "x-validated-range": [0, 0.5], "x-behavior-metric": "json_parses",
      "x-status": "deterministic reply scorer; tool, capability and judged gates unmeasured",
      curves: [{ metric: "json_parses", suite_digest: "fixture", monotone: "inc",
        points: [[0, 0.2, 0.2, 0.2], ok ? [0.5, 0.9, 0.9, 0.9] : [0.5, 0.7, 0.7, 0.7], [1, 0.95, 0.95, 0.95]] }],
    } } : null } });
  await screen.findByText(ok ? "Applied strength" : written ? "Edit targets and limits" : "Edit sweep");
  const result = within(screen.getByRole("region", { name: "Sweep result" }));
  if (written) {
    expect((await result.findByRole("link", { name: "Evaluate this file" })).getAttribute("href"))
      .toBe("/evaluate?file=calibrated.tenet.safetensors&digest=fixture-output");
    result.getByRole("button", { name: "Download steering file" });
    const steps = within(screen.getByRole("navigation", { name: "Build steps" }));
    await waitFor(() => expect(steps.getByRole("link", { name: "Inspect" }).getAttribute("href"))
      .toBe("/inspect?file=calibrated.tenet.safetensors&digest=fixture-output"));
    result.getByText(ok ? "0.5" : "Unchanged", { selector: ".stat-value" });
    result.getByText("0.9", { selector: ".stat-value" });
    result.getByText("Share of replies that are valid JSON · share (0–1)", { selector: ".stat-detail" });
    result.getByText("0 – 1", { selector: ".stat-value" });
    expect(result.getByText("Validated range").nextElementSibling?.textContent).toBe("0 – 0.5");
    result.getByText("Sweep measured");
    const summary = result.getByText("Run details", { selector: "summary" });
    const details = summary.closest("details")!;
    expect(details.open).toBe(false);
    expect(result.getByText(/deterministic reply scorer/).closest("details")).toBe(details);
    if (!ok) {
      result.getByRole("heading", { name: "No tested strength reached your target within the limits" });
      expect(result.getByText(code).closest("details")).toBe(details);
      await user.click(result.getByRole("button", { name: "Edit targets and limits" }));
      expect(document.activeElement).toBe(screen.getByRole("heading", { name: "Set targets and limits" }));
      expect(screen.getByLabelText<HTMLInputElement>("Target share of replies that are valid JSON").value).toBe("0.9");
      expect(screen.getByLabelText<HTMLInputElement>("Output file").value).toBe("calibrated-2.tenet.safetensors");
    }
  } else expect(result.queryByRole("link", { name: "Evaluate this file" })).toBeNull();
  expect(!!result.queryByText(/fixture-output/)).toBe(written);
});

it.each([
  { point: "conservative", target: 0, reached: true, label: "Conservative target" },
  { point: "default", target: 0.9, reached: false, label: "Default target" },
  { point: "max_safe", target: null, reached: true, label: "Maximum safe strength" },
])("shows the recorded $point request when reopening a file", async ({ point, target, reached, label }) => {
  const { manifest } = manifestDetail(digest);
  mount(<TunePage />, "/tune?file=" + file, {
    ["/api/files/" + file]: { manifest: {
      ...manifest,
      calibration: {
        "x-requested": { point, target, reached },
        "x-applied": reached ? { point, strength: 1 } : undefined,
      },
    } },
  });
  await screen.findByRole("heading", { name: "Stored calibration" });
  expect(screen.getByText(label).nextElementSibling?.textContent).toBe(target === null ? "No score target" : String(target));
  expect(screen.getByText(reached ? "Applied strength" : "Retained strength").nextElementSibling?.textContent).toBe("1");
  if (target === null) expect(screen.queryByText(/^Target (not )?reached$/)).toBeNull();
  else screen.getByText(reached ? "Target reached" : "Target not reached");
});

it("keeps both targets without inferring a request from an older file", async () => {
  const { manifest } = manifestDetail(digest);
  mount(<TunePage />, "/tune?file=" + file, {
    ["/api/files/" + file]: { manifest: {
      ...manifest,
      ops: manifest.ops.map((op) => ({ ...op, strength: { default: 0.75, unit: "abs" } })),
      calibration: {
        operating_points: { max_safe: 0.5 },
        "x-targets": { default: 0.9, conservative: 0.6 },
        "x-unreached": ["default", "conservative"],
        "x-behavior-metric": "json_parses",
        "x-validated-range": [0, 0.5],
        curves: [{ metric: "json_parses", suite_digest: "fixture", monotone: "inc",
          points: [[0, 0.1, 0.1, 0.1], [0.5, 0.4, 0.4, 0.4], [1, 0.95, 0.95, 0.95]] }],
      },
    } },
  });
  await screen.findByRole("heading", { name: "Stored calibration" });
  expect(screen.getByText("Retained strength").nextElementSibling?.textContent).toBe("0.75");
  expect(screen.getByText("Default target").nextElementSibling?.textContent).toBe("0.9");
  expect(screen.getByText("Conservative target").nextElementSibling?.textContent).toBe("0.6");
  expect(screen.queryByText("Target", { exact: true })).toBeNull();
  expect(screen.queryByText(/^Target (not )?reached$/)).toBeNull();
  expect(screen.getByText("Tested range").nextElementSibling?.textContent).toBe("0 – 1");
  expect(screen.getByText("Validated range").nextElementSibling?.textContent).toBe("0 – 0.5");
});

it.each(["json_parses", "length_ratio"])("shows the %s token cap guidance beside Edit sweep", async (scorer) => {
  const id = "scoring-cap";
  const message = `${scorer} scoring decode reached cap 512; raise long_max_new_tokens`;
  sessionStorage.setItem("tenet.job.tune-sweep", id);
  mount(<TunePage />, "/", {
    "/api/jobs?limit=100": { jobs: [{ id, argv: ["tune", "sweep", source], finished: 2, started: 1, state: "failed", exit_code: 2 }] },
    ["/api/jobs/" + id + "/result"]: { ok: false, error: { code: "usage", message }, data: null },
  });
  const edit = await screen.findByRole("button", { name: "Edit sweep" });
  const result = within(screen.getByRole("region", { name: "Sweep result" }));
  const guidance = within(edit.parentElement!).getByText(message);
  expect(guidance.closest("details")).toBeNull();
  const details = result.getByText("Run details", { selector: "summary" }).closest("details")!;
  expect(details.open).toBe(false);
  within(details).getByText("usage", { selector: "code" });
});

it("withholds the sweep's Evaluate link when the saved file has changed", async () => {
  const id = "replaced-sweep";
  const name = "calibrated.tenet.safetensors";
  sessionStorage.setItem("tenet.job.tune-sweep", id);
  mount(<TunePage />, "/", {
    "/api/jobs?limit=100": { jobs: [{ id, argv: ["tune", "sweep", source], finished: 2, started: 1, state: "done", exit_code: 0 }] },
    ["/api/jobs/" + id + "/result"]: { ok: true, data: {
      output: "/work/files/" + name, digests: { behavior_digest: "original-output" }, calibration: null,
    } },
    ["/api/files/" + name]: manifestDetail("replacement-output"),
  });
  const result = within(await screen.findByRole("region", { name: "Sweep result" }));
  await result.findByText("Run finished. The saved file could not be verified.");
  expect(result.queryByRole("link", { name: "Evaluate this file" })).toBeNull();
  const steps = within(screen.getByRole("navigation", { name: "Build steps" }));
  expect(steps.getByRole("link", { name: "Evaluate this file" }).getAttribute("href"))
    .toBe(`/evaluate?file=${file}&digest=${digest}`);
});

it("offers actions for the tuned copy only after retrying a failed file read", async () => {
  const id = "saved-layers", name = "style-layers.tenet.safetensors", outputDigest = "layers-digest";
  const argv = ["tune", "reset", source, "--output", "/work/files/" + name, "--json"];
  sessionStorage.setItem("tenet.job.tune-layers", id);
  let readable = false;
  let currentDigest = outputDigest;
  const readFile = vi.fn(() => readable ? Response.json(manifestDetail(currentDigest)) : new Response("", { status: 404 }));
  const { user, posts } = mount(<TunePage />, "/tune", {
    "/api/jobs?limit=100": { jobs: [{ id, argv, state: "done", exit_code: 0, started: 1, finished: 2 }] },
    ["/api/jobs/" + id + "/result"]: { ok: true, data: {
      output: "/work/files/" + name, digests: { behavior_digest: outputDigest, content_digest: "saved-content" }, calibration: null,
    } },
    ["/api/files/" + name]: readFile,
  });
  await user.click(await screen.findByRole("tab", { name: "Adjust layers" }));
  await screen.findByText("Run finished. The saved file could not be verified.");
  const receipt = within(screen.getByRole("region", { name: "Submitted job" }));
  const steps = within(screen.getByRole("navigation", { name: "Build steps" }));
  const inspect = () => steps.getByRole("link", { name: "Inspect" }).getAttribute("href");
  const evaluate = () => steps.getByRole("link", { name: "Evaluate this file" }).getAttribute("href");
  expect(inspect()).toBe(`/inspect?file=${file}&digest=${digest}`);
  expect(receipt.queryByRole("link", { name: "Evaluate this file" })).toBeNull();
  expect(receipt.queryByRole("link", { name: "Try it" })).toBeNull();
  expect(receipt.queryByRole("button", { name: "Download steering file" })).toBeNull();
  readable = true;
  await user.click(receipt.getByRole("button", { name: "Retry file check" }));
  await receipt.findByRole("heading", { name: "Steering file saved" });
  const query = `file=${name}&digest=${outputDigest}`;
  const primary = receipt.getByRole("link", { name: "Evaluate this file" });
  expect(primary.getAttribute("href")).toBe("/evaluate?" + query);
  expect(primary.classList.contains("primary")).toBe(true);
  expect(inspect()).toBe("/inspect?" + query);
  expect(evaluate()).toBe("/evaluate?" + query);
  const summary = receipt.getByText("Run details", { selector: "summary" });
  expect(summary.closest("details")!.open).toBe(false);
  await user.click(summary);
  const details = within(summary.closest("details")!);
  details.getByText("saved-content");
  details.getByText(formatCommand(argv));
  details.getByText("Log", { selector: "summary" });
  expect(readFile).toHaveBeenCalledTimes(2);
  expect(posts).toEqual([]);

  currentDigest = "replacement";
  await user.click(receipt.getByRole("button", { name: "Download steering file" }));
  await receipt.findByText("This file changed after it was saved.");
  expect(inspect()).toBe(`/inspect?file=${file}&digest=${digest}`);
  expect(evaluate()).toBe(`/evaluate?file=${file}&digest=${digest}`);

  currentDigest = outputDigest;
  await user.click(receipt.getByRole("button", { name: "Retry file check" }));
  await receipt.findByRole("heading", { name: "Steering file saved" });
  expect(inspect()).toBe("/inspect?" + query);
  await user.click(screen.getByRole("tab", { name: "Compare files" }));
  expect(inspect()).toBe(`/inspect?file=${file}&digest=${digest}`);
  await user.click(screen.getByRole("tab", { name: "Adjust layers" }));
  await waitFor(() => expect(inspect()).toBe("/inspect?" + query));
  await user.click(screen.getByRole("radio", { name: "Reset" }));
  await user.click(screen.getByRole("button", { name: "Save reset copy" }));
  await waitFor(() => expect(posts).toHaveLength(1));
  await waitFor(() => expect(inspect()).toBe(`/inspect?file=${file}&digest=${digest}`));
});
it("fills a named capture example and preserves a custom prompt", async () => {
  const { user, posts } = mount(<Inspect />, "/", { "/api/files": { files: [] } });
  await user.click(await screen.findByRole("button", { name: "Capture a new direction" }));
  await user.selectOptions(await screen.findByLabelText("Example prompt"), "1");
  expect((screen.getByLabelText("Prompt") as HTMLTextAreaElement).value).toMatch(/rainbow/);
  await user.clear(screen.getByLabelText("Prompt"));
  expect((screen.getByLabelText("Example prompt") as HTMLSelectElement).value).toBe("custom");
  await user.click(screen.getByText("Inspect capture"));
  expect(posts[0]?.slice(0, 2)).toEqual(["inspect", "capture"]); expect(posts[0]).not.toContain("--prompt");
  expect(screen.queryByText("Weight recovery")).toBeNull();
});
it("retains linked strength, an external teacher and a training pool", async () => {
  const { user, posts } = mount(<Distill />, "/distill?" + new URLSearchParams({ file, digest, strength: "0.7" }));
  await waitFor(() => expect((screen.getByLabelText("Strength 1") as HTMLInputElement).value).toBe("0.7"));
  await user.click(screen.getByText("Add file")); await user.selectOptions(screen.getByLabelText("Teacher file 2"), "@other");
  await user.type(screen.getByLabelText("Teacher file 2 server path"), "/external/teacher");
  await user.selectOptions(screen.getByLabelText("Model"), "base");
  await user.selectOptions(screen.getByLabelText("Training examples (.jsonl)"), "pool.jsonl");
  expect(screen.queryByRole("option", { name: "behavior.json" })).toBeNull();
  await user.click(screen.getByText("Train LoRA"));
  expect(posts[0]).toEqual(expect.arrayContaining([source + "@0.7", "/external/teacher@1", "pool.jsonl", expect.stringMatching(/^\/runs\/distill\/style-/)]));
  expect((await screen.findByText("View run")).getAttribute("href")).toBe("/runs?job=submitted");
});

const inspection = "measured-style";
const linkedTune = "/tune?" + new URLSearchParams({ file, digest, inspection });
const staleMessage = "This file changed since inspection. Inspect the current file to continue.";
const otherFile = { name: "other.tenet.safetensors", behavior_digest: "fixture-other" };
const inspectJob = { argv: ["inspect", source], state: "done", exit_code: 0, finished: 2 };
function inspectionResources(currentDigest: string, overlayDigest?: string) {
  const otherDigest = overlayDigest ?? otherFile.behavior_digest;
  const emptySeries = { values: [], provenance: { prompt_set_hash: "fixture-prompts" },
    nulls: { random_direction: { values: [] }, shuffled_labels: { applicable: false } } };
  const run = {
    source: digest, layers: [], alignment: [], histogram: emptySeries, causal: emptySeries, lens: emptySeries, live: null,
    metrics: { metrics: Object.fromEntries(["auroc", "probe_accuracy", "probe_cosine", "norm", "relative_norm",
      "median_residual_norm", "layer_cosine", "reference_cosine"].map((key) => [key, []])),
    provenance: { prompt_set: "fixture-prompts", n_pos: 0, n_neg: 0 },
    nulls: { random_direction: {}, shuffled_labels: {} }, reference_names: [] },
  };
  return {
    "/api/files": { files: [{ ...otherFile, behavior_digest: otherDigest }, { name: file, behavior_digest: currentDigest }] },
    ["/api/files/" + file]: manifestDetail(currentDigest),
    ["/api/files/" + otherFile.name]: manifestDetail(otherDigest),
    "/api/jobs?limit=100": { jobs: [{ ...inspectJob, id: "another-inspection" }, {
      ...inspectJob, id: inspection,
      argv: overlayDigest ? [...inspectJob.argv, "--overlay", "/work/files/" + otherFile.name] : inspectJob.argv,
    }] },
    ["/api/jobs/" + inspection + "/result"]: { command: "inspect", ok: true, data: {
      schema_version: 1, runs: overlayDigest ? [run, { ...run, source: overlayDigest }] : [run],
      layers: [], overlays: [], model: { repo: "sample/base", revision: "fixture" }, caveats: [],
    } },
  };
}

it("opens Adjust layers from Inspect with the matching file and run ready for explicit submission", async () => {
  sessionStorage.setItem("tenet.job.inspect", inspection);
  const { user, posts } = mount(<Routes><Route path="/inspect" element={<Inspect />} />
    <Route path="/tune" element={<TunePage />} /></Routes>, "/inspect", inspectionResources(digest, otherFile.behavior_digest));
  const link = await screen.findByRole("link", { name: "Tune layers from this run" });
  expect(link.getAttribute("href")).toBe(linkedTune);
  await user.click(link);

  expect(screen.getByRole("tab", { name: "Adjust layers", selected: true })).toBeTruthy();
  expect(screen.getByRole("radio", { name: "From inspection", checked: true })).toBeTruthy();
  expect((screen.getByLabelText<HTMLSelectElement>("Steering file")).value).toBe(file);
  const fit = screen.getByRole<HTMLButtonElement>("button", { name: "Fit scales" });
  await waitFor(() => expect(fit.disabled).toBe(false));
  expect(screen.getByLabelText<HTMLSelectElement>("Inspection run").value).toBe(inspection);
  expect(posts).toEqual([]);

  await user.click(fit);
  expect(posts).toEqual([["tune", "auto", source, "--output", "/work/files/style-layers.tenet.safetensors",
    "--inspect-result", "/runs/" + inspection + "/stdout.json", "--bandwidth", "1", "--json"]]);
});

it("asks for a new inspection when an overlay matches the primary digest", async () => {
  sessionStorage.setItem("tenet.job.inspect", inspection);
  mount(<Inspect />, "/inspect", inspectionResources(digest, digest));
  await screen.findByText(/Rerun inspection without the duplicate overlay/);
  expect(screen.queryByRole("link", { name: "Tune layers from this run" })).toBeNull();
});

it("rejects a stale handoff and opens Inspect with the current file selected", async () => {
  const { user, posts } = mount(<Routes><Route path="/inspect" element={<Inspect />} />
    <Route path="/tune" element={<TunePage />} /></Routes>, linkedTune, inspectionResources("new-digest"));
  const link = await screen.findByRole("link", { name: "Inspect current file" });
  expect(screen.getByRole("alert").textContent).toContain(staleMessage);
  expect(screen.getByLabelText<HTMLSelectElement>("Steering file").value).toBe("");
  expect(screen.getByLabelText<HTMLSelectElement>("Inspection run").value).toBe("");
  const fit = screen.getByRole<HTMLButtonElement>("button", { name: "Fit scales" });
  expect(fit.disabled).toBe(true);
  await user.click(fit);
  expect(posts).toEqual([]);
  await user.click(link);
  await waitFor(() => expect(screen.getByLabelText<HTMLSelectElement>("Source").value).toBe(file));
});

it("rejects a linked file whose manifest changes after the workspace list is read", async () => {
  mount(<TunePage />, linkedTune, {
    ...inspectionResources(digest),
    ["/api/files/" + file]: { manifest: { digests: { behavior_digest: "new-digest" } } },
  });
  expect((await screen.findByRole("alert")).textContent).toContain(staleMessage);
  expect(screen.getByRole("link", { name: "Inspect current file" }).getAttribute("href")).toBe("/inspect?file=" + file);
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Fit scales" }).disabled).toBe(true);
});

it("shows stale handoff recovery without links when the listed file's manifest returns 404", async () => {
  const { posts } = mount(<TunePage />, linkedTune, {
    ...inspectionResources(digest),
    ["/api/files/" + file]: undefined,
    ["/api/jobs/" + inspection + "/result"]: { command: "inspect", ok: true, data: { runs: [{ source: otherFile.behavior_digest }] } },
  });
  expect((await screen.findByRole("alert")).textContent).toContain(staleMessage);
  await screen.findByText("Inspection must contain one matching source digest.");
  expect(screen.queryByRole("link", { name: /Inspect (current )?file/ })).toBeNull();
  expect(screen.queryByText(/HTTP 404/)).toBeNull();
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Fit scales" }).disabled).toBe(true);
  expect(posts).toEqual([]);
});

it("offers reinspection from a stale Inspect result instead of a Tune handoff", async () => {
  sessionStorage.setItem("tenet.job.inspect", inspection);
  mount(<Inspect />, "/inspect", inspectionResources("new-digest"));
  expect((await screen.findByRole("alert")).textContent).toContain(staleMessage);
  expect(screen.getByRole("link", { name: "Inspect current file" }).getAttribute("href")).toBe("/inspect?file=" + file);
  expect(screen.queryByRole("link", { name: "Tune layers from this run" })).toBeNull();
});

it.each([otherFile.name, "capture"])("restores the current file from %s when recovery targets the same URL", async (choice) => {
  sessionStorage.setItem("tenet.job.inspect", inspection);
  const route = "/inspect?file=" + file;
  const { user } = mount(<Inspect />, route, inspectionResources("new-digest"));
  const link = await screen.findByRole("link", { name: "Inspect current file" });
  const sourceSelect = screen.getByLabelText<HTMLSelectElement>("Source");
  expect(sourceSelect.value).toBe(file);
  if (choice === "capture") {
    await user.click(screen.getByRole("button", { name: "Capture a new direction" }));
    screen.getByRole("button", { name: "Inspect capture" });
  } else {
    await user.selectOptions(sourceSelect, choice);
    expect(sourceSelect.value).toBe(choice);
  }
  const prompt = screen.getByLabelText<HTMLTextAreaElement>("Prompt");
  await user.clear(prompt);
  await user.type(prompt, "Name a garden flower.");
  expect(link.getAttribute("href")).toBe(route);
  await user.click(link);
  expect(screen.getByLabelText<HTMLSelectElement>("Source").value).toBe(file);
  expect(prompt.value).toBe("Name a garden flower.");
});

it.each([digest, "other"])("checks the inspection source %s before fitting a copy", async (measured) => {
  const id = "inspect-" + measured;
  const { user } = mount(<TunePage />, "/tune?inspection=" + id, {
    "/api/jobs?limit=100": { jobs: [{ id, argv: ["inspect", source], exit_code: 0, finished: 2 }] },
    ["/api/jobs/" + id + "/result"]: { command: "inspect", ok: true, data: { runs: [{ source: measured }] } },
  });
  await waitFor(() => expect(screen.getByText("Fit scales").hasAttribute("disabled")).toBe(measured !== digest));
  if (measured === digest) expect(screen.getByText(/^tenet tune auto/).textContent).toContain("/runs/" + id + "/stdout.json");
  else await screen.findByText("Inspection must contain one matching source digest.");
  await user.click(screen.getByLabelText("Reset")); expect(screen.getByText(/^tenet tune reset/).textContent).toContain("style-layers.tenet.safetensors");
});
