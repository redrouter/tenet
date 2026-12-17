// @vitest-environment jsdom
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import type { WorkspaceFile } from "../api/inspect";
import type { InferenceInfo, Registered } from "../api/inference";
import { InferenceStatusContext } from "../api/inferenceStatus";
import type { ConceptDoc } from "../api/workspace";
import { BuildSteps } from "../components/BuildSteps";
import { JobsProvider } from "../jobs/JobsProvider";
import { ConceptPage } from "./Concept/ConceptPage";
import { Distill } from "./Distill/Distill";
import { ExtractPage } from "./Extract/ExtractPage";
import { Inspect } from "./Inspect";
import { TunePage } from "./Tune/TunePage";

afterEach(() => { cleanup(); sessionStorage.clear(); vi.unstubAllGlobals(); });

const uppercase = {
  name: "uppercase", title: "Uppercase replies", description: "Replies in capital letters.", track: "behavior",
  intent: "induce", paired: true, origin: "bundled", language: "en", licence: "CC0-1.0", source: null,
  warnings: [], keep_refused: [], counts: { positive: 42, negative: 39 }, positive: { count: 42 }, negative: { count: 39 },
} satisfies ConceptDoc;
const concise = { ...uppercase, name: "concise", title: "Concise replies", intent: "suppress" };
const file = { name: "uppercase sample.tenet.safetensors", behavior_digest: "verified" } satisfies WorkspaceFile;
const otherFile = { name: "another sample.tenet.safetensors", behavior_digest: "other-digest" } satisfies WorkspaceFile;
const fileQuery = new URLSearchParams({ file: file.name, digest: file.behavior_digest, inspection: "run" });

function mockWorkspace(files: Promise<Response>, overrides: Record<string, unknown> = {}) {
  const data: Record<string, unknown> = {
    "/api/workspace": { root: "/workspace" }, "/api/jobs?limit=100": { jobs: [] },
    "/api/models": { models: [{ name: "base" }] }, "/api/inference": { enabled: false, files: [] },
    "/api/methods": { methods: [] }, "/api/inputs": { inputs: [] }, "/api/devices": { devices: [] },
    "/api/concepts": { concepts: [concise, uppercase] }, "/api/concepts/concise": concise, "/api/concepts/uppercase": uppercase,
    ["/api/files/" + encodeURIComponent(file.name)]: { manifest: { ops: [], digests: { behavior_digest: file.behavior_digest } } },
    ["/api/files/" + encodeURIComponent(otherFile.name)]: { manifest: { ops: [], digests: { behavior_digest: otherFile.behavior_digest } } },
    ...overrides,
  };
  vi.stubGlobal("fetch", vi.fn(async (url: string) => url === "/api/files" ? (await files).clone() :
    url in data ? Response.json(data[url]) : new Response(null, { status: 404 })));
}

const steps = () => within(screen.getByRole("navigation", { name: "Build steps" }));

function inference(files: Registered[]): InferenceInfo {
  return { enabled: files.length > 0, model: null, revision: null, device: null, files_dir: null, files, skipped: [] };
}

it.each([
  ["/concept", "Choose behavior", ConceptPage], ["/extract", "Create file", ExtractPage],
  ["/inspect", "Inspect", Inspect], ["/tune", "Tune", TunePage],
] as const)("shows the build links and current step on %s", async (route, label, Page) => {
  mockWorkspace(Promise.resolve(Response.json({ files: [file] })));
  render(<MemoryRouter initialEntries={[`${route}?${fileQuery}`]}><JobsProvider><Page /></JobsProvider></MemoryRouter>);
  const nav = steps();
  const evaluate = await nav.findByRole("link", { name: "Evaluate this file" });
  const links = nav.getAllByRole("link");
  expect(links.slice(0, 4).map((link) => link.getAttribute("href"))).toEqual(
    ["/concept", "/extract", "/inspect", "/tune"].map((path) =>
      `${path}?${fileQuery}${route === "/concept" && path === "/extract" ? "&concept=concise" : ""}`),
  );
  expect(links.filter((link) => link.hasAttribute("aria-current"))).toEqual([
    nav.getByRole("link", { name: `${label} Current step`, current: "step" }),
  ]);
  expect(evaluate.getAttribute("href")).toBe("/evaluate?" + new URLSearchParams({ file: file.name, digest: "verified" }));
});

it.each(["changed", ""])("hides evaluation when the pinned digest is %j", (digest) => {
  const query = new URLSearchParams({ file: file.name, digest });
  render(<MemoryRouter initialEntries={[`/extract?${query}`]}><BuildSteps current="extract" files={[file]} /></MemoryRouter>);
  expect(screen.queryByRole("link", { name: "Evaluate this file" })).toBeNull();
});

it.each([
  ["/inspect", Inspect, "Source", "Tune", "/tune"],
  ["/tune", TunePage, "Steering file", "Inspect", "/inspect"],
] as const)("uses the workspace selection on %s", async (route, Page, picker, nextLabel, nextRoute) => {
  const user = userEvent.setup();
  mockWorkspace(Promise.resolve(Response.json({ files: [file, otherFile] })));
  const page = (query: string) => <MemoryRouter initialEntries={[`${route}${query}`]}><JobsProvider><Page /></JobsProvider></MemoryRouter>;
  for (const { query, choice } of [
    { query: `?${fileQuery}`, choice: otherFile },
    { query: `?${new URLSearchParams({ file: file.name, digest: "previous-digest", inspection: "old-run" })}`, choice: file },
    { query: "", choice: otherFile },
  ]) {
    const view = render(page(query));
    const select = await screen.findByRole("combobox", { name: picker });
    if (!query) await steps().findByRole("link", { name: "Evaluate this file" });
    await user.selectOptions(select, choice.name);
    const selected = new URLSearchParams({ file: choice.name, digest: choice.behavior_digest });
    expect(steps().getByRole("link", { name: nextLabel }).getAttribute("href")).toBe(`${nextRoute}?${selected}`);
    expect(steps().getByRole("link", { name: "Evaluate this file" }).getAttribute("href")).toBe(`/evaluate?${selected}`);
    view.unmount();
  }
});

it("searches built-in behaviors and hands the selected concept to Extract", async () => {
  mockWorkspace(Promise.resolve(Response.json({ files: [] })));
  const user = userEvent.setup();
  render(<MemoryRouter initialEntries={["/concept?concept=concise"]}><JobsProvider><Routes>
    <Route path="/concept" element={<ConceptPage />} />
    <Route path="/extract" element={<ExtractPage />} />
  </Routes></JobsProvider></MemoryRouter>);
  expect((screen.getByRole("radio", { name: "Built-in behaviors" }) as HTMLInputElement).checked).toBe(true);
  screen.getByText("Import examples");
  await user.click(screen.getByRole("button", { name: "About Concept" }));
  screen.getByText("Examples of the behavior you want and examples to compare it with.");
  const search = await screen.findByRole("searchbox", { name: "Search behaviors" });
  await user.type(search, "missing");
  screen.getByText("No matching behaviors.");
  expect(screen.queryByRole("link", { name: "Use this behavior" })).toBeNull();
  await user.clear(search);
  await user.click(screen.getByRole("button", { name: "Uppercase replies" }));
  await user.type(search, "UPPER");
  screen.getByRole("button", { name: "Uppercase replies", pressed: true });
  expect(screen.queryByRole("button", { name: "Concise replies" })).toBeNull();
  const panel = within(await screen.findByRole("region", { name: "Uppercase replies" }));
  panel.getByText("Encourage replies in uppercase");
  panel.getByText("Target examples · 42");
  panel.getByText("Comparison examples · 39");
  const useBehavior = panel.getByRole("link", { name: "Use this behavior" });
  expect(useBehavior.getAttribute("href")).toBe("/extract?concept=uppercase");
  await user.click(steps().getByRole("link", { name: "Create file" }));
  expect((await screen.findByRole("combobox", { name: "Behavior" }) as HTMLSelectElement).value).toBe("uppercase");
  await user.click(steps().getByRole("link", { name: "Choose behavior" }));
  await screen.findByRole("region", { name: "Uppercase replies" });
});

it.each(["extract", "recover"])("hands off the exact %s output only after a matching readback", async (command) => {
  const id = `${command}-job`;
  sessionStorage.setItem(`tenet.job.${command}`, id);
  const digest = "output-digest";
  let readback = "wrong-digest";
  const job = { id, argv: [command], state: "done", exit_code: 0, started: 1, finished: 2 };
  mockWorkspace(Promise.resolve(Response.json({ files: [file] })), {
    "/api/jobs?limit=100": { jobs: [job] },
    [`/api/jobs/${id}/result`]: { ok: true, data: {
      path: `/workspace/files/${otherFile.name}`, behavior_digest: digest,
      method: "fixture", layers: [], warnings: [], status: "exact", writers: [],
    } },
  });
  const fetchWorkspace = globalThis.fetch;
  vi.stubGlobal("fetch", (url: string) => url === "/api/files/" + encodeURIComponent(otherFile.name) ?
    Promise.resolve(Response.json({ manifest: {
      digests: { behavior_digest: readback }, binding: { source: {} },
      ops: [], conventions: { layer_index: "zero_based_block" },
    } })) : fetchWorkspace(url));
  const user = userEvent.setup();
  render(<MemoryRouter initialEntries={["/extract?concept=uppercase"]}><JobsProvider><ExtractPage /></JobsProvider></MemoryRouter>);
  if (command === "recover") await user.click(screen.getByRole("tab", { name: "Recover from checkpoints" }));
  await screen.findByText("Run finished. The saved file could not be verified.");
  expect(screen.queryByRole("link", { name: "Try it" })).toBeNull();
  expect(steps().queryByRole("link", { name: "Evaluate this file" })).toBeNull();
  readback = digest;
  await user.click(screen.getByRole("button", { name: "Retry file check" }));
  const evaluate = await steps().findByRole("link", { name: "Evaluate this file" });
  const output = { file: otherFile.name, digest };
  expect(screen.getByRole("link", { name: "Inspect this file" }).getAttribute("href")).toBe(`/inspect?${new URLSearchParams(output)}`);
  expect(evaluate.getAttribute("href")).toBe(`/evaluate?${new URLSearchParams(output)}`);
  expect(steps().getByRole("link", { name: "Inspect" }).getAttribute("href"))
    .toBe(`/inspect?${new URLSearchParams({ concept: "uppercase", ...output })}`);
});

it("associates the current Distill validation with Train LoRA", async () => {
  mockWorkspace(Promise.resolve(Response.json({ files: [file] })), {
    "/api/workspace": { root: "/workspace", runs_root: "/runs" },
    "/api/inputs": { inputs: [{ kind: "training-pool", name: "pool.jsonl", value: "pool.jsonl", source: "workspace" }] },
  });
  const user = userEvent.setup();
  render(<MemoryRouter><JobsProvider><Distill /></JobsProvider></MemoryRouter>);
  await screen.findByRole("option", { name: /^base/ });
  await user.selectOptions(screen.getByRole("combobox", { name: "Model" }), "base");
  await screen.findByRole("option", { name: "pool.jsonl" });
  await user.selectOptions(screen.getByLabelText("Training examples (.jsonl)"), "pool.jsonl");
  const button = (description?: string) => screen.getByRole<HTMLButtonElement>("button", {
    name: "Train LoRA", ...(description ? { description } : {}),
  });
  await waitFor(() => expect(button().disabled).toBe(false));
  await user.click(screen.getByText("Advanced"));
  const output = screen.getByRole("textbox", { name: "Output folder" });
  await user.clear(output);
  expect(button("Give an output folder.").disabled).toBe(true);
  await user.type(output, "/runs/new-output");
  expect(button().disabled).toBe(false);
  expect(screen.queryByText("Give an output folder.")).toBeNull();
});

it.each([
  [Inspect, "Reading steering files…", true],
  [TunePage, "Reading steering file…", false],
  [Distill, "Loading teacher files…", true],
] as const)("distinguishes loading from an empty workspace on %s", async (Page, loading, variants) => {
  let resolve!: (response: Response) => void;
  const promise = new Promise<Response>((done) => { resolve = done; });
  mockWorkspace(promise);
  const user = userEvent.setup();
  render(<MemoryRouter initialEntries={[`/page?${fileQuery}`]}><JobsProvider>
    <InferenceStatusContext.Provider value={{
      info: inference(variants ? [{
        name: "sample", kind: "file", source: file.name,
        files: [{ label: "sample", behavior_digest: file.behavior_digest, multiplier: 1 }],
      }] : []), refresh: vi.fn(),
    }}>
      <Page />
    </InferenceStatusContext.Provider>
  </JobsProvider></MemoryRouter>);
  screen.getByText(loading);
  expect(screen.queryByRole("link", { name: "Create steering file" })).toBeNull();
  resolve(Response.json({ files: [] }));
  expect((await screen.findByRole("link", { name: "Create steering file" })).getAttribute("href")).toBe("/create");
  expect(screen.queryByText(loading)).toBeNull();
  expect(!!screen.queryByRole("button", { name: "Add to workspace" })).toBe(variants);
  if (Page === Inspect) {
    expect(screen.queryByRole("button", { name: "Inspect capture" })).toBeNull();
    await user.click(screen.getByRole("button", { name: "Capture a new direction" }));
    screen.getByRole("button", { name: "Inspect capture" });
    await user.click(screen.getByRole("button", { name: "Back to steering files" }));
    screen.getByRole("button", { name: "Add to workspace" });
  }
  if (Page === Distill) {
    const train = screen.getByRole("button", { name: "Train LoRA", description: "Choose a steering file and training examples to continue" });
    expect((train as HTMLButtonElement).disabled).toBe(true);
  }
});
