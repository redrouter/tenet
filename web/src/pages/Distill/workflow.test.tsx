// @vitest-environment jsdom
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { createClient } from "../../api/client";
import type { DistillSummary } from "../../api/commands";
import type { Job } from "../../api/types";
import type { Envelope, InputEntry } from "../../api/workspace";
import { JobsProvider } from "../../jobs/JobsProvider";
import { Distill } from "./Distill";

const source = { hf_repo: "example/base", revision: "fixture" };
const first = {
  name: "style.tenet.safetensors", behavior_digest: "style-digest", binding: { source },
};
const second = {
  name: "other.tenet.safetensors", behavior_digest: "other-digest",
  binding: { source: { ...source, hf_repo: "example/other" } },
};
const pool: InputEntry = {
  name: "examples.jsonl", value: "/workspace/inputs/examples.jsonl", kind: "training-pool",
  source: "workspace", counts: { target: 1, benign: 1 },
};
const uploadedPool = { ...pool, name: "uploaded.jsonl", value: "/workspace/inputs/uploaded.jsonl" };
const argv = [
  "distill", "--model", "base", "--stack", "/workspace/files/style.tenet.safetensors@1",
  "--pool", pool.value, "--out", "/runs/completed", "--rank", "16", "--steps", "100", "--json",
];
const job: Job = {
  id: "distill-example", label: "distill", argv, command: "distill", state: "done",
  created: 1, started: 2, finished: 5, exit_code: 0, progress: null,
};

function mount(overrides: Record<string, unknown> = {}, url = "/distill") {
  const user = userEvent.setup();
  const submit = vi.fn((args: string[]) => ({ ...job, argv: args }));
  const upload = vi.fn(() => ({ input: uploadedPool }));
  const data: Record<string, unknown> = {
    "/api/workspace": { root: "/workspace", runs_root: "/runs" },
    "/api/jobs?limit=100": { jobs: [] },
    "/api/models": { models: [
      { name: "base", repo: source.hf_repo, revision: source.revision },
      { name: "other", repo: second.binding.source.hf_repo, revision: source.revision },
    ] },
    "/api/inference": { enabled: false },
    "/api/files": { files: [first, second] },
    "/api/inputs": { inputs: [
      pool, { ...pool, name: "bundled.jsonl", source: "bundled", value: "bundled:examples" },
      { ...pool, name: "prompts.json", kind: "prompt-list", value: "prompts.json" },
    ] },
    ...overrides,
  };
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    if (path === "/api/jobs" && init?.method === "POST") return Response.json(submit(JSON.parse(String(init.body)).argv));
    if (path === "/api/inputs/training-pool?filename=uploaded.jsonl" && init?.method === "POST") {
      return Response.json(upload());
    }
    return path in data ? Response.json(data[path]) : new Response(null, { status: 404 });
  });
  render(<MemoryRouter initialEntries={[url]}><JobsProvider client={createClient()}><Distill /></JobsProvider></MemoryRouter>);
  return { user, submit, upload };
}

afterEach(() => { cleanup(); sessionStorage.clear(); vi.unstubAllGlobals(); });

const train = () => screen.getByRole<HTMLButtonElement>("button", { name: "Train LoRA" });
const examples = () => screen.getByRole<HTMLSelectElement>("combobox", { name: "Training examples (.jsonl)" });

it("selects workspace examples and uploads JSONL beside the format guide", async () => {
  const { user, upload } = mount();
  screen.getByText("Optional and experimental.");
  await screen.findByRole("option", { name: pool.name });
  expect(within(examples()).queryByRole("option", { name: "prompts.json" })).toBeNull();
  expect(within(examples()).queryByRole("option", { name: "bundled.jsonl" })).toBeNull();
  await user.selectOptions(examples(), pool.value);
  const dataset = within(screen.getByRole("region", { name: "Training examples" }));
  dataset.getByText("target · 1");
  dataset.getByText("benign · 1");
  await user.selectOptions(examples(), "@upload");
  const file = dataset.getByLabelText<HTMLInputElement>("Training examples (.jsonl) file");
  expect(file.accept).toBe(".jsonl");
  expect(dataset.getByRole("link", { name: "Required dataset format" }).getAttribute("href"))
    .toMatch(/\/docs\/distillation\.md#distillation-experimental$/);
  const rows = [
    { prompt: "Say hello in uppercase.", kind: "target" },
    { prompt: "Name a green vegetable.", kind: "benign" },
  ];
  await user.upload(file, new File([rows.map((row) => JSON.stringify(row)).join("\n")], uploadedPool.name));
  await waitFor(() => expect(examples().value).toBe(uploadedPool.value));
  expect(upload).toHaveBeenCalledOnce();
});

it("keeps stack and output validation while submitting the same command arguments", async () => {
  const { user, submit } = mount();
  await screen.findByRole("option", { name: pool.name });
  await user.selectOptions(examples(), pool.value);
  await waitFor(() => expect(train().disabled).toBe(false));
  screen.getByText(/^\/runs\/distill\/style-/);
  const files = within(screen.getByRole("region", { name: "Steering files to imitate" }));
  await user.click(files.getByRole("button", { name: "Add file" }));
  expect(train().disabled).toBe(true);
  screen.getByText("Choose a steering file and training examples to continue");
  await user.selectOptions(files.getByRole("combobox", { name: "Teacher file 2" }), second.name);
  expect(train().disabled).toBe(true);
  screen.getByText(`${second.name} requires a different base model.`);
  await user.click(files.getByRole("button", { name: "Remove file 2" }));
  const strength = files.getByRole("spinbutton", { name: "Strength 1" });
  await user.clear(strength);
  screen.getByText("Enter a strength for each teacher file.");
  expect(train().disabled).toBe(true);
  await user.type(strength, "1");
  await user.click(screen.getByText("Advanced"));
  const output = screen.getByRole("textbox", { name: "Output folder" });
  await user.clear(output);
  expect(screen.getByRole("button", { name: "Train LoRA", description: "Give an output folder." }))
    .toHaveProperty("disabled", true);
  await user.type(output, "/runs/completed");
  screen.getByText("/runs/completed", { selector: "code" });
  await user.click(train());
  expect(submit).toHaveBeenCalledExactlyOnceWith(argv);
});

it("keeps linked strengths and stacks external files in form order", async () => {
  const query = new URLSearchParams({ file: first.name, digest: first.behavior_digest, strength: "0.7" });
  const { user, submit } = mount({}, `/distill?${query}`);
  const strength = screen.getByRole<HTMLInputElement>("spinbutton", { name: "Strength 1" });
  await waitFor(() => expect(strength.value).toBe("0.7"));
  await user.click(screen.getByRole("button", { name: "Add file" }));
  await user.selectOptions(screen.getByRole("combobox", { name: "Teacher file 2" }), "@other");
  await user.type(screen.getByRole("textbox", { name: "Teacher file 2 server path" }), "/fixtures/other.tenet.safetensors");
  await user.selectOptions(screen.getByRole("combobox", { name: "Model" }), "base");
  await user.selectOptions(examples(), pool.value);
  await user.click(train());
  expect(submit).toHaveBeenCalledExactlyOnceWith([
    "distill", "--model", "base", "--stack", "/workspace/files/style.tenet.safetensors@0.7",
    "--stack", "/fixtures/other.tenet.safetensors@1", "--pool", pool.value, "--out",
    expect.stringMatching(/^\/runs\/distill\/style-/), "--rank", "16", "--steps", "100", "--json",
  ]);
});

const summary = {
  experimental: true, steps: 1, losses: [{ step: 1, loss: 1, teacher_kl: 0.5, base_kl: 0.5 }],
  gpu_seconds: 0, gpu_time_method: "cpu_no_gpu", elapsed_seconds: 2,
  adapter_digest: "fixture-adapter", adapter_config_digest: "fixture-config",
  teacher_stack_digests: [first.behavior_digest], application: "base_plus_adapter_without_steering",
  repaired_file: null, identity: { model: source },
} satisfies Omit<DistillSummary, "repair_status"> & { identity: { model: typeof source } };

it("leads with the saved adapter and copies its folder from the completed job", async () => {
  sessionStorage.setItem("tenet.job.distill", job.id);
  const result = { ok: true, command: "distill", data: summary, error: null } satisfies Envelope<typeof summary>;
  const { user } = mount({ "/api/jobs?limit=100": { jobs: [job] }, [`/api/jobs/${job.id}/result`]: result });
  const run = within(await screen.findByRole("region", { name: "Training run" }));
  const heading = await run.findByRole("heading", { name: "Adapter saved" });
  expect(heading).toBe(run.getAllByRole("heading")[0]);
  run.getByText("Matching base model");
  run.getByText("base");
  run.getByText("example/base@fixture");
  run.getByText("Load the PEFT adapter with the matching base model and leave steering off.");
  expect(run.getByRole("link", { name: "How to use this adapter" }).getAttribute("href"))
    .toMatch(/\/docs\/distillation\.md#outputs$/);
  await user.click(run.getByRole("button", { name: "Copy Adapter folder" }));
  expect(await navigator.clipboard.readText()).toBe("/runs/completed/adapter");
  expect((await run.findByRole("link", { name: /Export original steering file/ })).getAttribute("href"))
    .toBe("/export?file=style.tenet.safetensors&digest=style-digest");
});

it("shows a failed result without claiming an adapter was saved", async () => {
  sessionStorage.setItem("tenet.job.distill", job.id);
  const result = { ok: false, command: "distill", data: null,
    error: { code: "usage", message: "pool must contain both target and benign prompts" },
  } satisfies Envelope<DistillSummary>;
  mount({
    "/api/jobs?limit=100": { jobs: [{ ...job, state: "failed", exit_code: 2 }] },
    [`/api/jobs/${job.id}/result`]: result,
  });
  const run = within(await screen.findByRole("region", { name: "Training run" }));
  await run.findByText(/pool must contain both target and benign prompts/);
  expect(run.queryByRole("heading", { name: "Adapter saved" })).toBeNull();
  expect(run.queryByRole("button", { name: "Copy Adapter folder" })).toBeNull();
});
