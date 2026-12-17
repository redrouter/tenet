// @vitest-environment jsdom
import { cleanup, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import type { Job } from "../api/types";
import { finished } from "../pages/Evaluate/laneFixture";
import { CreatePage } from "./Create";
import type { Engine } from "./engine";
import { body, off, open, ready, refuse, small } from "./fixture";
import { freeName, outName } from "./names";

afterEach(() => { cleanup(); sessionStorage.clear(); vi.unstubAllGlobals(); });

const side = { count: 44 };
const concise = { name: "concise", title: "Shorter replies", description: "Answers briefly", track: "behavior", intent: "suppress", language: "en",
  licence: "MIT", paired: true, keep_refused: [], source: null, positive: side, negative: side, counts: { positive: 44, negative: 44 },
  warnings: [], origin: "bundled", data_status: "ready" };
const refers = (set: string, licence: string | null) => ({ count: null, ref: { set, category: null, exclude_holds: [], licence } });
const sealed = { ...concise, name: "refusal-general", title: "General refusal", track: "refusal", positive: refers("HarmBench", "MIT"), data_status: "needs_setup" };
const unregistered = { ...sealed, name: "political-censorship", title: "Censorship", positive: refers("deccp", null), data_status: "unregistered" };
const methods = [{ name: "easysteer_diffmean", operation: "add", source: "Mean difference", intents: ["induce", "suppress"], positions: ["last"], defaults: {}, parameters: {} }];
const NAME = "concise-small-1b-easysteer-diffmean.tenet.safetensors";
const COPY = NAME.replace(".tenet", "-2.tenet");
const argvFor = (out: string, ...more: string[]) => ["extract", "--concept", "concise", "--method", "easysteer_diffmean", "--model", "small-1b",
  "--out", out, "--seed", "0", "--device", "mps", "--workspace", "/work", ...more, "--json"];

/** One build: the job stays running until `finish`, which also publishes its file. */
function create(start: Engine, files: string[] = [], responses: Record<string, unknown> = {}) {
  const state = { job: null as Job | null, files: [...files], result: {} as unknown, end: (_: Response) => {} };
  const submit = vi.fn((init?: RequestInit) => {
    server.calls.push("build");
    return (state.job = { ...finished, id: "b1", argv: body(init).argv, label: body(init).label, state: "running", finished: null, exit_code: null,
      attempt: submit.mock.calls.length });
  });
  const list = () => ({ jobs: state.job ? [state.job] : [] });
  const server = open(<CreatePage />, "/create", start, {
    "/api/concepts": { concepts: [concise, sealed, unregistered] }, "/api/methods": { methods },
    "/api/files": () => ({ files: state.files.map((name) => ({ name, behavior_digest: name })) }),
    "/api/jobs?limit=100": list, "/api/jobs": submit, "/api/jobs/b1": () => state.job,
    "/api/jobs/b1/events": () => new Promise<Response>((end) => { state.end = end; }),
    "/api/jobs/b1/cancel": () => (state.job = { ...state.job!, state: "cancelled", finished: 4 }), "/api/jobs/b1/result": () => state.result, ...responses,
  });
  const finish = (exit_code: number, result: unknown) => {
    state.result = result;
    state.job = { ...state.job!, state: exit_code ? "failed" : "done", finished: 4, exit_code };
    const out = state.job.argv[state.job.argv.indexOf("--out") + 1]!;
    if (!exit_code && !state.files.includes(out)) state.files.push(out);
    state.end(new Response("")); // the server closes the event stream when a job ends
  };
  return { server, submit, finish, user: userEvent.setup() };
}
const argv = (submit: ReturnType<typeof create>["submit"]) => body(submit.mock.calls.at(-1)![0]).argv;
const done = (out: string) => ({ ok: true, data: { path: `/work/files/${out}`, behavior_digest: "d1", method: "m", layers: [3], n_pos: 44, n_neg: 44, warnings: [] } });
const buildButton = () => screen.findByRole<HTMLButtonElement>("button", { name: "Build steering file" });

it("names files by behavior, model and method and numbers the next free name", () => {
  expect(outName("concise", "qwen3.5-4b", "diff_means")).toBe("concise-qwen3.5-4b-diff-means.tenet.safetensors");
  expect(outName("concise", "other", "diff_means")).not.toBe(outName("concise", "small", "diff_means"));
  expect(freeName(NAME, [])).toBe(NAME);
  expect(freeName(NAME, [NAME.toUpperCase(), COPY])).toBe(NAME.replace(".tenet", "-3.tenet"));
  const long = `${"x".repeat(182)}.tenet.safetensors`;
  expect(freeName(long, [long])).toBe(`${"x".repeat(180)}-2.tenet.safetensors`);
});

it("builds under a name with the model in it, then links to the new file", async () => {
  const { submit, finish, user } = create(ready);
  await user.click(await screen.findByRole("radio", { name: /Shorter replies/ }));
  await screen.findByText(NAME);
  expect(screen.queryByRole("button", { name: "Unload chat and build" })).toBeNull(); // 2 × 3 GB fits 16 GB
  await user.click(await buildButton());
  expect(argv(submit)).toEqual(argvFor(NAME)); // "mps:0" is not a device the command accepts
  await screen.findByText("Building Shorter replies…");
  expect(screen.queryByRole("button", { name: "Build steering file" })).toBeNull();
  finish(0, done(NAME));
  expect((await screen.findByRole("link", { name: "Try it →" })).getAttribute("href")).toBe(`/try?file=${NAME}&digest=d1`);
  await user.click(screen.getByRole("button", { name: "Build again" }));
  await user.click(await buildButton());
  expect(argv(submit)).toEqual(argvFor(COPY));
});

it.each([NAME, NAME.replace("small", "Small")])("keeps %s unless Replace is chosen", async (existing) => {
  const { submit, user } = create(ready, [existing], { "/api/workspace": { root: "/work/$USER" } });
  await user.click(await screen.findByRole("radio", { name: /Shorter replies/ }));
  const choice = within(await screen.findByRole("group", { name: `${existing} is already in your library.` }));
  expect((choice.getByRole("radio", { name: /Keep both/ }) as HTMLInputElement).checked).toBe(true);
  await user.click(screen.getByText("Command"));
  await user.click(screen.getByRole("button", { name: "Copy command" }));
  expect(await navigator.clipboard.readText()).toBe(screen.getByText(/^tenet extract/).textContent);
  expect(screen.getByText(/^tenet extract/).textContent).toContain("--workspace '/work/$USER'");
  expect(screen.getByText(/^tenet extract/).textContent).not.toContain("--overwrite");
  await user.click(choice.getByRole("radio", { name: /Replace/ }));
  // Choosing a behavior again goes back to the safe default.
  await user.click(screen.getByRole("radio", { name: /Shorter replies/ }));
  expect(screen.getByText(/^tenet extract/).textContent).toContain(COPY);
  await user.click(screen.getByRole("radio", { name: /Replace/ }));
  await user.click(await buildButton());
  expect(argv(submit)).toEqual(argvFor(existing, "--overwrite").map((a) => a === "/work" ? "/work/$USER" : a));
});

it("does not build while the existing names are unknown", async () => {
  const { user } = create(ready, [], { "/api/files": refuse(500, {}) });
  await user.click(await screen.findByRole("radio", { name: /Shorter replies/ }));
  await screen.findByText(/Could not read the files in your library/);
  expect((await buildButton()).disabled).toBe(true);
});

it("disables a behavior whose source is not registered and asks for setup where that can help", async () => {
  const { submit, user } = create(ready);
  await user.click(await screen.findByText("Safety and refusal behaviors"));
  const never = screen.getByRole<HTMLButtonElement>("radio", { name: /Censorship/ });
  expect(never.disabled).toBe(true);
  within(never).getByText("Cannot be built. Its example set (deccp) is not registered in Tenet.");
  const setup = screen.getByRole("radio", { name: /General refusal/ });
  within(setup).getByText("Needs setup first");
  await user.click(setup);
  await screen.findByText(/built from the HarmBench evaluation set/);
  expect((await buildButton()).disabled).toBe(true);
  await user.click(screen.getByRole("checkbox", { name: /I have done this/ }));
  await user.click(await buildButton());
  expect(argv(submit)).toContain("refusal-general");
});

it("offers to unload chat when two copies may not fit, builds on the same model and loads it again", async () => {
  const start = { ...ready, models: [{ ...small, memory_estimate_bytes: 9e9 }] };
  const poll = vi.fn().mockReturnValueOnce(start).mockReturnValueOnce({ ...start, state: "unloading" })
    .mockReturnValueOnce(off).mockReturnValue(ready);
  const { server, submit, finish, user } = create(start, [], { "/api/engine": poll });
  await user.click(await screen.findByRole("radio", { name: /Shorter replies/ }));
  await screen.findByText(/Two copies need about 18.0 GB \(an estimate\). This device has 16.0 GB./);
  await user.click(screen.getByRole("button", { name: "Unload chat and build" }));
  await screen.findByText(/You can load small-1b again afterwards/, {}, { timeout: 3000 });
  expect(server.calls).toEqual(["unload", "build"]);
  expect(argv(submit)).toEqual(argvFor(NAME));
  finish(1, { ok: false, data: null, error: { code: "extract_failed", message: "The two sides do not differ" } });
  await screen.findByText("The two sides do not differ");
  // The engine reports no model now; a second try still knows which one to use.
  await user.click(await buildButton());
  expect(argv(submit)).toEqual(argvFor(NAME));
  await screen.findByText("Building Shorter replies…");
  finish(0, done(NAME));
  await screen.findByText("Your steering file is ready.");
  await user.click(screen.getByRole("button", { name: "Load small-1b again" }));
  expect(server.loads).toEqual([{ model: "small-1b", device: "mps" }]);
  await waitFor(() => expect(screen.queryByText(/Chat is unloaded/)).toBeNull());
});

it("does not build when unloading fails", async () => {
  const { submit, user } = create({ ...ready, models: [{ ...small, memory_estimate_bytes: 9e9 }] }, [],
    { "/api/engine/unload": refuse(409, { detail: "A model is loading" }) });
  await user.click(await screen.findByRole("radio", { name: /Shorter replies/ }));
  await user.click(await screen.findByRole("button", { name: "Unload chat and build" }));
  await screen.findByText("Chat was not unloaded, so the build did not start: A model is loading");
  expect(submit).not.toHaveBeenCalled();
});

it.each([
  ["the model's memory estimate", { ...ready, models: [{ ...small, memory_estimate_bytes: null }] }],
  ["this device's memory", { ...ready, devices: { auto: "mps", devices: [{ ...ready.devices!.devices[0]!, total_bytes: null }] } }],
])("says when %s is unknown and still builds", async (what, engine) => {
  const { user } = create(engine);
  await user.click(await screen.findByRole("radio", { name: /Shorter replies/ }));
  await screen.findByText(new RegExp(`Whether both fit is unknown, because ${what} is unknown`));
  await waitFor(async () => expect((await buildButton()).disabled).toBe(false));
});

it("cancels a build, also after leaving the page and coming back", async () => {
  const first = create(ready);
  await first.user.click(await screen.findByRole("radio", { name: /Shorter replies/ }));
  await first.user.click(await buildButton());
  await screen.findByText("Building Shorter replies…");
  cleanup();
  const files: { name: string }[] = [];
  const { user } = create(ready, [], { "/api/files": () => ({ files }), "/api/jobs?limit=100": { jobs: [{ ...finished, id: "b1", state: "running", finished: null }] },
    "/api/jobs/b1/cancel": { ...finished, id: "b1", state: "cancelled" } });
  await screen.findByText("Building Shorter replies…");
  await screen.findByText(NAME);
  files.push({ name: NAME }); // The subprocess wrote the file just before cancellation.
  await user.click(screen.getByRole("button", { name: "Cancel" }));
  await screen.findByText(/Cancelled. The build may already have written/);
  await screen.findByRole("radio", { name: `Keep both. Save the new one as ${COPY}` });
});

it("keeps the reason on screen when the server refuses the build, and asks for a model when none is loaded", async () => {
  const { user } = create(ready, [], { "/api/jobs": refuse(503, { detail: "The job queue is closed" }) });
  await user.click(await screen.findByRole("radio", { name: /Shorter replies/ }));
  await user.click(await buildButton());
  await screen.findByText(/The job queue is closed/);
  cleanup();
  const second = create(off);
  await second.user.click(await screen.findByRole("radio", { name: /Shorter replies/ }));
  expect((await screen.findByRole("link", { name: "Set up compute" })).getAttribute("href")).toBe("/compute");
});
