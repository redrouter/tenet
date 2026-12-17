// @vitest-environment jsdom
import { act, cleanup, renderHook, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { Activity } from "./Activity";
import { ComputePage } from "./Compute";
import { useEngineState, type Engine } from "./engine";
import { body, large, off, open, ready, refuse, small } from "./fixture";
import { finished } from "../pages/Evaluate/laneFixture";

afterEach(() => { cleanup(); sessionStorage.clear(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

function compute(start: Engine, responses: Record<string, unknown> = {}) {
  return { server: open(<ComputePage />, "/compute", start, responses), user: userEvent.setup() };
}
const card = async (name: string) => within((await screen.findByText(name, { selector: ".model-card strong" })).closest<HTMLElement>(".model-card")!);

it("states the download size on the button and starts only on that click", async () => {
  const { server, user } = compute(off);
  const model = await card("large-9b");
  model.getByText(/18.4 GB download · needs about 22 GB/);
  expect(server.loads).toEqual([]);
  await user.click(model.getByRole("button", { name: "Download 18.4 GB and load" }));
  expect(server.loads).toEqual([{ model: "large-9b", device: "auto", confirm_download: true }]);
  await screen.findByText("Loading into memory large-9b");
});

it("asks with the server's size when the size was not known before, and stops when declined", async () => {
  const loads: unknown[] = [];
  const { user } = compute({ ...off, models: [{ ...large, download_bytes: null }] }, {
    "/api/engine/load": (init: RequestInit) => (loads.push(body(init)), Response.json(
      { detail: { code: "download_required", model: "large-9b", download_bytes: 18.4e9 } }, { status: 409 })) });
  const confirm = vi.spyOn(window, "confirm").mockReturnValue(false);
  await user.click((await card("large-9b")).getByRole("button", { name: "Download and load" }));
  await waitFor(() => expect(confirm).toHaveBeenCalledWith("Download large-9b (18.4 GB) before loading?"));
  expect(loads).toEqual([{ model: "large-9b", device: "auto" }]);
});

it("loads, switches and unloads", async () => {
  const other = { ...small, name: "other-1b", repo: "example/other", recommended: false };
  const { server, user } = compute({ ...ready, models: [small, other] });
  (await card("small-1b")).getByText("Loaded");
  await user.click((await card("other-1b")).getByRole("button", { name: "Switch to this model" }));
  expect(server.loads).toEqual([{ model: "other-1b", device: "auto" }]);
  cleanup();
  const second = compute(ready);
  await second.user.click(await screen.findByRole("button", { name: "Unload the model to free memory" }));
  await waitFor(() => expect(screen.queryByText("Loaded")).toBeNull());
  await second.user.click((await card("small-1b")).getByRole("button", { name: "Load" }));
  expect(second.server.loads).toEqual([{ model: "small-1b", device: "auto" }]);
});

it("judges the fit for the chosen device and reloads the loaded model on it", async () => {
  const { server, user } = compute({ ...ready, models: [small, { ...large, cached: true, fits: false }] });
  (await card("large-9b")).getByText(/Probably too large for this device/);
  await user.selectOptions(screen.getByLabelText("Run on"), "cpu");
  expect(screen.queryByText(/Probably too large/)).toBeNull();
  await user.click((await card("small-1b")).getByRole("button", { name: "Reload on CPU only" }));
  expect(server.loads).toEqual([{ model: "small-1b", device: "cpu" }]);
});

it("shows why a load or an unload failed", async () => {
  const { user } = compute({ ...off, state: "error", model: "large-9b", error: "Not enough disk space for the download" },
    { "/api/engine/load": refuse(422, { detail: "MPS was requested but is not available" }) });
  await screen.findByText("Loading failed: Not enough disk space for the download");
  await user.click((await card("small-1b")).getByRole("button", { name: "Load" }));
  await screen.findByText("MPS was requested but is not available");
  cleanup();
  const second = compute(ready, { "/api/engine/unload": refuse(409, { detail: "A model is loading; wait for it to finish" }) });
  await second.user.click(await screen.findByRole("button", { name: "Unload the model to free memory" }));
  await screen.findByText("A model is loading; wait for it to finish");
});

it("ignores an engine answer that a newer one has overtaken", async () => {
  const answers: ((e: Engine) => void)[] = [];
  vi.stubGlobal("fetch", () => new Promise((resolve) => answers.push((e) => resolve(Response.json(e)))));
  const { result } = renderHook(() => useEngineState());
  act(() => result.current.refresh());
  await act(async () => answers[1]!(off));
  await waitFor(() => expect(result.current.engine?.state).toBe("off"));
  await act(async () => answers[0]!(ready));
  expect(result.current.engine?.state).toBe("off");
});

it("keeps a failed cancel in Activity after the job list is read again", async () => {
  let poll = () => {};
  vi.spyOn(globalThis, "setInterval").mockImplementation(((run: () => void, ms: number) => (ms === 5000 && (poll = run), 0)) as never);
  const job = { ...finished, id: "a", label: "Build poems", state: "running", finished: null };
  const { requests } = open(<Activity onClose={() => {}} />, "/", off, { "/api/jobs?limit=100": { jobs: [job] },
    "/api/jobs/a/events": () => new Promise(() => {}), "/api/jobs/a/cancel": refuse(500, { detail: "still stopping" }) });
  const reads = () => requests.mock.calls.filter(([url]) => url === "/api/jobs?limit=100").length;
  (await screen.findByRole("button", { name: "Cancel" })).click();
  await screen.findByText(/still stopping/);
  const before = reads();
  await act(async () => poll());
  expect(reads()).toBe(before + 1);
  screen.getByText(/still stopping/);
});
