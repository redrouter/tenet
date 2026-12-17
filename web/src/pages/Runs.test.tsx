// @vitest-environment jsdom
import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import type { Job } from "../api/types";
import { file, finished as savedJob, openPage } from "./Evaluate/laneFixture";
import { Runs } from "./Runs";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });
const finished: Job = { ...savedJob, state: "done" };

it("offers steering file creation on empty history", async () => {
  openPage(<Runs />, "/runs");
  await screen.findByText("No runs yet. Jobs you start in this workspace appear here.");
  const create = screen.getByRole("link", { name: "Create a steering file" });
  expect(create.getAttribute("href")).toBe("/create");
  expect(screen.queryByRole("table")).toBeNull();
});

it("aligns active and finished columns and shows status, progress and elapsed separately", async () => {
  const queued = { ...finished, id: "queued", label: "Count words", state: "queued", started: null, finished: null };
  const running = { ...queued, id: "running", label: "Format text", state: "running", started: Date.now() / 1000,
    progress: { step: 2, total: 5, message: "Checking examples" } };
  const jobs = [queued, running, finished, ...["failed", "cancelled", "interrupted"].map(state => ({
    ...finished, id: state, state,
  }))];
  const request = openPage(<Runs />, "/runs", {
    "/api/jobs?limit=100": { jobs },
    "/api/jobs/queued/events": () => new Promise(() => {}),
    "/api/jobs/running/events": () => new Promise(() => {}),
  });
  const active = await screen.findByRole("table", { name: "Active" });
  const history = screen.getByRole("table", { name: "Finished" });
  const headers = (table: HTMLElement) => within(table).getAllByRole("columnheader") as HTMLTableCellElement[];
  expect(headers(active).map(th => th.textContent)).toEqual(["Run", "Status", "Progress", "Created", "Elapsed"]);
  expect(headers(history).map(th => th.outerHTML)).toEqual(headers(active).map(th => th.outerHTML));
  for (const label of ["Queued", "Running", "Completed", "Failed", "Cancelled", "Interrupted"]) {
    expect(screen.getByText(label).classList.contains("status-badge")).toBe(true);
  }
  const cells = within(within(active).getByRole("row", { name: /Format text/ })).getAllByRole("cell");
  expect(cells[0]?.textContent).toBe("Running");
  const progress = within(cells[1]!).getByRole("progressbar") as HTMLProgressElement;
  expect([progress.value, progress.max]).toEqual([2, 5]);
  expect(cells[1]?.textContent).toContain("Step 2 of 5");
  expect(cells[3]?.textContent).toMatch(/\d+s$/);
  const completed = within(history).getByRole("row", { name: /Completed/ });
  expect(within(completed).getByText("Completed").getAttribute("data-tone")).toBe("success");
  expect(within(completed).getAllByRole("cell")[3]?.textContent).toBe("1s");

  fireEvent.click(screen.getByRole("button", { name: "Format text" }));
  expect(screen.getByRole("button", { name: "Cancel run" })).toBeTruthy();
  expect(request.mock.calls.some(([url]) => url.endsWith("/result"))).toBe(false);
});

const created: Job = { ...finished, id: "created", command: "extract", argv: ["extract", "--json"], label: "Create poems file" };
const output = `/work/files/${file.name}`;

it("shows a verified output and Inspect file before the technical details", async () => {
  const request = openPage(<Runs />, "/runs", {
    "/api/jobs?limit=100": { jobs: [created] },
    "/api/jobs/created/result": { ok: true, data: { path: output, behavior_digest: file.behavior_digest } },
    "/api/jobs/created/events": new Response('data: {"type":"log","line":"File saved"}\n\n'),
  });
  fireEvent.click(await screen.findByRole("button", { name: created.label! }));
  const inspect = await screen.findByRole("link", { name: "Inspect file" });
  expect(inspect.getAttribute("href")).toBe(`/inspect?file=${file.name}&digest=${file.behavior_digest}`);
  const details = screen.getByText("Run details").closest("details")!;
  expect(details.open).toBe(false);
  expect(details.contains(screen.getByText(file.name))).toBe(false);
  expect(details.contains(inspect)).toBe(false);
  expect(within(details).getByText("Exit code").textContent).toBe("Exit code 0");
  expect(within(details).getByText("Command")).toBeTruthy();
  expect(within(details).getByText("Result JSON")).toBeTruthy();
  expect(request.mock.calls.some(([url]) => url.endsWith("/events"))).toBe(false);

  fireEvent.click(within(details).getByText("Run details"));
  fireEvent.click(within(details).getByText("Log"));
  await within(details).findByText("File saved");
});

it.each([
  { path: output, behavior_digest: "previous" },
  { path: `/other/files/${file.name}`, behavior_digest: file.behavior_digest },
])("withholds Inspect file for an unverified output ($path, $behavior_digest)", async data => {
  openPage(<Runs />, "/runs?job=created", {
    "/api/jobs?limit=100": { jobs: [created] },
    "/api/jobs/created/result": { ok: true, data },
  });
  await screen.findByText(file.name);
  expect(screen.queryByRole("link", { name: "Inspect file" })).toBeNull();
});

it("rejects result data outside a command envelope", async () => {
  openPage(<Runs />, "/runs?job=created", {
    "/api/jobs?limit=100": { jobs: [created] },
    "/api/jobs/created/result": { path: output, behavior_digest: file.behavior_digest },
  });
  await screen.findByText("The job did not return a command envelope");
  expect(screen.queryByRole("link", { name: "Inspect file" })).toBeNull();
  expect(screen.queryByText("Result JSON")).toBeNull();
});

it.each(["done", "failed"])("opens a recorded evaluation report from a %s run", async state => {
  openPage(<Runs />, "/runs?job=saved", {
    "/api/jobs?limit=100": { jobs: [{ ...finished, state }] },
    "/api/jobs/saved/result": {
      ok: state === "done",
      data: { report: "/reports/poems.json" },
      error: state === "failed" ? { message: "A check failed" } : null,
    },
  });
  const report = await screen.findByRole("link", { name: "Open evaluation report" });
  expect(report.getAttribute("href")).toBe("/evaluate?view=report&job=saved");
  if (state === "failed") {
    expect(screen.getByText("A check failed")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Retry run" })).toBeTruthy();
  }
});

it("offers retry for an interrupted run without a result", async () => {
  openPage(<Runs />, "/runs?job=saved", {
    "/api/jobs?limit=100": { jobs: [{ ...finished, state: "interrupted" }] },
    "/api/jobs/saved/result": Response.json({ detail: "Command did not produce a JSON envelope" }, { status: 409 }),
  });
  await screen.findByText("Run interrupted.");
  expect(screen.getByRole("button", { name: "Retry run" })).toBeTruthy();
});

const failed: Job = {
  ...finished,
  command: "tenet eval quick --json",
  argv: ["eval", "quick", "--json"],
  created: "2026-01-01T00:00:00+00:00",
  started: "2026-01-01T00:00:01+00:00",
  finished: "2026-01-01T00:00:02+00:00",
  state: "failed",
  exit_code: 6,
};
const queuedRetry: Job = { ...failed, attempt: 2, state: "queued", started: null, finished: null, exit_code: null };
const cancelledRetry: Job = { ...queuedRetry, state: "cancelled", finished: "2026-01-01T00:00:04+00:00" };
const failedResult = {
  ok: false,
  command: "eval quick",
  data: { report: "/reports/poems.json" },
  error: { code: "hard_constraint_failed", message: "Fixture failure" },
};

it("does not request or display the previous result after cancelling a queued retry", async () => {
  // The API keeps the first attempt's stdout until the next attempt starts.
  const result = vi.fn(() => failedResult);
  const requeue = vi.fn(() => queuedRetry);
  openPage(<Runs />, "/runs?job=saved", {
    "/api/jobs?limit=100": { jobs: [failed] },
    "/api/jobs/saved/result": result, "/api/jobs/saved/requeue": requeue,
    "/api/jobs/saved/cancel": cancelledRetry,
    "/api/jobs/saved/events": () => new Promise(() => {}),
  });
  await screen.findByText("Fixture failure");
  expect(screen.getByRole("link", { name: "Open evaluation report" })).toBeTruthy();
  expect(screen.getByText("Result JSON")).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: "Retry run" }));
  const cancel = await screen.findByRole("button", { name: "Cancel run" });
  expect(requeue).toHaveBeenCalledWith(expect.objectContaining({ method: "POST" }));
  expect(screen.queryByText("Fixture failure")).toBeNull();
  expect(result).toHaveBeenCalledTimes(1);

  fireEvent.click(cancel);
  await screen.findByText("This attempt did not run.");
  expect(screen.queryByText("Fixture failure")).toBeNull();
  expect(screen.queryByRole("link", { name: "Open evaluation report" })).toBeNull();
  expect(screen.queryByText("Result JSON")).toBeNull();
  expect(result).toHaveBeenCalledTimes(1);
});

it("restores keyboard focus to the selected row after Retry and Cancel move a deep-linked run", async () => {
  const user = userEvent.setup();
  openPage(<Runs />, "/runs?job=saved", {
    "/api/jobs/saved": failed,
    "/api/jobs/saved/result": { ...failedResult, data: null },
    "/api/jobs/saved/requeue": queuedRetry,
    "/api/jobs/saved/cancel": cancelledRetry,
    "/api/jobs/saved/events": () => new Promise(() => {}),
  });
  const selectedRow = (table: HTMLElement) => within(table).getByRole("button", { name: "Poems", expanded: true });
  const finishedTable = await screen.findByRole("table", { name: "Finished" });
  await waitFor(() => expect(document.activeElement).toBe(selectedRow(finishedTable)));

  await user.tab();
  expect(document.activeElement).toBe(screen.getByRole("button", { name: "Retry run" }));
  await user.keyboard("{Enter}");
  const activeTable = await screen.findByRole("table", { name: "Active" });
  await waitFor(() => expect(document.activeElement).toBe(selectedRow(activeTable)));
  expect(within(activeTable).getByText("Queued")).toBeTruthy();

  await user.tab();
  expect(document.activeElement).toBe(screen.getByRole("button", { name: "Cancel run" }));
  await user.keyboard("{Enter}");
  const cancelledTable = await screen.findByRole("table", { name: "Finished" });
  await waitFor(() => expect(document.activeElement).toBe(selectedRow(cancelledTable)));
  expect(within(cancelledTable).getByText("Cancelled")).toBeTruthy();
});

it("asks before downloading on retry and only resends after confirmation", async () => {
  const detail = { code: "download_required", model: "example", download_bytes: 1e9 };
  const requeue = vi.fn((init: RequestInit) => init.body ? queuedRetry : Response.json({ detail }, { status: 409 }));
  openPage(<Runs />, "/runs?job=saved", {
    "/api/jobs?limit=100": { jobs: [failed] }, "/api/jobs/saved/result": failedResult,
    "/api/jobs/saved/requeue": requeue, "/api/jobs/saved/events": () => new Promise(() => {}),
  });
  const user = userEvent.setup();
  await user.click(await screen.findByRole("button", { name: "Retry run" }));
  await user.click(await screen.findByRole("button", { name: "Cancel" }));
  expect(requeue).toHaveBeenCalledTimes(1);
  await user.click(screen.getByRole("button", { name: "Retry run" }));
  await user.click(await screen.findByRole("button", { name: "Download and start" }));
  await screen.findByRole("button", { name: "Cancel run" });
  expect(requeue).toHaveBeenLastCalledWith(expect.objectContaining({ body: JSON.stringify({ confirm_download: true }) }));
});

it("lists every missing judge and its size before retrying an evaluation", async () => {
  const detail = { code: "download_required", model: "evaluation judges", download_bytes: 3e9, judges: [
    { role: "primary", repo: "fixture/first", download_bytes: 1e9 },
    { role: "second", repo: "fixture/second", download_bytes: 2e9 },
  ] };
  const requeue = vi.fn(() => Response.json({ detail }, { status: 409 }));
  openPage(<Runs />, "/runs?job=saved", {
    "/api/jobs?limit=100": { jobs: [failed] }, "/api/jobs/saved/result": failedResult,
    "/api/jobs/saved/requeue": requeue, "/api/jobs/saved/events": () => new Promise(() => {}),
  });
  const user = userEvent.setup();
  await user.click(await screen.findByRole("button", { name: "Retry run" }));
  const modal = within(await screen.findByRole("alertdialog"));
  expect(modal.getByText("fixture/first (primary) · 1.0 GB")).toBeTruthy();
  expect(modal.getByText("fixture/second (second) · 2.0 GB")).toBeTruthy();
  await user.click(modal.getByRole("button", { name: "Cancel" }));
  expect(requeue).toHaveBeenCalledTimes(1);
});
