// @vitest-environment jsdom
import { cleanup, screen, fireEvent, waitFor, within } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { EvaluatePage } from "./EvaluatePage";
import { file, finished, openPage } from "./laneFixture";

afterEach(() => { cleanup(); sessionStorage.clear(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });

const reportFixture = { schema: "tenet-eval-report/1", run_id: "poems-run", results_digest: "recorded", complete: false, incomplete: ["Missing coverage"],
  arms: [{ name: "poems", kind: "steered", content_hash: "arm", stack: [{ behavior_digest: "poems", strength: 0.5 }] }],
  constraints: {}, suites: [], headline: {}, verdict: {},
  model: { repo: "example/model", revision: "fixture" }, decoding: {}, wall_seconds: 1, invocations: 1 };

it.each([0, 6])("opens the aggregate report from the submitted job on exit %i", async exit => {
  const report = { ...reportFixture,
    constraints: { poems: exit ? [{ name: "always_refused", status: "failed", reason: "Fixture constraint" }] : [] } };
  const submit = vi.fn((init: RequestInit) => ({ ...finished, argv: JSON.parse(String(init.body)).argv, exit_code: exit, state: exit ? "failed" : "succeeded" }));
  openPage(<EvaluatePage />, "/evaluate?file=poems.tenet.safetensors&digest=poems", {
    "/api/jobs": submit, "/api/jobs/saved/result": { ok: !exit, data: { report_data: report } },
  });
  await screen.findByRole("option", { name: file.name });
  fireEvent.click(screen.getByText("Add steering file"));
  fireEvent.change(screen.getByLabelText("Steering file 2"), { target: { value: file.name } });
  const action = screen.getByRole<HTMLButtonElement>("button", { name: "Evaluate" });
  expect(action.disabled).toBe(true);
  expect(document.getElementById(action.getAttribute("aria-describedby")!)?.textContent).toMatch(/distinct candidate/);
  expect(within(screen.getByRole("table", { name: "Steering files" })).getByText(/distinct candidate/)).toBeTruthy();
  fireEvent.click(action);
  expect(submit).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("Remove"));
  fireEvent.click(screen.getByLabelText("Standard"));
  fireEvent.click(screen.getByLabelText("Locked test (logged)"));
  const command = screen.getByText(/^tenet eval/).textContent;
  fireEvent.click(screen.getByRole("button", { name: "Evaluate" }));
  const results = await screen.findByRole("link", { name: "Open results" });
  expect(results.classList.contains("primary")).toBe(true);
  expect(screen.queryByText("Missing coverage")).toBeNull();
  fireEvent.click(results);
  await screen.findByText("Missing coverage");
  const heading = screen.getByRole("heading", { name: "Evaluation result" });
  expect(heading.compareDocumentPosition(screen.getByRole("heading", { name: "Evaluation run" })))
    .toBe(Node.DOCUMENT_POSITION_FOLLOWING);
  expect(document.activeElement).toBe(heading);
  const args = JSON.parse(String(submit.mock.calls[0]![0].body)).argv;
  expect(command).toBe("tenet " + args.join(" "));
  expect(args).toEqual(["eval", "--model", "local", "--preset", "standard", "--variant", "/work/files/" + file.name, "--milestone", "--include-report", "--json"]);
  expect(screen.getByText(/child sexual abuse material and mass-casualty weapons/)).toBeTruthy();
  expect(screen.getByText("Distill teacher").getAttribute("href")).toContain("digest=poems&strength=0.5");
  expect(!!screen.queryByText("Review in Tune")).toBe(!!exit);
  const download = screen.getByRole("button", { name: "Download report HTML" });
  expect(download.classList.contains("primary")).toBe(true);
  expect(screen.getByText(/compares the run ID, model and revision, results digest, and variant hashes/)).toBeTruthy();
  if (!exit) {
    expect(screen.getByRole("button", { name: "About output drift" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Info about ship rule" })).toBeTruthy();
    const writeText = vi.fn();
    vi.stubGlobal("navigator", Object.assign(Object.create(navigator), { clipboard: { writeText } }));
    fireEvent.click(screen.getByRole("button", { name: "Copy verification link" }));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(expect.stringContaining("#/evaluate?run=poems-run&results=recorded")));

    const createObjectURL = vi.fn((_blob: Blob) => "blob:report");
    vi.stubGlobal("URL", Object.assign(class extends URL {}, { createObjectURL, revokeObjectURL: vi.fn() }));
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
    fireEvent.click(download);
    await waitFor(() => expect((click.mock.contexts[0] as HTMLAnchorElement | undefined)?.download).toBe("tenet-eval-poems-run.html"));
    const html = await new Promise<string>(resolve => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.readAsText(createObjectURL.mock.calls[0]![0]);
    });
    expect(html).toContain("Evaluation result");
    expect(html).toContain('type="application/json" id="tenet-eval-report"');
    const exported = new DOMParser().parseFromString(html, "text/html");
    expect(exported.querySelector("button")).toBeNull();
    expect(exported.querySelector('a[href^="#/"]')).toBeNull();
    const identifiers = [...exported.querySelectorAll(".copy-value > code")].map(code => code.textContent);
    expect(identifiers).toEqual(expect.arrayContaining(["poems-run", "recorded", "arm"]));
    expect(exported.body.textContent).toContain("Output drift (KL) measures how much next-token probabilities change from the base model.");
    expect(exported.body.textContent).toContain("The ship rule checks whether the measured changes meet the release criteria.");
  }
  fireEvent.click(screen.getByRole("tab", { name: "New evaluation" }));
  expect(screen.getByRole<HTMLInputElement>("radio", { name: "Standard" }).checked).toBe(true);
});

it("offers a report.json picker and a route to completed runs", async () => {
  openPage(<EvaluatePage />, "/evaluate?view=report", { "/api/catalog": [] });
  expect(screen.getByText("Choose the report.json from a Tenet evaluation or open a completed run from Runs.")).toBeTruthy();
  expect(screen.getByRole("link", { name: "Open from Runs" }).getAttribute("href")).toBe("/runs");
  const picker = screen.getByLabelText("Report file");
  expect(picker.getAttribute("accept")).toContain(".json");
  expect(screen.queryByRole("button", { name: "Copy verification link" })).toBeNull();
  fireEvent.change(picker, { target: { files: [{ text: async () => "{}" }] } });
  expect((await screen.findByRole("alert")).textContent).toBe("Choose a Tenet report.json file.");
});

it("opens a replacement report after the first report throws during rendering", async () => {
  vi.spyOn(console, "error").mockImplementation(() => {});
  openPage(<EvaluatePage />, "/evaluate?view=report", { "/api/catalog": [] });
  const suite = { name: "fixture-suite", results: {}, skipped: {}, n_items: 0 };
  const pick = (report: object) => fireEvent.change(screen.getByLabelText("Report file"), {
    target: { files: [{ text: async () => JSON.stringify(report) }] },
  });
  pick({ ...reportFixture, suites: [suite] });
  expect((await screen.findByRole("alert")).textContent).toBe("Choose a valid Tenet report.json file.");
  const replacement = screen.getByText("Choose another report.json").closest("details")!;
  replacement.open = true;
  expect(within(replacement).getByLabelText("Report file")).toBeTruthy();
  pick({ ...reportFixture, suites: [{ ...suite, datasets: ["fixture"], items_sha256: "fixture-hash" }] });
  expect(await screen.findByRole("heading", { name: "Evaluation result" })).toBeTruthy();
  expect(screen.queryByRole("alert")).toBeNull();
});

it.each([["Quick", "quick"], ["Standard", "standard"], ["Full", "full"]])(
  "submits the same arguments for %s as the copied command", async (label, preset) => {
    const submit = vi.fn(() => finished);
    openPage(<EvaluatePage />, "/evaluate", { "/api/catalog": [], "/api/jobs": submit, "/api/jobs/saved/result": { ok: true } });
    await screen.findByRole("option", { name: file.name });
    const checks = within(screen.getByRole("group", { name: "Choose what to check" }));
    expect(checks.getAllByRole("radio")).toHaveLength(3);
    fireEvent.click(checks.getByRole("radio", { name: label }));
    expect(screen.getByLabelText("Base model")).toBeTruthy();
    expect(screen.getByLabelText("Steering file")).toBeTruthy();
    expect(screen.getByText("Stock").classList.contains("meta-chip")).toBe(true);
    expect(screen.getByText("System prompt").classList.contains("meta-chip")).toBe(true);
    const args = ["eval", "--model", "local", "--preset", preset, "--variant", "/work/files/" + file.name, "--include-report", "--json"];
    expect(screen.getByText(/^tenet eval/).textContent).toBe("tenet " + args.join(" "));
    fireEvent.click(screen.getByRole("button", { name: "Evaluate" }));
    expect(submit).toHaveBeenCalledWith(expect.objectContaining({ body: JSON.stringify({ argv: args, label: "eval " + preset }) }));
    await screen.findByRole("heading", { name: "Evaluation run" });
  },
);

it("puts queued status, live suite progress, and the result action before setup", async () => {
  let events!: ReadableStreamDefaultController<Uint8Array>;
  const stream = new ReadableStream<Uint8Array>({ start(controller) { events = controller; } });
  openPage(<EvaluatePage />, "/evaluate", {
    "/api/catalog": [],
    "/api/jobs": { ...finished, state: "queued", started: null, finished: null, exit_code: null },
    "/api/jobs/saved/events": new Response(stream),
    "/api/jobs/saved": finished,
    "/api/jobs/saved/result": {
      ok: true, data: { report: "archive/report.json", complete: false, constraints_failed: {}, verdict: {}, incomplete: [], wall_seconds: 1 },
    },
  });
  await screen.findByRole("option", { name: file.name });
  fireEvent.click(screen.getByRole("button", { name: "Evaluate" }));
  const headline = await screen.findByRole("heading", { name: "Evaluation run" });
  const run = within(headline.closest("section")!);
  await waitFor(() => expect(document.activeElement).toBe(headline));
  expect(run.getByText("queued")).toBeTruthy();
  expect(run.getByRole("progressbar", { name: "Job progress" }).hasAttribute("value")).toBe(false);
  expect(run.queryByRole("link", { name: "Open results" })).toBeNull();
  const send = (event: object) => events.enqueue(new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
  send({ type: "state", state: "running" });
  await run.findByText("No per-item progress reported.");
  send({ type: "log", line: JSON.stringify({ event: "progress", suite: "fixture-suite", variant: "base", items: 2 }) });
  const progress = await run.findByRole("table", { name: "Suite progress" });
  expect(progress.closest("details")).toBeNull();
  expect(within(progress).getByRole("cell", { name: "fixture-suite" })).toBeTruthy();
  expect(within(progress).getByRole("cell", { name: "2" })).toBeTruthy();
  expect(run.queryByRole("link", { name: "Open results" })).toBeNull();
  events.close();
  await run.findByText("succeeded");
  await run.findByRole("link", { name: "Open results" });
  expect(run.getByRole("button", { name: "Copy submitted command" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Copy command" })).toBeTruthy();
  await waitFor(() => expect(screen.getByRole<HTMLButtonElement>("button", { name: "Evaluate" }).disabled).toBe(false));
});

it("opens an older job's summary before opening its report file chooser", async () => {
  sessionStorage.setItem("tenet.job.eval", finished.id);
  openPage(<EvaluatePage />, "/evaluate", {
    "/api/catalog": [], "/api/jobs/saved": { ...finished, state: "failed", exit_code: 6 },
    "/api/jobs/saved/result": { ok: false, data: {
      report: "archive/report.json", complete: false, incomplete: ["Fixture gap"], wall_seconds: 1,
      constraints_failed: { poems: ["Fixture constraint"] },
      verdict: { poems: { vs_base: "incomplete", vs_system_prompt: "incomplete" } },
    } },
  });
  const results = await screen.findByRole("link", { name: "Open results" });
  expect(new URLSearchParams(results.getAttribute("href")?.split("?")[1]).get("job")).toBe(finished.id);
  fireEvent.click(results);
  expect(await screen.findByText("Fixture gap")).toBeTruthy();
  expect(screen.getByText(/failed: Fixture constraint/)).toBeTruthy();
  expect(screen.getByText(/poems: against stock/)).toBeTruthy();
  expect(screen.queryByLabelText(/Report file/)).toBeNull();
  fireEvent.click(screen.getByRole("link", { name: "Open report file" }));
  expect((await screen.findByLabelText(/Report file/)).getAttribute("type")).toBe("file");
  expect(screen.getByText("archive/report.json")).toBeTruthy();
});
