// @vitest-environment jsdom
import { cleanup, fireEvent, screen, waitFor } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { file, finished, openPage } from "../Evaluate/laneFixture";
import { Export } from "./Export";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });
const catalog = { targets: ["svec", "llamacpp", "easysteer", "sdk"].map(name => ({ name, cli_export: name !== "sdk", cli_import: name !== "sdk" })) };
const run = (init: RequestInit) => ({ ...finished, argv: JSON.parse(String(init.body)).argv });
const refusal = { target: "svec", behavior_digest: file.behavior_digest, conditions: ["approximate export requires allow_approx: schedule"],
  dropped_features: ["schedule"], parity: { status: "not_measured" }, exactness: "refused", output: null };
const fileDetailPath = "/api/files/" + file.name;

it.each(["lora", "merged"])("passes the bound or selected model to %s jobs", async target => {
  const submit = vi.fn(run);
  openPage(<Export />, "/export", {
    "/api/export-targets": { targets: [{ name: target, cli_export: true, cli_import: false }, ...catalog.targets] },
    "/api/models": { models: [{ name: "other" }, { name: "local", repo: "example/model", revision: "fixture" }] },
    "/api/jobs": submit, "/api/jobs/saved/result": { ok: false, data: { ...refusal, target } },
  });
  await screen.findByRole("option", { name: file.name });
  const destination = screen.getByLabelText("Where will you use this file?");
  fireEvent.change(destination, { target: { value: target } });
  const model = await screen.findByLabelText<HTMLSelectElement>("Base model");
  await waitFor(() => expect(model.value).toBe("local"));
  fireEvent.change(model, { target: { value: "other" } });
  fireEvent.click(screen.getByRole("button", { name: "Export file" }));
  await waitFor(() => expect(submit).toHaveBeenCalledOnce());
  expect(run(submit.mock.calls[0]![0]).argv).toEqual([
    "export", "/work/files/" + file.name, "--to", target, "--out", "exports", "--model", "other", "--json",
  ]);
  fireEvent.change(destination, { target: { value: "svec" } });
  expect(screen.queryByLabelText("Base model")).toBeNull();
});

it("discovers targets without jobs, retries a refused conversion, and links its source", async () => {
  const writeText = vi.fn(async () => {});
  vi.stubGlobal("navigator", { clipboard: { writeText } });
  const submit = vi.fn((init: RequestInit) => ({ ...run(init), id: String(submit.mock.calls.length) }));
  const read = vi.fn(() => ({ manifest: { digests: { behavior_digest: file.behavior_digest } } }));
  openPage(<Export />, "/export", { "/api/export-targets": catalog, "/api/jobs": submit, [fileDetailPath]: read,
    "/api/jobs/1/result": { ok: false, data: refusal }, "/api/jobs/2/result": { ok: false, data: refusal }, "/api/jobs/3/result": { ok: false, data: refusal },
    "/api/jobs/4/result": { ok: true, data: { ...refusal, conditions: [], exactness: "approximate", output: "exports/poems.svec" } } });
  await screen.findByRole("option", { name: file.name });
  expect(submit).not.toHaveBeenCalled();
  expect((screen.getByText("Other format · SDK only") as HTMLOptionElement).disabled).toBe(true);
  fireEvent.change(screen.getByLabelText("Where will you use this file?"), { target: { value: "svec" } });
  fireEvent.click(screen.getByRole("button", { name: "Export file" }));
  await screen.findByText("Download conversion report");
  expect(screen.getByRole("heading", { name: "Conversion blocked" })).toBeTruthy();
  expect(screen.getByText("Features this retry would remove")).toBeTruthy();
  expect(screen.getByText("schedule", { selector: "li code" })).toBeTruthy();
  expect(screen.queryByText(/--allow-approx/, { selector: "code" })).toBeNull();
  expect(screen.queryByText("Try the source file")).toBeNull();
  const serverPath = screen.getByRole("checkbox", { name: "Use server path" });
  fireEvent.click(serverPath);
  fireEvent.click(serverPath);
  expect(screen.queryByText("Export without these features")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Export file" }));
  await screen.findByText("Export without these features");
  fireEvent.change(screen.getByLabelText("Output folder"), { target: { value: "other" } });
  fireEvent.change(screen.getByLabelText("Output folder"), { target: { value: "exports" } });
  expect(screen.queryByText("Export without these features")).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Export file" }));
  const retry = await screen.findByText("Export without these features");
  expect(read).not.toHaveBeenCalled();
  fireEvent.click(retry);
  expect((await screen.findByText("Try the source file")).getAttribute("href")).toBe("/try?file=poems.tenet.safetensors&digest=poems");
  expect(read).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ cache: "no-store" }));
  expect(read.mock.invocationCallOrder[0]).toBeLessThan(submit.mock.invocationCallOrder[3]!);
  expect(screen.getByRole("heading", { name: "Approximate export" })).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Copy server path" }));
  await screen.findByText("Copied");
  expect(writeText).toHaveBeenCalledWith("exports/poems.svec");
  expect(JSON.parse(String(submit.mock.calls[3]![0].body)).argv).toEqual(["export", "/work/files/" + file.name, "--to", "svec", "--out", "exports", "--allow-approx", "--json"]);
});

it.each(["changed", "unavailable"])("blocks an approximate retry when the workspace file is %s", async (status) => {
  const submit = vi.fn(run);
  openPage(<Export />, "/export", {
    "/api/export-targets": catalog, "/api/jobs": submit, "/api/jobs/saved/result": { ok: false, data: refusal },
    [fileDetailPath]: () => status === "changed" ? { manifest: { digests: { behavior_digest: "replacement" } } } : new Response(null, { status: 404 }),
  });
  fireEvent.change(await screen.findByLabelText("Where will you use this file?"), { target: { value: "svec" } });
  await screen.findByRole("option", { name: file.name });
  fireEvent.click(screen.getByRole("button", { name: "Export file" }));
  fireEvent.click(await screen.findByRole("button", { name: "Export without these features" }));
  expect((await screen.findByRole("alert")).textContent).toBe("This file changed since the check. Run the export again to review what would be removed.");
  expect(submit).toHaveBeenCalledTimes(1);
  expect(screen.queryByRole("button", { name: "Export without these features" })).toBeNull();
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Export file" }).disabled).toBe(false);
});

it("cancels a pending digest check when the source mode changes", async () => {
  const submit = vi.fn(run);
  let resolveDetail!: (detail: unknown) => void;
  const detail = new Promise(resolve => { resolveDetail = resolve; });
  const read = vi.fn(() => detail);
  openPage(<Export />, "/export", {
    "/api/export-targets": catalog, "/api/jobs": submit, "/api/jobs/saved/result": { ok: false, data: refusal },
    [fileDetailPath]: read,
  });
  fireEvent.change(await screen.findByLabelText("Where will you use this file?"), { target: { value: "svec" } });
  await screen.findByRole("option", { name: file.name });
  const action = screen.getByRole<HTMLButtonElement>("button", { name: "Export file" });
  fireEvent.click(action);
  fireEvent.click(await screen.findByRole("button", { name: "Export without these features" }));
  expect(read).toHaveBeenCalledTimes(1);
  expect(action.disabled).toBe(true);
  fireEvent.click(screen.getByRole("checkbox", { name: "Use server path" }));
  resolveDetail({ manifest: { digests: { behavior_digest: file.behavior_digest } } });
  await waitFor(() => expect(action.disabled).toBe(false));
  expect(submit).toHaveBeenCalledTimes(1);
});

it("asks for a new export when a server-path refusal lists removable features", async () => {
  const submit = vi.fn(run);
  const fetcher = openPage(<Export />, "/export", {
    "/api/export-targets": catalog, "/api/jobs": submit, "/api/jobs/saved/result": { ok: false, data: refusal },
  });
  fireEvent.change(await screen.findByLabelText("Where will you use this file?"), { target: { value: "svec" } });
  fireEvent.click(screen.getByRole("checkbox", { name: "Use server path" }));
  fireEvent.change(screen.getByLabelText("Steering file server path"), { target: { value: "/external/poems.tenet.safetensors" } });
  fireEvent.click(screen.getByRole("button", { name: "Export file" }));
  await screen.findByText("Run the export again to review what would be removed.");
  expect(screen.getByText("schedule", { selector: "li code" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Export without these features" })).toBeNull();
  expect(submit).toHaveBeenCalledTimes(1);
  expect(fetcher.mock.calls.some(([path]) => path.startsWith("/api/files/"))).toBe(false);
});

it("removes a server-path validation alert when switching back to workspace selection", async () => {
  const submit = vi.fn(run);
  openPage(<Export />, "/export", { "/api/export-targets": catalog, "/api/jobs": submit });
  fireEvent.change(await screen.findByLabelText("Where will you use this file?"), { target: { value: "svec" } });
  await screen.findByRole("option", { name: file.name });
  const serverPath = screen.getByRole("checkbox", { name: "Use server path" });
  fireEvent.click(serverPath);
  const input = screen.getByLabelText("Steering file server path");
  fireEvent.click(screen.getByRole("button", { name: "Export file" }));
  const alert = await screen.findByRole("alert");
  expect(input.getAttribute("aria-describedby")).toBe(alert.id);
  expect(submit).not.toHaveBeenCalled();
  fireEvent.click(serverPath);
  expect(screen.queryByLabelText("Steering file server path")).toBeNull();
  expect(screen.queryByRole("alert")).toBeNull();
  expect(screen.getByLabelText("Steering file")).toBeTruthy();
});

it.each([true, false])("checks the imported file's digest before offering Inspect (matching: %s)", async (matching) => {
  const submit = vi.fn(run);
  openPage(<Export />, "/export?tab=import", { "/api/export-targets": catalog, "/api/jobs": submit, "/api/jobs/saved/result": { ok: true, data: { output: "/work/files/imported.tenet.safetensors", behavior_digest: "imported" } },
    "/api/files": { files: [{ ...file, name: "imported.tenet.safetensors", behavior_digest: matching ? "imported" : "changed" }] } });
  await screen.findByText("Choose format");
  expect(submit).not.toHaveBeenCalled();
  expect(screen.queryByText("What you need")).toBeNull();
  fireEvent.change(screen.getByLabelText("Format"), { target: { value: "llamacpp" } });
  expect(screen.getByLabelText("Layer convention")).toBeTruthy();
  fireEvent.change(screen.getByLabelText("Format"), { target: { value: "svec" } });
  expect(screen.queryByLabelText("Layer convention")).toBeNull();
  expect(screen.getByText("What you need")).toBeTruthy();
  expect(screen.getByText("A .svec JSON file and its .svec.json sidecar on the server")).toBeTruthy();
  expect(screen.getByText("This file identifies the exact base model the steering file belongs to.")).toBeTruthy();
  expect(screen.getByRole("link", { name: "Read the import guide" }).getAttribute("href")).toContain("docs/exports.md#imports");
  const layerHelp = screen.getByLabelText("Enter the layer numbers, starting at zero").getAttribute("aria-describedby");
  expect(document.getElementById(layerHelp!)?.textContent).toContain("Subtract one from each directions key in the .svec file. For keys 3,4, enter 2,3.");
  expect(screen.getByText("resid_post").closest("details")?.open).toBe(false);
  for (const [label, value] of [["Source path on the server", "/other/poems.svec"], ["Model binding file (JSON)", "/base.json"], ["Enter the layer numbers, starting at zero", "2,3"]] as const)
    fireEvent.change(screen.getByLabelText(label, { exact: false }), { target: { value } });
  const action = screen.getByRole<HTMLButtonElement>("button", { name: "Import file" });
  await waitFor(() => expect(action.disabled).toBe(false));
  fireEvent.click(action);
  await screen.findByRole("heading", { name: "File saved" });
  if (matching) {
    expect((await screen.findByRole("link", { name: "Inspect imported file" })).getAttribute("href"))
      .toBe("/inspect?file=imported.tenet.safetensors&digest=imported");
  } else {
    await screen.findByText("Workspace file could not be verified.", { exact: false });
    expect(screen.queryByRole("link", { name: "Inspect imported file" })).toBeNull();
  }
  expect(JSON.parse(String(submit.mock.calls[0]![0].body)).argv).toEqual(["import", "/other/poems.svec", "--from", "svec", "--binding", "/base.json",
    "--layers", "2,3", "--site", "resid_post", "--out", "/work/files/imported.tenet.safetensors", "--json"]);
});

it("uses the EasySteer erase folder as the import source", async () => {
  const submit = vi.fn(run);
  openPage(<Export />, "/export?tab=import", {
    "/api/export-targets": catalog, "/api/jobs": submit, "/api/jobs/saved/result": { ok: true, data: null },
  });
  fireEvent.change(await screen.findByLabelText("Format"), { target: { value: "easysteer" } });
  const source = screen.getByLabelText("Source path on the server");
  expect(document.getElementById(source.getAttribute("aria-describedby")!)?.textContent).toBe("For erase imports, enter the folder itself.");
  fireEvent.change(source, { target: { value: "/other/erase-export" } });
  fireEvent.change(screen.getByLabelText("Model binding file (JSON)"), { target: { value: "/base.json" } });
  const action = screen.getByRole<HTMLButtonElement>("button", { name: "Import file" });
  await waitFor(() => expect(action.disabled).toBe(false));
  fireEvent.click(action);
  await waitFor(() => expect(submit).toHaveBeenCalledTimes(1));
  expect(JSON.parse(String(submit.mock.calls[0]![0].body)).argv).toEqual([
    "import", "/other/erase-export", "--from", "easysteer", "--binding", "/base.json",
    "--out", "/work/files/imported.tenet.safetensors", "--json",
  ]);
});

it("offers a visible server path without workspace files and handles a failure without a report", async () => {
  const submit = vi.fn(run);
  openPage(<Export />, "/export", {
    "/api/export-targets": catalog, "/api/files": { files: [] }, "/api/jobs": submit,
    "/api/jobs/saved/result": { ok: false, data: null, error: { code: "destination_exists", message: "Choose a different output folder." } },
  });
  await screen.findByText("No workspace files.");
  const destination = screen.getByLabelText("Where will you use this file?");
  expect(screen.getByRole("option", { name: "llama.cpp · GGUF control vector" })).toBeTruthy();
  fireEvent.change(destination, { target: { value: "llamacpp" } });
  expect(destination.getAttribute("aria-describedby")).toBe(screen.getAllByText(/Exports that use block zero/)[0]?.id);
  expect(screen.getByText("llamacpp", { selector: "code" }).closest("details")?.open).toBe(false);
  fireEvent.click(screen.getByRole("checkbox", { name: "Use server path" }));
  fireEvent.change(screen.getByLabelText("Steering file server path"), { target: { value: "/external/poems.tenet.safetensors" } });
  fireEvent.click(screen.getByRole("button", { name: "Export file" }));
  await screen.findByRole("heading", { name: "Conversion blocked" });
  expect(screen.queryByRole("button", { name: "Download conversion report" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Export without these features" })).toBeNull();
  expect(JSON.parse(String(submit.mock.calls[0]![0].body)).argv).toEqual([
    "export", "/external/poems.tenet.safetensors", "--to", "llamacpp", "--out", "exports", "--json",
  ]);
});

it("keeps a strict refusal blocked even if the report lists dropped features", async () => {
  openPage(<Export />, "/export", {
    "/api/export-targets": catalog, "/api/jobs": run,
    "/api/jobs/saved/result": { ok: false, data: {
      target: "llamacpp", behavior_digest: file.behavior_digest, conditions: ["llama.cpp cannot apply block 0"],
      dropped_features: ["op0: schedule"], parity: { status: "not_measured" }, exactness: "refused", output: null,
    } },
  });
  fireEvent.change(await screen.findByLabelText("Where will you use this file?"), { target: { value: "llamacpp" } });
  await screen.findByRole("option", { name: file.name });
  const action = screen.getByRole<HTMLButtonElement>("button", { name: "Export file" });
  await waitFor(() => expect(action.disabled).toBe(false));
  fireEvent.click(action);
  await screen.findByRole("heading", { name: "Conversion blocked" });
  expect(screen.getByText("llama.cpp cannot apply block 0", { selector: "li" })).toBeTruthy();
  expect(screen.queryByText("Export without these features")).toBeNull();
  expect(screen.queryByText("Copy server path")).toBeNull();
});
