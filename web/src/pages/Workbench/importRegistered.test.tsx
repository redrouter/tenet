// @vitest-environment jsdom
import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { TOKEN_KEY } from "../../api/client";
import { inferenceApi, type InferenceInfo, type Registered } from "../../api/inference";
import { InferenceStatusContext } from "../../api/inferenceStatus";
import type { WorkspaceFile } from "../../api/inspect";
import { EvaluatePage } from "../Evaluate/EvaluatePage";
import { file, openPage } from "../Evaluate/laneFixture";
import { Inspect } from "../Inspect";
import Workbench from "./index";

const entry: Registered = {
  name: "poetry", kind: "file", source: file.name,
  files: [{ label: "poetry", behavior_digest: file.behavior_digest, multiplier: 1 }],
};
const profile: Registered = { ...entry, name: "sample-profile", kind: "profile", source: "sample.json" };
const endpoint = "/api/files/import-registered";
const otherFile = { ...file, name: "other.tenet.safetensors" };
const replacement = { ...file, behavior_digest: "replacement" };
const changed = "The served file changed since this comparison. Run the comparison again.";

function reportAppliedFile(digestFor = (_prompt: string) => file.behavior_digest) {
  return vi.spyOn(inferenceApi, "chat").mockImplementation(async ({ model, messages }, onEvent) => {
    if (!model.includes("+" + entry.name)) return;
    const digest = digestFor(messages.find(message => message.role === "user")!.content);
    onEvent({ type: "report", report: {
      files: [{ file: entry.name, name: entry.name, multiplier: 0.5, behavior_digest: digest, ops: [] }],
      clamps: [], forced_strengths: [], downgrades: [], conflicts: [], seed: 1,
    } });
  });
}

afterEach(() => {
  cleanup();
  localStorage.clear();
  sessionStorage.clear();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function open({ files = [], registry = [entry], response = { imported: true, file }, path = "/workbench" }: {
  files?: WorkspaceFile[]; registry?: Registered[]; response?: unknown; path?: string;
} = {}) {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  const info: InferenceInfo = { enabled: true, model: "base", device: "cpu", revision: "fixture", files_dir: null, files: registry, skipped: [] };
  const list = vi.fn(() => ({ files }));
  const post = vi.fn((_init: RequestInit) => {
    if (response && typeof response === "object" && "file" in response) {
      const imported = response.file as WorkspaceFile;
      files = [...files.filter(other => other.name !== imported.name), imported];
    }
    return response;
  });
  openPage(<InferenceStatusContext.Provider value={{ info, refresh: vi.fn() }}>
    <Routes>
      <Route path="/workbench" element={<Workbench />} />
      <Route path="/evaluate" element={<EvaluatePage />} />
      <Route path="/inspect" element={<Inspect />} />
    </Routes>
  </InferenceStatusContext.Provider>, path, {
    "/api/inference": info, "/api/files": list, [endpoint]: post, "/api/catalog": [],
    "/api/concepts": { concepts: [] },
    [`/api/files/${file.name}`]: { manifest: { ops: [], digests: { behavior_digest: file.behavior_digest } } },
  });
  return { list, post };
}

const addButton = () => screen.getByRole<HTMLButtonElement>("button", { name: "Add to workspace" });
const queryAddButton = () => screen.queryByRole("button", { name: "Add to workspace" });
const candidate = () => screen.getByRole<HTMLSelectElement>("combobox", { name: "Steering file" });
const strength = () => screen.getByRole<HTMLInputElement>("spinbutton", { name: "Strength ×" });
const resultTable = async () => within(await screen.findByRole("table", { name: "Last comparison" }));

function setSubmittedStrength() {
  fireEvent.click(screen.getByRole("button", { name: "poetry ×1" }));
  fireEvent.change(screen.getByRole("spinbutton", { name: "Strength" }), { target: { value: "0.5" } });
}
async function waitForImportAction() {
  await waitFor(() => expect(addButton().disabled).toBe(false));
}

it.each([true, false])("refreshes the file list after a successful import (imported=%s)", async imported => {
  localStorage.setItem(TOKEN_KEY, "sample-token");
  const { list, post } = open({ files: imported ? [otherFile] : [], response: { imported, file } });
  await waitForImportAction();
  expect(screen.getByText(/curl -X POST/).textContent).toContain('Bearer $TENET_TOKEN');
  expect(screen.getByText(/curl -X POST/).textContent).not.toContain("sample-token");
  await userEvent.click(addButton());
  await screen.findByText("In workspace");
  expect(queryAddButton()).toBeNull();
  expect(list).toHaveBeenCalledTimes(2);
  expect(post).toHaveBeenCalledTimes(1);
  const [request] = post.mock.calls[0]!;
  expect(request.method).toBe("POST");
  expect(JSON.parse(String(request.body))).toEqual({ name: entry.name });
  expect(new Headers(request.headers).get("Authorization")).toBe("Bearer sample-token");
  expect(new Headers(request.headers).get("Content-Type")).toBe("application/json");
});

it.each([
  [404, "Unknown registered file", "Chat is off or this variant is no longer registered.", true],
  [409, { code: "workspace_name_conflict" }, `A different file named ${file.name} is already in your workspace. Rename or remove it, then try again.`, true],
  [409, { code: "registered_file_changed" }, "The served file changed since it was loaded. Load the model again on the Compute page.", true],
  [413, "Request body too large", "The registered variant name is too long to import.", false],
  [422, { code: "profile_not_importable", message: "Profiles combine several files; import a single file" }, "Profiles combine several files; import a single file", false],
  [422, { code: "name_not_importable", message: "The served file's name is not a valid workspace filename" }, "The served file's name is not a valid workspace filename", false],
  [503, "workspace not configured", "The workspace is unavailable.", true],
] as const)("shows the reason for HTTP %s (detail %j)", async (status, detail, message, retry) => {
  const { list } = open({
    files: status === 409 ? [{ ...file, behavior_digest: "different" }] : [],
    response: Response.json({ detail }, { status }),
  });
  await waitForImportAction();
  await userEvent.click(addButton());
  expect((await screen.findByRole("alert")).textContent).toBe(message);
  expect(addButton().disabled).toBe(!retry);
  expect(list).toHaveBeenCalledTimes(1);
});

it("hides both actions for a profile with one member", async () => {
  vi.spyOn(inferenceApi, "chat").mockResolvedValue();
  const { post } = open({ registry: [profile] });
  expect(queryAddButton()).toBeNull();
  fireEvent.click(screen.getByRole("button", { name: "Compare replies" }));
  await screen.findByRole("button", { name: "Try prompt grid" });
  expect(screen.queryByText("Evaluate this variant")).toBeNull();
  expect(post).not.toHaveBeenCalled();
});

it("hides the import action for a stack of files", async () => {
  open({ registry: [entry, { ...entry, name: "short-poems", source: "short-poems.tenet.safetensors",
    files: [{ ...entry.files[0]!, behavior_digest: "short-poems" }] }] });
  await waitForImportAction();
  fireEvent.click(screen.getByRole("button", { name: "poetry ×1" }));
  fireEvent.click(screen.getByRole("button", { name: "Add steering file" }));
  expect(queryAddButton()).toBeNull();
});

it.each([false, true])("opens Evaluate with the submitted file and strength (already in workspace=%s)", async existing => {
  reportAppliedFile();
  const { list, post } = open({ files: existing ? [otherFile, file] : [otherFile] });
  expect(screen.queryByText("Evaluate this variant")).toBeNull();
  if (existing) {
    await screen.findByText("In workspace");
    expect(queryAddButton()).toBeNull();
  }
  setSubmittedStrength();
  fireEvent.click(screen.getByRole("button", { name: "Compare replies" }));
  const result = await resultTable();
  const action = await result.findByRole(existing ? "link" : "button", { name: "Evaluate this variant" });
  fireEvent.change(screen.getByRole("spinbutton", { name: "Strength" }), { target: { value: "0.75" } });
  await userEvent.click(action);
  await waitFor(() => expect(candidate().value).toBe(file.name));
  expect(strength().value).toBe("0.5");
  if (existing) expect(post).not.toHaveBeenCalled();
  else expect(post).toHaveBeenCalledTimes(1);
  expect(list.mock.calls.length).toBeGreaterThanOrEqual(2);
});

it("uses the applied digest when the workspace and registry disagree", async () => {
  reportAppliedFile();
  const { post } = open({ files: [file], registry: [{ ...entry, files: [{ ...entry.files[0]!, behavior_digest: replacement.behavior_digest }] }] });
  fireEvent.click(screen.getByRole("button", { name: "Compare replies" }));
  await userEvent.click(await (await resultTable()).findByRole("link", { name: "Evaluate this variant" }));
  await waitFor(() => expect(candidate().value).toBe(file.name));
  expect(post).not.toHaveBeenCalled();
});

it("stops the handoff for an existing file that only matches the registry", async () => {
  reportAppliedFile();
  const { post } = open({ files: [replacement], registry: [{ ...entry, files: [{ ...entry.files[0]!, behavior_digest: replacement.behavior_digest }] }] });
  fireEvent.click(screen.getByRole("button", { name: "Compare replies" }));
  const result = await resultTable();
  expect((await result.findByRole("alert")).textContent).toBe(changed);
  expect(result.queryByText("Evaluate this variant")).toBeNull();
  expect(post).not.toHaveBeenCalled();
});

it.each([true, false])("stops the handoff when the import returns another digest (imported=%s)", async imported => {
  reportAppliedFile();
  const { list, post } = open({ response: { imported, file: replacement } });
  fireEvent.click(screen.getByRole("button", { name: "Compare replies" }));
  const result = await resultTable();
  await userEvent.click(await result.findByRole("button", { name: "Evaluate this variant" }));
  expect((await result.findByRole("alert")).textContent).toBe(changed);
  expect(screen.queryByRole("combobox", { name: "Steering file" })).toBeNull();
  expect(post).toHaveBeenCalledTimes(1);
  await waitFor(() => expect(list).toHaveBeenCalledTimes(2));
});

it("shows the same actions for a prompt grid's variants", async () => {
  reportAppliedFile();
  const { post } = open({ files: [file] });
  setSubmittedStrength();
  fireEvent.click(screen.getByRole("tab", { name: "Prompt grid" }));
  await screen.findByText("In workspace");
  fireEvent.click(screen.getByRole("button", { name: "Run grid" }));
  const action = await screen.findByRole("link", { name: "Evaluate this variant" });
  await userEvent.click(action);
  await waitFor(() => expect(candidate().value).toBe(file.name));
  expect(strength().value).toBe("0.5");
  expect(post).not.toHaveBeenCalled();
});

it("stops a grid handoff when replies used different digests for the same variant", async () => {
  reportAppliedFile(prompt => prompt === "Write a short poem." ? file.behavior_digest : replacement.behavior_digest);
  const { post } = open({ files: [file] });
  fireEvent.click(screen.getByRole("tab", { name: "Prompt grid" }));
  fireEvent.change(screen.getByRole("textbox", { name: "Prompts, one per line" }), {
    target: { value: "Write a short poem.\nName a color." },
  });
  fireEvent.click(screen.getByRole("button", { name: "Run grid" }));
  expect((await screen.findByRole("alert")).textContent).toBe(changed);
  expect(screen.queryByText("Evaluate this variant")).toBeNull();
  expect(post).not.toHaveBeenCalled();
});

it("offers import beside the stale-link message when Evaluate has no workspace files", async () => {
  open({ path: "/evaluate?file=removed.tenet.safetensors&digest=removed&strength=0.5" });
  await waitForImportAction();
  expect(screen.getAllByText("Choose a file from this workspace.").length).toBeGreaterThan(0);
  expect(candidate().value).toBe("");
  expect(strength().value).toBe("");
});

it("offers an import directly from the empty Evaluate page and refreshes the picker", async () => {
  const { list, post } = open({ path: "/evaluate", registry: [profile, entry] });
  await waitForImportAction();
  expect(screen.queryByText(profile.name)).toBeNull();
  await userEvent.click(addButton());
  await waitFor(() => expect(candidate().value).toBe(file.name));
  expect(post).toHaveBeenCalledTimes(1);
  expect(list).toHaveBeenCalledTimes(2);
});

it("refreshes the Inspect source picker after importing from its empty state", async () => {
  const { list, post } = open({ path: "/inspect" });
  await userEvent.click(await screen.findByRole("button", { name: "Add to workspace" }));
  const source = await screen.findByRole<HTMLSelectElement>("combobox", { name: "Source" });
  expect(source.value).toBe(file.name);
  expect(post).toHaveBeenCalledTimes(1);
  expect(list).toHaveBeenCalledTimes(2);
});
