// @vitest-environment jsdom
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { JobsProvider } from "../../jobs/JobsProvider";
import { TOKEN_KEY } from "../../api/client";
import { formatCommand } from "../../components/CopyCommand";
import { ExtractPage } from "../Extract/ExtractPage";
import { ConceptPage } from "./ConceptPage";

afterEach(() => { cleanup(); localStorage.clear(); sessionStorage.clear(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });
it("imports a concept, discovers methods without jobs and verifies the submitted extraction", async () => {
  const user = userEvent.setup(), jobs: string[][] = [];
  const concept = { name: "tea", title: "Tea", track: "behavior", intent: "induce", paired: true, origin: "workspace", language: "en",
    licence: "MIT", warnings: [], keep_refused: [], counts: { positive: 8, negative: 8 }, positive: { count: 8 }, negative: { count: 8 } };
  let imports = 0, digest = "other";
  const method = { intents: ["induce"], operation: "add", positions: ["last"], parameters: {}, defaults: {} };
  const stem = "tea-easysteer-diffmean", name = stem + "-3.tenet.safetensors";
  let downloadAuth: string | null = null;
  const responses: Record<string, unknown> = {
    "/api/workspace": { root: "/ws" }, "/api/concepts/tea": concept, "/api/jobs?limit=100": { jobs: [] },
    "/api/files": { files: [
      { name: stem + ".tenet.safetensors", behavior_digest: "earlier" },
      { name: stem + "-2.tenet.safetensors", valid: false, error_code: "invalid_artifact" },
    ] },
    "/api/models": { models: [{ name: "base" }] }, "/api/devices": { devices: [] },
    "/api/inference": { enabled: true, model: "base", files: [
      { kind: "file", name: stem + "-3", source: name, files: [{ behavior_digest: "tea" }] },
    ] },
    "/api/methods": { methods: [{ ...method, name: "tea-method" }, { ...method, name: "easysteer_diffmean" }] },
    "/api/jobs/run/result": { ok: true, data: { path: "/ws/files/" + name, method: "easysteer_diffmean", layers: [1], n_pos: 8, n_neg: 8, warnings: [], behavior_digest: "tea" } },
  };
  vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit) => {
    if (url.startsWith("/api/concepts/import")) return ++imports === 1 ? Response.json({ detail: { valid: false, code: "invalid_row", row: 1, counts: {} } }, { status: 422 }) : Response.json({ valid: true, concept });
    if (url === "/api/concepts") return Response.json({ concepts: imports === 2 ? [concept] : [{ ...concept, origin: "bundled", name: "mint", title: "Mint" }] });
    if (url === "/api/concepts/mint") return Response.json({ ...concept, name: "mint" });
    if (url === `/api/files/${name}/download`) {
      downloadAuth = new Headers(init.headers).get("Authorization");
      const header = new TextEncoder().encode(JSON.stringify({ __metadata__: {
        behavior_digest: "tea", tenet: JSON.stringify({ digests: { behavior_digest: "tea" } }),
      } }));
      const bytes = new Uint8Array(8 + header.length);
      new DataView(bytes.buffer).setBigUint64(0, BigInt(header.length), true);
      bytes.set(header, 8);
      return new Response(bytes);
    }
    if (url === `/api/files/${name}`) return Response.json({ manifest: { digests: { behavior_digest: digest }, binding: { source: {} }, conventions: {}, ops: [] } });
    if (url === "/api/jobs") { const { argv } = JSON.parse(String(init.body)); jobs.push(argv); return Response.json({ id: "run", state: "succeeded", argv, command: "extract" }); }
    return Response.json(responses[url] ?? {});
  }));
  render(<MemoryRouter><JobsProvider><Routes><Route path="/" element={<ConceptPage />} /><Route path="/extract" element={<ExtractPage />} /></Routes></JobsProvider></MemoryRouter>);
  const mint = await screen.findByRole("button", { name: "Mint" }); mint.focus(); await user.keyboard("{Enter}");
  expect((await screen.findByRole("link", { name: "Use this behavior" })).getAttribute("href")).toBe("/extract?concept=mint");
  await user.click(screen.getByText("Import examples", { selector: "summary" }));
  await user.upload(screen.getByLabelText("File"), new File(["positive,negative"], "Tea.csv", { type: "text/csv" }));
  const submit = screen.getByRole("button", { name: "Import concept" }); await user.click(submit);
  await screen.findByText("invalid_row"); await user.click(submit);
  await screen.findByRole("button", { name: "Tea" }); await user.click(await screen.findByRole("link", { name: "Use this behavior" }));
  await screen.findByText("Compares the two example groups to find a steering direction");
  const model = screen.getByRole("combobox", { name: "Base model" });
  model.focus();
  await user.tab();
  const help = screen.getByRole("button", { name: "About the recommended method", expanded: true });
  expect(document.activeElement).toBe(help);
  screen.getByText(/The default uses a method/);
  await user.keyboard("{Escape}");
  expect(document.activeElement).toBe(help);
  expect(help.getAttribute("aria-expanded")).toBe("false");
  const methodSettings = screen.getByText("Method settings", { selector: "summary" });
  expect(methodSettings.closest("details")!.open).toBe(false);
  await user.click(methodSettings);
  expect(screen.getByRole<HTMLSelectElement>("combobox", { name: "Method" }).value).toBe("easysteer_diffmean");
  screen.getByRole("option", { name: "tea-method · add" });
  await user.click(methodSettings);

  const action = screen.getByRole<HTMLButtonElement>("button", { name: "Create steering file" });
  const filename = screen.getByRole<HTMLInputElement>("textbox", { name: "Output filename" });
  expect(filename.value).toBe(stem);
  expect(action.disabled).toBe(true);
  await user.click(await screen.findByRole("button", { name: "Use a new name" }));
  expect(filename.value).toBe(stem + "-3");
  expect(jobs).toHaveLength(0);
  const command = screen.getByText(/^tenet extract /).textContent;
  await user.click(action);
  await screen.findByText("Run finished. The saved file could not be verified.");
  expect(screen.queryByRole("link", { name: "Inspect this file" })).toBeNull();
  expect(screen.queryByRole("button", { name: "Download steering file" })).toBeNull();

  digest = "tea";
  await user.click(screen.getByRole("button", { name: "Retry file check" }));
  const receipt = within(screen.getByRole("region", { name: "Submitted job" }));
  await receipt.findByRole("heading", { name: "Steering file saved" });
  expect(receipt.getByRole("link", { name: "Inspect this file" }).getAttribute("href")).toBe(`/inspect?file=${name}&digest=tea`);
  expect((await receipt.findByRole("link", { name: "Try it" })).getAttribute("href")).toBe(`/try?file=${name}&digest=tea`);
  receipt.getByRole("button", { name: "Copy File path" });
  const details = receipt.getByText("Run details", { selector: "summary" }).closest("details")!;
  expect(details.open).toBe(false);
  expect(within(details).getByText(/^tenet extract /).textContent).toBe(command);
  expect(jobs).toEqual([["extract", "--concept", "tea", "--method", "easysteer_diffmean", "--model", "base", "--out", name, "--seed", "0", "--workspace", "/ws", "--json"]]);
  expect(command).toBe(formatCommand(jobs[0]!));

  localStorage.setItem(TOKEN_KEY, "fixture-token");
  const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  vi.stubGlobal("URL", class extends URL {
    static createObjectURL = vi.fn(() => "blob:steering-file");
    static revokeObjectURL = vi.fn();
  });
  await user.click(receipt.getByRole("button", { name: "Download steering file" }));
  await waitFor(() => expect(click).toHaveBeenCalledOnce());
  expect(downloadAuth).toBe("Bearer fixture-token");
  expect(click.mock.contexts[0]).toMatchObject({ download: name, href: "blob:steering-file" });
});
