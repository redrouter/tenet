// @vitest-environment jsdom
import { cleanup, fireEvent, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { TryPage } from "./Try";
import type { Engine } from "./engine";
import { body, chat, off, open, ready, refuse, registered } from "./fixture";

afterEach(() => { cleanup(); sessionStorage.clear(); vi.unstubAllGlobals(); });

const reply = (text: string, clamps: unknown[] = []) => new Response(
  `data: ${JSON.stringify({ tenet: { clamps }, choices: [{ delta: { content: text }, finish_reason: null }] })}\n\ndata: [DONE]\n\n`);
const poems = registered("poems"), tea = registered("tea");
const library = (...names: string[]) => ({ files: names.map((name) => ({ name: `${name}.tenet.safetensors`, behavior_digest: name })) });

function tryPage(path: string, start: Engine, responses: Record<string, unknown> = {}) {
  const sent: { model: string }[] = [];
  const server = open(<TryPage />, path, start, { "/api/inference": chat([poems, tea]), "/api/files": library("poems", "tea"),
    "/v1/chat/completions": (init: RequestInit) => { const request = body(init); sent.push(request); return reply(request.model.includes("+") ? "Steered text" : "Stock text", [1]); }, ...responses });
  return { server, sent, user: userEvent.setup() };
}
const picker = () => screen.findByRole<HTMLSelectElement>("combobox", { name: "Steering file" });

it("asks the stock and the steered model the same prompt at the chosen strength", async () => {
  const { sent, user } = tryPage("/try?file=tea.tenet.safetensors", ready);
  expect((await picker()).value).toBe("tea");
  expect(screen.getByRole("link", { name: "More comparison options" }).getAttribute("href")).toBe("/workbench-expert?file=tea.tenet.safetensors&digest=tea");
  fireEvent.change(screen.getByRole("slider"), { target: { value: "1.5" } });
  await user.type(screen.getByPlaceholderText("Ask anything…"), "Name a fruit");
  await user.click(screen.getByRole("button", { name: "Copy command" }));
  const commands = (await navigator.clipboard.readText()).split("\n");
  await user.click(screen.getByRole("button", { name: "Send" }));
  expect(commands.map((line) => JSON.parse(line.split(" -d '")[1]!.slice(0, -1)))).toEqual(sent);
  const steered = (await screen.findByText("Steered text")).closest<HTMLElement>(".reply")!;
  within(steered).getByText("With steering");
  within(steered).getByText("Strength was limited to the file's safe range.");
  within(screen.getByText("Stock text").closest<HTMLElement>(".reply")!).getByText("Without steering");
  expect(sent.map((r) => r.model)).toEqual(["small-1b", "small-1b+tea@1.5"]);
  expect(sent[0]).toMatchObject({ temperature: 0, messages: [{ role: "user", content: "Name a fruit" }] });
});

it("adds a file that was just built to chat and selects it, not another one", async () => {
  let files = [poems];
  const { server } = tryPage("/try?file=tea.tenet.safetensors", ready, {
    "/api/inference": () => chat(files), "/api/engine/reload-files": () => { files = [poems, tea]; return chat(files); } });
  await waitFor(async () => expect((await picker()).value).toBe("tea"));
  expect(server.requests.mock.calls.filter(([url]) => url === "/api/engine/reload-files")).toHaveLength(1);
});

it("says when the linked file does not work with the model and lets the user choose another", async () => {
  const refused = chat([poems], { skipped: [{ source: "tea.tenet.safetensors", reason: "binding_mismatch" }] });
  const { user } = tryPage("/try?file=tea.tenet.safetensors", ready, { "/api/inference": refused, "/api/engine/reload-files": refused });
  await screen.findByText("binding_mismatch");
  expect((await picker()).value).toBe("");
  expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
  await user.selectOptions(await picker(), "poems");
  await screen.findByRole("button", { name: "Send" });
});

it("offers to load the model again when chat still has the earlier version of a replaced file", async () => {
  const { server, user } = tryPage("/try?file=tea.tenet.safetensors", ready, { "/api/inference": chat([registered("tea", "earlier")]) });
  await screen.findByText(/Your library has a newer version of/);
  await user.type(screen.getByPlaceholderText("Ask anything…"), "Hello");
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Send" }).disabled).toBe(true);
  await user.click(screen.getByRole("button", { name: "Load small-1b again" }));
  expect(server.loads).toEqual([{ model: "small-1b", device: "mps" }]);
  await screen.findByText("The model is loading. Chat opens when it is ready.");
});

it("requires explicit selection for a replaced bookmark", async () => {
  const { user } = tryPage("/try?file=tea.tenet.safetensors&digest=earlier", ready);
  await screen.findByText(/linked version is unavailable/);
  expect((await picker()).value).toBe("");
  expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
  await user.selectOptions(await picker(), "tea");
  await screen.findByRole("button", { name: "Send" });
});

it("refreshes the registry after a same-model reload completes between polls", async () => {
  let engine = ready;
  const { user } = tryPage("/try?file=tea.tenet.safetensors&digest=tea", ready, {
    "/api/engine": () => engine,
    "/api/inference": () => chat([engine === ready ? registered("tea", "earlier") : tea]),
    "/api/engine/load": () => (engine = { ...ready, started: "t2" }),
  });
  await user.click(await screen.findByRole("button", { name: "Load small-1b again" }));
  await user.type(await screen.findByPlaceholderText("Ask anything…"), "Hello{Enter}");
  await screen.findByText("Steered text");
});

it("opens Compute when no model is loaded, also when chat answers 503", async () => {
  tryPage("/try", off);
  expect((await screen.findByRole("link", { name: "Set up compute" })).getAttribute("href")).toBe("/compute");
  cleanup();
  const { server, user } = tryPage("/try", ready, { "/v1/chat/completions": () => {
    server.engine = off;
    return refuse(503, { error: { message: "No model is loaded", type: "model_not_loaded", state: "off" } })();
  } });
  await user.type(await screen.findByPlaceholderText("Ask anything…"), "Hello{Enter}");
  await screen.findByText("Load a base model to chat with it.");
});
