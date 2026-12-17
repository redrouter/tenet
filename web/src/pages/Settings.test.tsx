// @vitest-environment jsdom
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { App } from "../App";
import { TOKEN_KEY } from "../api/client";
import type { Device } from "../api/devices";
import type { InferenceInfo } from "../api/inference";
import type { EngineModel } from "../v2/engine";

const off: InferenceInfo = {
  enabled: false, model: null, revision: null, device: null, files_dir: null, files: [], skipped: [],
};
const served: InferenceInfo = {
  ...off, enabled: true, model: "example/chat", revision: "test-revision", device: "mps:0", files_dir: "/files",
};
const cpu: Device = { id: "cpu", type: "cpu", name: null, total_bytes: null, free_bytes: null, allocated_bytes: null };
const mps: Device = { ...cpu, id: "mps", type: "mps", total_bytes: 18e9, allocated_bytes: 4.1e9 };

function mount(path = "/workbench-expert") {
  const server = {
    reachable: true,
    token: null as string | null,
    models: [] as Partial<EngineModel>[],
    inference: off,
    inventory: { auto: "cpu", devices: [cpu, mps] } as { auto: string; devices: Device[] } | null,
  };
  const requests = vi.fn(async (url: string, options?: RequestInit) => {
    if (!server.reachable) throw new TypeError("Failed to fetch");
    if (server.token && new Headers(options?.headers).get("Authorization") !== `Bearer ${server.token}`) {
      return Response.json({ detail: "Bearer token required" }, { status: 401 });
    }
    const engine = () => Response.json({
      state: server.inference.enabled ? "ready" : "off", model: server.inference.model, device: server.inference.device,
      revision: server.inference.revision, error: null, progress: null, started: null, models: server.models, devices: server.inventory,
    });
    switch (url.split("?")[0]) {
      case "/api/engine/load":
        server.inference = { ...served, device: "cpu", model: JSON.parse(String(options?.body)).model };
        return engine();
      case "/api/health": return Response.json({ ok: true, version: "test", device: "cpu" });
      case "/api/inference": return Response.json(server.inference);
      case "/api/engine": return engine();
      case "/api/jobs": return Response.json({ jobs: [] });
      case "/api/devices": return server.inventory ? Response.json(server.inventory) : new Response(null, { status: 404 });
      case "/api/workspace": return Response.json({ root: "/workspace", runs_root: "/runs" });
      case "/api/models": return Response.json({ models: [{ name: "example/chat" }, { name: "example/other" }] });
      case "/api/files": return Response.json({ files: [] });
      default: throw new Error(`Unexpected request ${url}`);
    }
  });
  vi.stubGlobal("fetch", requests);
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  history.replaceState(null, "", `/#${path}`);
  return { server, requests, show: () => render(<App />), user: userEvent.setup() };
}

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  localStorage.clear();
  delete document.documentElement.dataset.theme;
  history.replaceState(null, "", "/");
});

it.each([
  [null, "This server requires an API token"],
  ["old", "The server rejected this token"],
])("shows the appropriate 401 recovery and focuses the masked token field (stored token %s)", async (token, message) => {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  const { server, show, user } = mount();
  server.token = "current";
  show();

  expect((await screen.findAllByRole("alert")).map((alert) => alert.textContent)).toEqual([message]);
  expect(screen.queryByText("Chat server unavailable.")).toBeNull();
  const enterToken = screen.getByRole("link", { name: "Enter API token" });
  await user.click(enterToken);
  const field = await screen.findByLabelText("API token");
  await waitFor(() => expect(document.activeElement).toBe(field));
  expect(field).toHaveProperty("type", "password");
  expect(field).toHaveProperty("value", token ?? "");

  await user.click(screen.getByRole("button", { name: "Save token" }));
  const feedback = await within(screen.getByRole("form", { name: "Connection" })).findByText(token ? "Token rejected" : "API token required");
  expect(field.getAttribute("aria-describedby")).toBe(feedback.id);
  expect(field.getAttribute("aria-invalid")).toBe("true");

  // The same recovery link can return focus to the field while already on Settings.
  await user.click(screen.getByRole("link", { name: "Enter API token" }));
  expect(document.activeElement).toBe(field);
  await user.clear(field);
  await user.type(field, " current ");
  await user.click(screen.getByRole("button", { name: "Save token" }));
  expect(await within(screen.getByRole("form", { name: "Connection" })).findByText("Connected")).toBeTruthy();
  expect(field.hasAttribute("aria-invalid")).toBe(false);
  expect(screen.queryByRole("alert")).toBeNull();
  expect(localStorage.getItem(TOKEN_KEY)).toBe("current");
});

it("reports connection without claiming token acceptance on a server that does not require a token", async () => {
  const { requests, show, user } = mount("/settings");
  show();
  await screen.findByText("No chat model loaded.");

  const form = within(screen.getByRole("form", { name: "Connection" }));
  await user.type(form.getByLabelText("API token"), "unused-token");
  await user.click(form.getByRole("button", { name: "Save token" }));

  expect(await form.findByText("Connected")).toHaveProperty("role", "status");
  const lastHealthCheck = requests.mock.calls.filter(([url]) => url === "/api/health").at(-1);
  expect(new Headers(lastHealthCheck?.[1]?.headers).get("Authorization")).toBe("Bearer unused-token");
});

it("shows one recovery card when unreachable and refreshes readiness on retry", async () => {
  const { server, requests, show, user } = mount();
  server.reachable = false;
  show();

  const alerts = await screen.findAllByRole("alert");
  expect(alerts).toHaveLength(1);
  expect(within(alerts[0]!).getByText("Can't reach the Tenet server")).toBeTruthy();
  expect(screen.queryByRole("link", { name: "Enter API token" })).toBeNull();
  const retry = screen.getByRole("button", { name: "Retry connection" });

  server.reachable = true;
  await user.click(retry);
  // The compute pill replaces the old model strip; the engine reports no model.
  expect(await screen.findByRole("link", { name: "Set up compute" })).toBeTruthy();
  expect(await screen.findByText(/No model is loaded/)).toBeTruthy();
  expect(screen.getByRole("link", { name: "Open Compute" }).getAttribute("href")).toBe("#/compute");
  expect(screen.queryByRole("alert")).toBeNull();
  expect(requests.mock.calls.filter(([url]) => url === "/api/health")).toHaveLength(2);
  expect(requests.mock.calls.filter(([url]) => url === "/api/inference")).toHaveLength(3); // first load, retry, and opening the comparison
});

it("shows connection recovery without a click when the server stops, and returns to the page after it", async () => {
  const { server, requests, show, user } = mount();
  show();
  await screen.findByRole("link", { name: "Open Compute" });
  server.reachable = false;

  expect(await screen.findByRole("alert", undefined, { timeout: 7000 })).toHaveProperty("textContent", expect.stringContaining("Can't reach the Tenet server"));
  expect(screen.queryByText("Chat server unavailable.")).toBeNull();
  expect(requests.mock.calls.filter(([url]) => url === "/api/health")).toHaveLength(2);

  server.reachable = true;
  await user.click(screen.getByRole("button", { name: "Retry connection" }));
  expect(await screen.findByRole("link", { name: "Open Compute" })).toBeTruthy();
  expect(screen.queryByRole("alert")).toBeNull();
}, 10000);

it("leads from the offline page to a loaded model and updates the shared model readiness", async () => {
  const { server, show, user } = mount();
  server.models = ["example/chat", "example/other"].map((name) => ({ name, repo: name, cached: true }));
  show();

  expect(await screen.findByText("No model is loaded. Choose and load one on the Compute page, then come back here.")).toBeTruthy();
  expect(await screen.findByRole("link", { name: "Set up compute" })).toBeTruthy();
  await user.click(screen.getByRole("link", { name: "Open Compute" }));
  const card = (await screen.findByText("example/other", { selector: "strong" })).closest<HTMLElement>(".model-card")!;
  await user.click(within(card).getByRole("button", { name: "Load" }));
  expect(await screen.findByRole("link", { name: "example/other · CPU only" })).toBeTruthy();

  history.back();
  expect(await screen.findByRole("button", { name: "Compare replies" })).toBeTruthy();
  expect(screen.queryByText(/No model is loaded/)).toBeNull();
});

it("uses the reported ordinals to distinguish identical GPUs", async () => {
  const { server, show } = mount("/settings");
  const gpu: Device = { ...cpu, id: "cuda:0", type: "cuda", name: "Example GPU" };
  server.inventory = { auto: "cuda:1", devices: [gpu, { ...gpu, id: "cuda:1" }] };
  show();

  const table = await screen.findByRole("table", { name: "Device inventory" });
  expect(within(table).getByRole("rowheader", { name: "NVIDIA GPU 0" })).toBeTruthy();
  expect(within(table).getByRole("rowheader", { name: "NVIDIA GPU 1" })).toBeTruthy();
  expect(within(table).getAllByRole("cell", { name: "Example GPU" })).toHaveLength(2);
  expect(screen.getByText("Automatic device for new jobs").nextElementSibling?.textContent).toBe("NVIDIA GPU 1 (Example GPU)");
});

it.each([
  ["cpu", "CPU", "mps", "Apple GPU"],
  ["mps:0", "Apple GPU", "cpu", "CPU"],
])("marks the serving %s separately from the automatic job device", async (device, servingLabel, auto, automaticLabel) => {
  const { server, show, user } = mount("/settings");
  server.inference = { ...served, device };
  server.inventory = { auto, devices: [cpu, mps] };
  show();

  const automatic = await screen.findByText("Automatic device for new jobs");
  const inventory = screen.getByRole("table", { name: "Device inventory" });
  const servingRow = within(inventory).getByRole("rowheader", { name: servingLabel }).closest("tr")!;
  const automaticRow = within(inventory).getByRole("rowheader", { name: automaticLabel }).closest("tr")!;
  expect(within(servingRow).getByText("Chat model in use")).toBeTruthy();
  expect(within(automaticRow).queryByText("Chat model in use")).toBeNull();
  expect(automatic.nextElementSibling?.textContent).toBe(automaticLabel);
  expect(within(inventory).getByText("18.0 GB limit")).toBeTruthy();
  expect(within(inventory).getByText("4.1 GB in use")).toBeTruthy();
  expect(within(inventory).getAllByText("Unmeasured")).toHaveLength(2);

  expect(await screen.findByRole("link", { name: /^example\/chat · / })).toBeTruthy();
  expect(within(screen.getByRole("main")).getAllByRole("heading", { level: 2 }).map((h) => h.textContent))
    .toEqual(["Connection", "Model and devices", "Appearance"]);
  const disclosure = screen.getByText("Server details").closest("details")!;
  expect(disclosure.open).toBe(false);
  await user.click(screen.getByText("Server details"));
  const details = within(disclosure);
  expect(details.getByText(device, { exact: true })).toBeTruthy();
  expect(details.getByText("test-revision")).toBeTruthy();
  expect(details.getByText("Model default")).toBeTruthy();
  expect(details.getByText("/workspace")).toBeTruthy();
  expect(details.getByText("/runs")).toBeTruthy();
  expect(details.getByText("/files")).toBeTruthy();
  expect(details.getByText(`tenet app --model example/chat --device ${device === "cpu" ? device : "mps"} --workspace /workspace --runs /runs --files /files`)).toBeTruthy();
});

it("persists the theme and falls back to the health device when inventory is unavailable on older servers", async () => {
  localStorage.setItem("tenet.theme", "dark");
  const { server, show, user } = mount("/settings");
  server.inventory = null;
  show();

  const theme = await screen.findByLabelText("Theme");
  expect(theme).toHaveProperty("value", "dark");
  await user.selectOptions(theme, "light");
  expect(localStorage.getItem("tenet.theme")).toBe("light");
  expect(document.documentElement.dataset.theme).toBe("light");
  expect(await screen.findByRole("rowheader", { name: "CPU" })).toBeTruthy();
  expect(screen.getByText("Automatic device for new jobs").nextElementSibling?.textContent).toBe("CPU");
});
