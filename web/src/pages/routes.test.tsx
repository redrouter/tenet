// @vitest-environment jsdom
import { cleanup, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ADVANCED, App } from "../App";
import { NAV_GROUPS, PAGES, PURPOSES, pathOf } from "./routes";

const engine = {
  state: "ready", model: "example/chat", device: "cpu", revision: null, error: null, progress: null, started: null,
  models: [], devices: { auto: "cpu", devices: [] },
};

function serve(path: string) {
  const responses: Record<string, unknown> = {
    "/api/health": { ok: true, version: "test", device: "cpu" },
    "/api/inference": {
      enabled: true, model: "example/chat", revision: null, device: "cpu", files_dir: null, files: [], skipped: [],
    },
    "/api/engine": engine,
    "/api/jobs": { jobs: [] },
    "/api/files": { files: [] },
    "/api/devices": { auto: "cpu", devices: [] },
    "/api/workspace": { root: "/workspace" },
  };
  // Pages under test may ask for more; answer those with 404 so only the shell matters here.
  vi.stubGlobal("fetch", async (url: string) => {
    const body = responses[url.split("?")[0]!];
    return body === undefined ? Response.json({ detail: "Not found" }, { status: 404 }) : Response.json(body);
  });
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  history.replaceState(null, "", `/#${path}`);
  render(<App />);
  return userEvent.setup();
}

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  history.replaceState(null, "", "/");
});

describe("page registry", () => {
  const pages = NAV_GROUPS.flatMap((group) => [...group.pages]);

  it("lists every built page with a distinct path and a purpose", () => {
    expect(Object.keys(PAGES).sort()).toEqual([...pages].sort());
    expect(Object.keys(PURPOSES).sort()).toEqual([...pages].sort());
    expect(new Set(pages.map(pathOf)).size).toBe(pages.length);
  });

  it("keeps every expert page except the Workbench reachable from the Advanced menu", () => {
    expect([...ADVANCED].sort()).toEqual(pages.filter((page) => page !== "Workbench").sort());
  });
});

it("shows Create, Try and Library in the top bar and lists the expert pages under Advanced", async () => {
  const user = serve("/library");
  const nav = within(screen.getByRole("navigation", { name: "Main" }));
  const links = nav.getAllByRole("link");
  expect(links.map((link) => link.textContent)).toEqual(["Create", "Try", "Library"]);
  expect(links.map((link) => link.getAttribute("href"))).toEqual(["#/create", "#/try", "#/library"]);
  expect(nav.getByRole("link", { name: "Library", current: "page" })).toBeTruthy();

  expect(screen.queryByRole("navigation", { name: "Advanced" })).toBeNull();
  await user.click(screen.getByRole("button", { name: /Advanced/ }));
  const menu = within(screen.getByRole("navigation", { name: "Advanced" }));
  const items = menu.getAllByRole("link");
  expect(items.map((item) => item.getAttribute("href"))).toEqual(ADVANCED.map((page) => `#${pathOf(page)}`));
  expect(items.map((item) => item.textContent)).toContain("Tune strength");

  await user.click(menu.getByRole("link", { name: "Tune strength" }));
  expect(location.hash).toBe("#/tune");
  expect(screen.queryByRole("navigation", { name: "Advanced" })).toBeNull();
});

it("sends old Workbench links to Try with the same query", async () => {
  serve("/workbench?file=a.tenet.safetensors");
  await waitFor(() => expect(location.hash).toBe("#/try?file=a.tenet.safetensors"));
  const nav = within(screen.getByRole("navigation", { name: "Main" }));
  expect(nav.getByRole("link", { name: "Try", current: "page" })).toBeTruthy();
});

it("lists files built after the model loaded when the detailed comparison opens", async () => {
  serve("/library");
  const base = globalThis.fetch, calls: string[] = [];
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => { calls.push(url); return url === "/api/engine/reload-files" ? Response.json({}) : base(url, init); });
  await screen.findByRole("heading", { name: "Library" });
  calls.length = 0;
  location.hash = "#/workbench-expert";
  await waitFor(() => expect(calls.indexOf("/api/inference")).toBeGreaterThan(calls.indexOf("/api/engine/reload-files")));
  expect(calls).toContain("/api/engine/reload-files");
});

it("returns focus to the Activity button when the panel closes", async () => {
  const user = serve("/library");
  const button = screen.getByRole("button", { name: "Activity" });
  await user.click(button);
  await user.click(await screen.findByRole("button", { name: "Close" }));
  expect(document.activeElement).toBe(button);
});
