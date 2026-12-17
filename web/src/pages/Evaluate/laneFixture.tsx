import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { vi } from "vitest";
import type { ReactNode } from "react";
import { JobsProvider } from "../../jobs/JobsProvider";
import { createClient } from "../../api/client";
import type { Job } from "../../api/types";

export const file = { name: "poems.tenet.safetensors", behavior_digest: "poems", binding: { source: { hf_repo: "example/model", revision: "fixture" } } };
export const finished: Job = { id: "saved", command: "eval", argv: ["eval", "--json"], label: "Poems", created: 1, started: 2, finished: 3, state: "succeeded", exit_code: 0, progress: null, attempt: 1 };
export function openPage(page: ReactNode, path: string, responses: Record<string, unknown> = {}) {
  const routes: Record<string, unknown> = { "/api/files": { files: [file] }, "/api/workspace": { root: "/work" },
    "/api/models": { models: [{ name: "local", repo: "example/model", revision: "fixture" }] }, "/api/devices": { devices: [] },
    "/api/inference": { enabled: false }, "/api/jobs?limit=100": { jobs: [] }, ...responses };
  const fetcher = vi.fn(async (url: string, init?: RequestInit) => {
    const value = routes[url];
    if (value === undefined) throw Error("Unexpected request " + url);
    const data = await (typeof value === "function" ? value(init) : value);
    return data instanceof Response ? data : Response.json(data);
  });
  vi.stubGlobal("fetch", fetcher);
  render(<MemoryRouter initialEntries={[path]}><JobsProvider client={createClient()}>{page}</JobsProvider></MemoryRouter>);
  return fetcher;
}
