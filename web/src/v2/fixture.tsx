// Shared setup for the tests of these screens: a stubbed server and the contexts the shell provides.
import type { ReactNode } from "react";
import type { InferenceInfo } from "../api/inference";
import { openPage } from "../pages/Evaluate/laneFixture";
import { EngineContext, useEngineState, type Engine, type EngineModel } from "./engine";

export const small: EngineModel = { name: "small-1b", repo: "example/small", revision: "r1", reference: false, download_bytes: 2e9,
  cached: true, weights_bytes: 2e9, memory_estimate_bytes: 3e9, fits: true, recommended: true };
export const large: EngineModel = { ...small, name: "large-9b", repo: "example/large", revision: "r2", cached: false,
  download_bytes: 18.4e9, memory_estimate_bytes: 22e9, recommended: false };
export const apple = { id: "mps", type: "mps", name: "Test chip", total_bytes: 16e9, free_bytes: null, allocated_bytes: null } as const;
export const processor = { ...apple, id: "cpu", type: "cpu", name: null, total_bytes: 64e9 } as const;
/** PyTorch reports the Apple GPU as "mps:0". */
export const ready: Engine = { state: "ready", model: "small-1b", device: "mps:0", revision: "r1", error: null, progress: null, started: "t1",
  models: [small, large], devices: { auto: "mps", devices: [apple, processor] } };
export const off: Engine = { ...ready, state: "off", model: null, device: null, revision: null, started: null };
export const chat = (files: InferenceInfo["files"], more: Partial<InferenceInfo> = {}): InferenceInfo =>
  ({ enabled: true, model: "small-1b", revision: "r1", device: "mps:0", files_dir: "/work/files", files, skipped: [], ...more });
export const registered = (name: string, digest = name): InferenceInfo["files"][number] =>
  ({ name, kind: "file", source: `${name}.tenet.safetensors`, files: [{ label: name, behavior_digest: digest, multiplier: 1 }] });
export const refuse = (status: number, body: unknown) => () => Response.json(body, { status });
export const body = (init?: RequestInit) => JSON.parse(String(init?.body));

function Contexts({ children }: { children: ReactNode }) {
  return <EngineContext.Provider value={useEngineState()}>{children}</EngineContext.Provider>;
}

/** A server with one engine: load and unload change what GET /api/engine reports. */
export function open(page: ReactNode, path: string, start: Engine, responses: Record<string, unknown> = {}) {
  const server = { engine: start, calls: [] as string[], loads: [] as Record<string, unknown>[] };
  const requests = openPage(<Contexts>{page}</Contexts>, path, {
    "/api/engine": () => server.engine,
    "/api/engine/unload": () => { server.calls.push("unload"); return (server.engine = { ...off, models: start.models, devices: start.devices }); },
    "/api/engine/load": (init: RequestInit) => {
      const load = body(init);
      server.calls.push("load"); server.loads.push(load);
      return (server.engine = { ...start, state: "loading", model: load.model, device: load.device, started: "t2" });
    },
    "/api/engine/reload-files": chat([]),
    ...responses,
  });
  return Object.assign(server, { requests });
}
