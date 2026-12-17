// The compute engine: which base model is loaded, on which device, and its download state
// (tenet/app/routes/engine.py is the source of truth).
import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { ApiError, createRequest } from "../api/client";
import type { Device } from "../api/devices";

export type EngineState = "off" | "downloading" | "loading" | "ready" | "unloading" | "error";

export interface EngineModel {
  name: string; repo: string; revision: string; reference: boolean;
  download_bytes: number | null; cached: boolean; weights_bytes: number | null;
  memory_estimate_bytes: number | null; fits: boolean | null; recommended: boolean;
}

export interface Engine {
  state: EngineState; model: string | null; device: string | null; revision: string | null; error: string | null;
  progress: { phase: "download" | "load"; done_bytes: number | null; total_bytes: number | null; message: string | null } | null;
  started: string | null;
  models: EngineModel[];
  devices: { auto: string; devices: Device[] } | null;
}

/** Session key for the model Create unloaded to make room for a build: {model, device}. */
export const UNLOADED = "tenet.create.unloaded";

const request = createRequest();
const json = async <T,>(path: string, init?: RequestInit) => (await (await request(path, init)).json()) as T;
const post = <T,>(path: string, body?: unknown) => json<T>(path, body === undefined ? { method: "POST" }
  : { method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" } });

export const engineApi = {
  get: () => json<Engine>("/api/engine"),
  load: async (model: string, device = "auto", confirmDownload = false) => {
    const engine = await post<Engine>("/api/engine/load", { model, device, ...(confirmDownload ? { confirm_download: true } : {}) });
    sessionStorage.removeItem(UNLOADED); // the model Create unloaded is no longer the one to go back to
    return engine;
  },
  unload: () => post<Engine>("/api/engine/unload"),
  /** Make newly written workspace files available to chat without reloading the model. */
  reloadFiles: () => post<unknown>("/api/engine/reload-files").catch((e: unknown) => {
    if (e instanceof ApiError && (e.status === 404 || e.status === 405)) return null;
    throw e;
  }),
};

/** The server's own sentence from an error response, else the error's message. */
export function errorText(err: unknown): string {
  if (err instanceof ApiError) {
    try {
      const { detail, error } = JSON.parse(err.body) as { detail?: string | { message?: string }; error?: { message?: string } };
      const text = typeof detail === "string" ? detail : detail?.message ?? error?.message;
      if (text) return text;
    } catch { /* not JSON */ }
  }
  return err instanceof Error ? err.message : String(err);
}

export const busy = (e: Engine | null) => !!e && ["downloading", "loading", "unloading"].includes(e.state);

export interface EngineContextValue { engine: Engine | null; error: string | null; refresh: () => void }
export const EngineContext = createContext<EngineContextValue>({ engine: null, error: null, refresh: () => {} });
export const useEngine = () => useContext(EngineContext);

/** Poll the engine: fast while a download or load runs, slowly otherwise. */
export function useEngineState(): EngineContextValue {
  const [engine, setEngine] = useState<Engine | null>(null);
  const [error, setError] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Only the latest read counts: an older answer must not bring back a model that was just unloaded,
  // or start a second polling loop.
  const serial = useRef(0);
  const tick = useCallback(async () => {
    const read = ++serial.current;
    if (timer.current) clearTimeout(timer.current);
    let next = 5000;
    try {
      const e = await engineApi.get();
      if (read !== serial.current) return;
      setEngine(e); setError(null);
      if (busy(e)) next = 1000;
    } catch (err) {
      if (read !== serial.current) return;
      setError(err instanceof ApiError && err.status === 404
        ? "This server has no engine API. Update Tenet, or launch with tenet app --model."
        : errorText(err));
    }
    timer.current = setTimeout(() => void tick(), next);
  }, []);
  useEffect(() => {
    void tick();
    return () => { ++serial.current; if (timer.current) clearTimeout(timer.current); };
  }, [tick]);
  return { engine, error, refresh: () => void tick() };
}

export const gb = (bytes: number | null | undefined, digits = 1) =>
  bytes == null ? null : `${(bytes / 1e9).toFixed(digits)} GB`;

export function deviceLabel(d: Device | undefined): string {
  if (!d) return "Unknown device";
  if (d.type === "mps") return `${d.name ?? "Apple silicon"} GPU`;
  if (d.type === "cuda") return d.name ?? "NVIDIA GPU";
  return "CPU only";
}

/** Device ids as the inventory and `--device` spell them. PyTorch reports "mps:0", which the CLI refuses. */
export const deviceId = (id: string) => (id === "cuda" ? "cuda:0" : id.replace(/^mps:0$/, "mps"));
const exactDevice = (e: Engine | null) => e?.devices?.devices.find((d) => deviceId(d.id) === deviceId(e.device ?? ""));

/** The inventory entry for the engine's device, or the closest one to name on screen. */
export function engineDevice(e: Engine | null): Device | undefined {
  return exactDevice(e) ?? e?.devices?.devices.find((d) => d.type === (e.device ?? "").split(":")[0]) ?? autoDevice(e);
}

/** A build loads its own copy of the base next to the chat copy. `fits` is null when either figure is unknown. */
export function twoCopies(e: Engine) {
  const estimate = e.models.find((m) => m.name === e.model)?.memory_estimate_bytes ?? null;
  const total = exactDevice(e)?.total_bytes ?? null;
  return { estimate, total, fits: estimate === null || total === null ? null : 2 * estimate <= total };
}

export function autoDevice(e: Engine | null): Device | undefined {
  return e?.devices?.devices.find((d) => d.id === e.devices?.auto);
}
