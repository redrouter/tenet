import { afterEach, beforeEach, expect, vi } from "vitest";
import { getDevices, type Device } from "../api/devices";

export const gpu: Device = { id: "cuda:0", type: "cuda", name: "Test GPU", total_bytes: 80e9, free_bytes: 12.3e9, allocated_bytes: null };
export const mps: Device = { id: "mps", type: "mps", name: null, total_bytes: 18e9, free_bytes: null, allocated_bytes: 4.1e9 };
export const cpu: Device = { id: "cpu", type: "cpu", name: null, total_bytes: 64e9, free_bytes: null, allocated_bytes: null };
const inventory = { auto: "mps", devices: [gpu, mps, cpu] };

// Static rendering has no effects. Supply the load results that the mounted views receive.
export const loaded = new Map<unknown, unknown>();
vi.mock("../pages/Concept/useLoad", () => ({
  useLoad: (load: unknown) => [loaded.has(load) ? loaded.get(load) : null, () => {}],
}));

beforeEach(() => vi.stubGlobal("localStorage", { getItem: () => null }));
afterEach(() => { loaded.clear(); vi.unstubAllGlobals(); });

export async function loadDevices(status = 200) {
  const fetch = vi.fn().mockResolvedValue(Response.json(inventory, { status }));
  vi.stubGlobal("fetch", fetch);
  loaded.set(getDevices, await getDevices());
  expect(fetch).toHaveBeenCalledWith("/api/devices", expect.anything());
}
