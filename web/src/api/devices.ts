import { api, ApiError } from "./client";

export interface Device {
  id: `cuda:${number}` | "mps" | "cpu";
  type: "cuda" | "mps" | "cpu";
  name: string | null;
  total_bytes: number | null;
  free_bytes: number | null;
  allocated_bytes: number | null;
}

interface DeviceInventory {
  auto: string;
  devices: Device[];
}

/** Older servers have no inventory route. */
export async function getDevices(): Promise<DeviceInventory | undefined> {
  try {
    return await api.get<DeviceInventory>("/api/devices");
  } catch (error) {
    if (error instanceof ApiError && error.status === 404) return undefined;
    throw error;
  }
}

export function formatDeviceMemory(device: Device) {
  const gb = (bytes: number) => (bytes / 1e9).toFixed(1);
  const { total_bytes: total, free_bytes: free, allocated_bytes: allocated } = device;
  let memory = "";
  if (total !== null) {
    const suffix = { cpu: " RAM", mps: " limit", cuda: "" }[device.type];
    memory = `${gb(total)} GB${suffix}`;
  }
  if (device.type === "cuda" && free !== null) {
    memory = total === null ? `${gb(free)} GB free` : `${gb(free)} of ${memory} free`;
  }
  const inUse = allocated === null ? "" : `${gb(allocated)} GB in use`;
  return { memory, inUse };
}
