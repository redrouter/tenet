import { renderToStaticMarkup as html } from "react-dom/server";
import { expect, it } from "vitest";
import { formatDeviceMemory } from "../api/devices";
import { cpu, gpu, loadDevices, mps } from "./deviceFixtures";
import { DeviceSelect } from "./DeviceSelect";

const note = "The chat model is also loaded on this device.";
function select(value = "auto", chatDevice: string | null = null) {
  return html(<DeviceSelect value={value} onChange={() => {}} chatDevice={chatDevice} />);
}

it("formats measured decimal GB, including partial measurements and zero", () => {
  expect(formatDeviceMemory(gpu)).toEqual({ memory: "12.3 of 80.0 GB free", inUse: "" });
  expect(formatDeviceMemory(mps)).toEqual({ memory: "18.0 GB limit", inUse: "4.1 GB in use" });
  expect(formatDeviceMemory(cpu)).toEqual({ memory: "64.0 GB RAM", inUse: "" });
  expect(formatDeviceMemory({ ...gpu, free_bytes: null }).memory).toBe("80.0 GB");
  expect(formatDeviceMemory({ ...gpu, total_bytes: null, free_bytes: 0 }).memory).toBe("0.0 GB free");
  expect(formatDeviceMemory({ ...mps, total_bytes: null, allocated_bytes: 0 })).toEqual({ memory: "", inUse: "0.0 GB in use" });
});

it("uses reported ids as option values and omits missing label parts", async () => {
  await loadDevices();
  const out = select("cuda:0");
  expect(out.match(/<option[^>]*>[^<]*/g)).toEqual([
    '<option value="auto">auto (mps)', '<option value="cuda:0" selected="">cuda:0 · Test GPU · 12.3 of 80.0 GB free',
    '<option value="mps">mps · 18.0 GB limit · 4.1 GB in use', '<option value="cpu">cpu · 64.0 GB RAM',
  ]);
});

it("shows the legacy choices on 404 without claiming a resolved id or memory", async () => {
  await loadDevices(404);
  expect(select().match(/<option[^>]*>[^<]*/g)).toEqual([
    '<option value="auto" selected="">auto', '<option value="cuda">cuda', '<option value="mps">mps', '<option value="cpu">cpu',
  ]);
  expect(select("auto", "cuda:0")).not.toContain(note);
  expect(select("cuda", "cuda:0")).toContain(note);
  await expect(loadDevices(500)).rejects.toMatchObject({ status: 500 });
});

it("matches the resolved or explicit device, preserving GPU indices", async () => {
  await loadDevices();
  expect(select("auto", "mps:0")).toContain(note);
  expect(select("cuda:0", "cuda")).toContain(note);
  expect(select("cuda:0", "cuda:1")).not.toContain(note);
  expect(select("cpu", "mps")).not.toContain(note);
  expect(select("auto", null)).not.toContain(note);
});
