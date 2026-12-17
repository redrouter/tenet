// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { FileReceipt } from "./FileReceipt";

const name = "style.tenet.safetensors";
const digest = "verified-style";
const detailPath = "/api/files/" + name;

function mount(fetch: typeof globalThis.fetch) {
  vi.stubGlobal("fetch", fetch);
  render(<MemoryRouter><FileReceipt path={name} digest={digest} next="inspect" /></MemoryRouter>);
  return userEvent.setup();
}

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

it("links a verified file to Try without reading the chat registry", async () => {
  mount(async () => Response.json({ manifest: { digests: { behavior_digest: digest } } }));
  expect((await screen.findByRole("link", { name: "Try it" })).getAttribute("href")).toBe(`/try?file=${name}&digest=${digest}`);
  screen.getByRole("button", { name: "Download steering file" });
});

it.each([true, false])("withholds a replaced download (manifest already changed: %s)", async (changedBeforeDownload) => {
  let manifestDigest = digest;
  const header = new TextEncoder().encode(JSON.stringify({ __metadata__: { behavior_digest: "replacement" } }));
  const bytes = new Uint8Array(8 + header.length);
  new DataView(bytes.buffer).setBigUint64(0, BigInt(header.length), true);
  bytes.set(header, 8);
  const requests: string[] = [];
  const user = mount(async (url, init) => {
    if (url === "/api/inference") return Response.json({ enabled: false, files: [] });
    expect(init?.cache).toBe("no-store");
    requests.push(String(url));
    return url === detailPath ? Response.json({ manifest: { digests: { behavior_digest: manifestDigest } } }) : new Response(bytes);
  });
  const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  const createObjectURL = vi.fn(() => "blob:steering-file");
  vi.stubGlobal("URL", class extends URL { static createObjectURL = createObjectURL; });
  const download = await screen.findByRole("button", { name: "Download steering file" });
  if (changedBeforeDownload) manifestDigest = "replacement";
  await user.click(download);
  await screen.findByText("This file changed after it was saved.");
  expect(requests).toEqual(changedBeforeDownload ? [detailPath, detailPath] : [detailPath, detailPath, detailPath + "/download"]);
  expect(click).not.toHaveBeenCalled();
  expect(createObjectURL).not.toHaveBeenCalled();
  expect(screen.queryByRole("button", { name: "Download steering file" })).toBeNull();
  manifestDigest = digest;
  await user.click(screen.getByRole("button", { name: "Retry file check" }));
  await screen.findByRole("button", { name: "Download steering file" });
});
