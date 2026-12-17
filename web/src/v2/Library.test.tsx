// @vitest-environment jsdom
import { cleanup, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { LibraryPage } from "./Library";
import { open, ready, refuse } from "./fixture";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

const file = (name: string, hf_repo: string, revision: string) =>
  ({ name: `${name}.tenet.safetensors`, behavior_digest: name, binding: { source: { hf_repo, revision } } });
const detail = { manifest: { provenance: { method: { name: "diff_means" } }, calibration: { operating_points: { default: 0.8 } } } };
const row = async (name: string) => within((await screen.findByText(name, { selector: "strong" })).closest("li")!);

it("offers Try only for files made for the loaded model", async () => {
  open(<LibraryPage />, "/library", ready, {
    "/api/files": { files: [file("mine", "example/small", "r1"), file("other", "example/large", "r2"), file("older", "example/small", "r0"), file("foreign", "example/unknown", "r9")] },
    "/api/files/mine.tenet.safetensors": detail, "/api/files/other.tenet.safetensors": { manifest: {} },
    "/api/files/older.tenet.safetensors": { manifest: {} }, "/api/files/foreign.tenet.safetensors": refuse(500, {}) });
  const mine = await row("mine");
  await mine.findByText("Works with the loaded model");
  await mine.findByText("Strength calibrated");
  expect(mine.getByRole("link", { name: "Try" }).getAttribute("href")).toBe("/try?file=mine.tenet.safetensors&digest=mine");
  const other = await row("other");
  other.getByText("Needs large-9b");
  expect(other.queryByRole("link", { name: "Try" })).toBeNull();
  expect(other.getByRole("link", { name: "Load large-9b" }).getAttribute("href")).toBe("/compute");
  (await row("older")).getByText("Made for another revision of small-1b");
  // Compute cannot load this base, and unread details are not reported as "not calibrated".
  const foreign = await row("foreign");
  foreign.getByText("Needs example/unknown");
  expect(foreign.queryByRole("link", { name: /^Load/ })).toBeNull();
  await foreign.findByText("Details could not be read");
  expect(foreign.queryByText("Strength not calibrated")).toBeNull();
});

it("leads to Create when empty and lists files that could not be read", async () => {
  open(<LibraryPage />, "/library", ready, { "/api/files": { files: [] } });
  await screen.findByText("No steering files yet.");
  expect(screen.getByRole("link", { name: "Create your first" }).getAttribute("href")).toBe("/create");
  cleanup();
  open(<LibraryPage />, "/library", ready, { "/api/files": { files: [{ name: "broken.tenet.safetensors", valid: false, error_code: "bad_header" }] } });
  await screen.findByText("None of your files can be used.");
  screen.getByText("1 file could not be read");
  screen.getByText("broken.tenet.safetensors");
  screen.getByText("bad_header");
});

it("shows a failed download", async () => {
  open(<LibraryPage />, "/library", ready, { "/api/files": { files: [file("mine", "example/small", "r1")] },
    "/api/files/mine.tenet.safetensors": detail, "/api/files/mine.tenet.safetensors/download": refuse(422, { detail: "Invalid artifact" }) });
  await userEvent.setup().click((await row("mine")).getByRole("button", { name: "Download file" }));
  await screen.findByText("Download failed: Invalid artifact");
});
