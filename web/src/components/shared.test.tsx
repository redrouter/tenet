// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { HashRouter, Link, MemoryRouter, Route, Routes } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import type { InferenceInfo } from "../api/inference";
import { Chip } from "./Chip";
import { CopyCommand } from "./CopyCommand";
import { CopyValue } from "./CopyValue";
import { DocsLink } from "./DocsLink";
import { EmptyState } from "./EmptyState";
import { InfoTip } from "./InfoTip";
import { ModelStatus } from "./ModelStatus";
import { PageHeader } from "./PageHeader";
import { StatTile } from "./StatTile";
import { StatusBadge, type StatusTone } from "./StatusBadge";

afterEach(cleanup);

it("renders a chip and all four labelled badge tones", () => {
  const badges = [
    ["Unmeasured", "neutral"], ["Saved", "success"], ["Partial coverage", "warning"], ["Failed", "error"],
  ] as const satisfies readonly (readonly [string, StatusTone])[];
  render(<><Chip>example/model</Chip>{badges.map(([label, tone]) => <StatusBadge key={tone} label={label} tone={tone} />)}</>);
  expect(screen.getByText("example/model").classList.contains("meta-chip")).toBe(true);
  for (const [label, tone] of badges) expect(screen.getByText(label).dataset.tone).toBe(tone);
});

it("shows a statistic with its label, unit, and sample detail, including zero", () => {
  render(<StatTile label="Matches" value={0} unit="replies" detail="10 tested" />);
  expect(screen.getByText("Matches").tagName).toBe("DT");
  expect(screen.getByText("0 replies").tagName).toBe("DD");
  expect(screen.getByText("10 tested")).toBeTruthy();
});

it("copies a command, and shows it selected with a hint when the browser refuses", async () => {
  const user = userEvent.setup();
  const writeText = vi.spyOn(navigator.clipboard, "writeText").mockResolvedValue(undefined);
  const { rerender } = render(<CopyCommand argv={["app", "--model", "example/other"]} />);
  await user.click(screen.getByRole("button", { name: "Copy command" }));
  expect(writeText).toHaveBeenCalledWith("tenet app --model example/other");
  await screen.findByText("Copied");

  writeText.mockRejectedValueOnce(new Error("Clipboard denied"));
  await user.click(screen.getByRole("button", { name: "Copy command" }));
  await screen.findByText("Select the command to copy.");
  const command = screen.getByText("tenet app --model example/other");
  expect(command.closest("details")?.open).toBe(true);
  expect(document.activeElement).toBe(command.parentElement?.parentElement);

  rerender(<CopyCommand argv={["app", "--model", "example/chat"]} />);
  expect(screen.getByText("Command").closest("details")?.open).toBe(false);
  expect(screen.queryByText("Select the command to copy.")).toBeNull();
});

it("provides one primary recovery action that works from the keyboard", async () => {
  const user = userEvent.setup(), create = vi.fn();
  const { rerender } = render(<EmptyState message="There are no files yet." action={{ label: "Create file", onClick: create }} />);
  expect(screen.getByText("There are no files yet.")).toBeTruthy();
  const button = screen.getByRole("button", { name: "Create file" });
  expect(button.classList.contains("primary")).toBe(true);
  await user.tab();
  await user.keyboard("{Enter}");
  expect(create).toHaveBeenCalledOnce();
  rerender(<EmptyState message="There are no files yet." action={{ label: "Open Extract", href: "#/extract" }} />);
  expect(screen.getByRole("link", { name: "Open Extract" }).getAttribute("href")).toBe("#/extract");
  expect(screen.queryByRole("button")).toBeNull();
});

it("moves focus to the new page title and keeps its purpose visible", async () => {
  render(<MemoryRouter initialEntries={["/workbench"]}>
    <Link to="/extract">Go to Extract</Link>
    <Routes>
      <Route path="/workbench" element={<PageHeader title="Workbench" purpose="Compare model replies." />} />
      <Route path="/extract" element={<PageHeader title="Extract" purpose="Create a steering file." />} />
    </Routes>
  </MemoryRouter>);
  expect(document.activeElement).toBe(screen.getByRole("heading", { level: 1, name: "Workbench" }));
  await userEvent.setup().click(screen.getByRole("link", { name: "Go to Extract" }));
  expect(document.activeElement).toBe(screen.getByRole("heading", { level: 1, name: "Extract" }));
  expect(screen.getByText("Create a steering file.")).toBeTruthy();
});

it("leaves focus available for a deep-linked job", () => {
  render(<MemoryRouter initialEntries={["/runs?job=example"]}><PageHeader title="Runs" purpose="Open a run." /></MemoryRouter>);
  expect(document.activeElement).toBe(document.body);
});

it("opens docs on focus and returns focus on Escape from the named link", async () => {
  const user = userEvent.setup();
  render(<><DocsLink topic="strength" /><button>Next</button></>);
  const info = screen.getByRole("button", { name: "Info about strength" });
  expect(info.textContent).toBe("i");
  expect(info.getAttribute("aria-expanded")).toBe("false");
  await user.tab();
  expect(document.activeElement).toBe(info);
  expect(info.getAttribute("aria-expanded")).toBe("true");
  expect(screen.getByText(/Strength scales the effect/)).toBeTruthy();
  const docs = screen.getByRole("link", { name: "Read about strength" });
  expect(docs.getAttribute("href")).toBe("https://docs.redrouter.org/tenet/tune");
  await user.tab();
  expect(document.activeElement).toBe(docs);
  await user.keyboard("{Escape}");
  expect(document.activeElement).toBe(info);
  expect(info.getAttribute("aria-expanded")).toBe("false");
  expect(screen.queryByRole("link")).toBeNull();
  await user.keyboard(" ");
  expect(screen.getByRole("link", { name: "Read about strength" })).toBeTruthy();
  await user.tab();
  await user.tab();
  expect(document.activeElement).toBe(screen.getByRole("button", { name: "Next" }));
  expect(info.getAttribute("aria-expanded")).toBe("false");
});

it.each(["MouseLeft", "TouchA"])("opens a text-only tip on %s and dismisses outside", async (pointer) => {
  const user = userEvent.setup();
  render(<><InfoTip label="Info about files" text="Files are saved to the workspace." /><button>Outside</button></>);
  const info = screen.getByRole("button", { name: "Info about files" });
  await user.pointer({ keys: `[${pointer}]`, target: info });
  expect(screen.getByText("Files are saved to the workspace.")).toBeTruthy();
  expect(screen.queryByRole("link")).toBeNull();
  await user.click(screen.getByRole("button", { name: "Outside" }));
  expect(info.getAttribute("aria-expanded")).toBe("false");
});

it("copies the complete value and focuses and selects a labelled read-only fallback", async () => {
  const user = userEvent.setup();
  const clipboard = vi.spyOn(navigator, "clipboard", "get");
  const writeText = vi.spyOn(navigator.clipboard, "writeText");
  const value = "/workspace/examples/format.tenet.safetensors";
  render(<CopyValue name="format.tenet.safetensors" value={value} />);
  const fullValue = screen.getByText(value).closest("details")!;
  expect(fullValue.open).toBe(false);
  expect(screen.getByText("format.tenet.safetensors")).toBeTruthy();
  await user.tab();
  await user.keyboard("{Enter}");
  expect(writeText).toHaveBeenCalledWith(value);
  expect(screen.getByRole("status").textContent).toBe("Copied");
  clipboard.mockReturnValue(undefined as unknown as Clipboard);
  await user.keyboard("{Enter}");
  expect(fullValue.open).toBe(true);
  const field = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "format.tenet.safetensors" });
  expect(screen.getByRole("status").textContent).toBe("Copy failed. Copy the selected value manually.");
  expect(field.value).toBe(value);
  expect(field.readOnly).toBe(true);
  expect(document.activeElement).toBe(field);
  expect([field.selectionStart, field.selectionEnd]).toEqual([0, value.length]);
  await user.click(screen.getByText("Full value"));
  expect(fullValue.open).toBe(false);
  await user.click(screen.getByRole("button", { name: "Copy format.tenet.safetensors" }));
  expect(fullValue.open).toBe(true);
  expect(document.activeElement).toBe(field);
  clipboard.mockRestore();
});

const off: InferenceInfo = { enabled: false, model: null, revision: null, device: null, files_dir: null, files: [], skipped: [] };

it.each([["mps:0", "Apple GPU"], ["cuda:1", "NVIDIA GPU"], ["cpu", "CPU"]])("shows a ready chat model on %s", (device, name) => {
  render(<HashRouter><ModelStatus settingsPath="/settings" info={{
    ...off, enabled: true, model: "example/chat", device,
    files: [{ name: "format", kind: "file", source: "format.tenet.safetensors", files: [] }],
  }} /></HashRouter>);
  const status = within(screen.getByRole("status", { name: "Chat model status" }));
  expect(status.getByText("Ready").dataset.tone).toBe("success");
  expect(status.getByText("example/chat")).toBeTruthy();
  expect(status.getByText(name)).toBeTruthy();
  expect(status.getByText("1 steering variant")).toBeTruthy();
  expect(screen.getByRole("link", { name: "Model settings" }).getAttribute("href")).toBe("#/settings");
});

it("distinguishes loading, a disabled chat model, and an unavailable API", () => {
  const strip = (info: InferenceInfo | string | null) => <MemoryRouter><ModelStatus info={info} settingsPath="/settings" /></MemoryRouter>;
  const { rerender } = render(strip(null));
  expect(screen.getByText("Checking chat model…").dataset.tone).toBe("neutral");
  rerender(strip(off));
  expect(screen.getByText("No chat model").dataset.tone).toBe("neutral");
  expect(screen.getByText("0 steering variants")).toBeTruthy();
  rerender(strip("Connection refused"));
  expect(screen.getByText("Unavailable").dataset.tone).toBe("error");
  expect(screen.queryByText(/steering variant/)).toBeNull();
});
