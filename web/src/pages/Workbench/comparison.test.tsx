// @vitest-environment jsdom
import { webcrypto } from "node:crypto";
import { readFileSync } from "node:fs";
import { URL as NodeURL } from "node:url";
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router";
import { afterEach, expect, it, vi } from "vitest";
import { inferenceApi, type Registered } from "../../api/inference";
import { InferenceStatusContext } from "../../api/inferenceStatus";
import { compatible } from "./parts";
import Workbench from "./index";

afterEach(() => { cleanup(); vi.restoreAllMocks(); vi.unstubAllGlobals(); });
const entry: Registered = { name: "tea", source: "tea.tenet.safetensors", kind: "file", files: [{ label: "tea", behavior_digest: "tea", multiplier: 1 }] };
const changed = "Settings changed. Run again to update these results.";
const switchTab = (name: string) => fireEvent.click(screen.getByRole("tab", { name }));
class ObserverStub { observe() {} disconnect() {} }
function open(files: Registered[], url = "/", Observer: typeof ObserverStub = ObserverStub) {
  vi.stubGlobal("ResizeObserver", Observer);
  const info = { model: "base", enabled: true, files, revision: null, files_dir: null, skipped: [], device: "cpu" };
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ files: [{ name: entry.source, behavior_digest: "tea", ops: [{ default_strength: -2, range: [-4, 0] }] }] })));
  return render(<MemoryRouter initialEntries={[url]}>
    <InferenceStatusContext.Provider value={{ info, refresh: vi.fn() }}><Workbench /></InferenceStatusContext.Provider>
  </MemoryRouter>);
}
it("offers two ready baselines when registration is empty", async () => {
  open([]);
  expect((await screen.findByRole("button", { name: "Compare replies" }) as HTMLButtonElement).disabled).toBe(false);
  expect(screen.getAllByRole("columnheader")).toHaveLength(2);
  expect(screen.queryAllByRole("cell")).toHaveLength(0);
});
it("keeps the minimum column width in both Chat comparison tables", async () => {
  const stylesheet = document.createElement("style");
  stylesheet.textContent = readFileSync(new NodeURL("../../styles.css", import.meta.url), "utf8");
  document.head.append(stylesheet);
  try {
    open([]);
    vi.spyOn(inferenceApi, "chat").mockResolvedValue();
    fireEvent.click(await screen.findByRole("button", { name: "Compare replies" }));

    const next = within(screen.getByRole("table", { name: "Next comparison" }));
    const last = within(await screen.findByRole("table", { name: "Last comparison" }));
    const cells = [
      ...next.getAllByRole("columnheader"),
      ...last.getAllByRole("columnheader"),
      ...last.getAllByRole("cell"),
    ];
    const rootFontSize = parseFloat(getComputedStyle(document.documentElement).fontSize);
    for (const cell of cells) {
      expect(getComputedStyle(cell).minWidth).toBe(`${16 * rootFontSize}px`);
    }
  } finally {
    stylesheet.remove();
  }
});
it("requires a choice after a stale handoff, then synchronizes the exact multiplier and slider", async () => {
  open([entry], "/?file=tea.tenet.safetensors&digest=stale");
  const send = await screen.findByRole("button", { name: "Compare replies" }) as HTMLButtonElement;
  expect(send.disabled).toBe(true);
  fireEvent.change(screen.getByRole("combobox", { name: "Replacement variant" }), { target: { value: "0" } });
  fireEvent.click(screen.getByRole("button", { name: "tea ×1" }));
  const slider = await screen.findByRole("slider"), exact = screen.getByRole("spinbutton", { name: /Strength/ }) as HTMLInputElement;
  fireEvent.change(slider, { target: { value: "1.5" } }); expect(exact.value).toBe("1.5");
  fireEvent.change(exact, { target: { value: "3" } }); expect(screen.queryByRole("slider")).toBeNull();
  expect(send.disabled).toBe(false);
});
it("streams in order and keeps the submitted prompt and partial reply after Stop", async () => {
  open([entry]);
  const chat = vi.spyOn(inferenceApi, "chat").mockResolvedValueOnce().mockImplementation(async (_, emit, signal) => {
    emit({ type: "delta", key: "content", text: "Partial reply" });
    await new Promise((_, reject) => signal!.addEventListener("abort", () => reject(Error("stopped"))));
  });
  const prompt = await screen.findByRole("textbox", { name: "Prompt" });
  fireEvent.change(prompt, { target: { value: "Name a tree." } });
  fireEvent.keyDown(prompt, { key: "Enter", ctrlKey: true });
  await screen.findByText("Partial reply");
  fireEvent.click(screen.getByRole("button", { name: "Stop" }));
  await screen.findByText("Skipped");
  fireEvent.change(prompt, { target: { value: "Name a flower." } });
  expect(screen.getByText("Name a tree.")).toBeTruthy();
  await waitFor(() => expect(chat.mock.calls.map(([body]) => body.messages[0]!.role)).toEqual(["user", "system"]));
  expect(chat.mock.calls.every(([body]) => body.messages.at(-1)?.content === "Name a tree.")).toBe(true);
});

it("keeps submitted headings, replies, and the reference when variants change, grow, shrink, or move", async () => {
  open([entry]);
  vi.spyOn(inferenceApi, "chat").mockImplementation(async (body, emit) => {
    const text = body.model === "base+tea" ? "Tea reply" : body.messages[0]?.role === "system" ? "System reply" : "Stock reply";
    emit({ type: "delta", key: "content", text });
  });
  const send = await screen.findByRole<HTMLButtonElement>("button", { name: "Compare replies" });
  const next = within(screen.getByRole("table", { name: "Next comparison" }));
  const result = () => within(screen.getByRole("table", { name: "Last comparison" }));
  const labels = (table: typeof next) => table.getAllByRole("columnheader").map((h) =>
    h.getAttribute("aria-label") ?? h.textContent);
  const expectSubmitted = () => {
    expect(labels(result())).toEqual(["Base model · Reference", "System prompt", "Steering file · tea ×1"]);
    const [stock, system, tea] = result().getAllByRole("cell");
    expect(stock!.textContent).toContain("Stock reply");
    expect(system!.textContent).toContain("System reply");
    expect(tea!.textContent).toContain("Tea reply");
    expect(tea!.textContent).toContain("underlined text differs from Base model");
  };
  const remove = (label: string, index = 0) => {
    const strip = within(screen.getByRole("group", { name: "Variants" }));
    const variant = strip.getAllByRole("button", { name: label })[index]!;
    if (variant.getAttribute("aria-pressed") === "false") fireEvent.click(variant);
    fireEvent.click(screen.getByRole("button", { name: "Remove variant" }));
  };

  fireEvent.click(send);
  await waitFor(() => expect(send.disabled).toBe(false));
  expectSubmitted();
  expect(screen.queryByText(changed)).toBeNull();

  fireEvent.click(screen.getByRole("button", { name: "tea ×1" }));
  const strength = screen.getByRole("spinbutton", { name: /Strength/ });
  fireEvent.change(strength, { target: { value: "1.5" } });
  expect(screen.getByText(changed)).toBeTruthy();
  expectSubmitted();
  fireEvent.change(strength, { target: { value: "1" } });
  expect(screen.queryByText(changed)).toBeNull();

  const add = screen.getByRole("button", { name: "Add variant" });
  fireEvent.click(add);
  expect(labels(next)).toEqual(["Base model · Reference", "System prompt", "Steering file · tea ×1", "Base model"]);
  expect(screen.getByText(changed)).toBeTruthy();
  expectSubmitted();
  remove("Base model", 1);
  expect(screen.queryByText(changed)).toBeNull();
  remove("Base model");
  expect(labels(next)).toEqual(["System prompt · Reference", "Steering file · tea ×1"]);
  expect(screen.getByText(changed)).toBeTruthy();
  expectSubmitted();
  fireEvent.click(screen.getByRole("button", { name: "Add variant" }));
  expect(labels(next)).toEqual(["System prompt · Reference", "Steering file · tea ×1", "Base model"]);
  expect(screen.getByText(changed)).toBeTruthy();
  expectSubmitted();

  fireEvent.click(send);
  await waitFor(() => expect(send.disabled).toBe(false));
  expect(labels(result())).toEqual(["System prompt · Reference", "Steering file · tea ×1", "Base model"]);
  expect(result().getAllByRole("cell")[1]!.textContent).toContain("underlined text differs from System prompt");
  expect(screen.queryByText(changed)).toBeNull();
});

it("restores both tab drafts and completed results and exports the submitted grid after edits", async () => {
  open([]);
  vi.spyOn(inferenceApi, "chat").mockImplementation(async (body, emit) => {
    emit({ type: "delta", key: "content", text: `Reply to ${body.messages.at(-1)!.content}` });
  });
  const chatPrompt = () => screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Prompt" });
  const gridPrompt = () => screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Prompts, one per line" });
  const send = await screen.findByRole<HTMLButtonElement>("button", { name: "Compare replies" });
  fireEvent.change(chatPrompt(), { target: { value: "Name a tree." } });
  fireEvent.click(send);
  await waitFor(() => expect(send.disabled).toBe(false));
  fireEvent.change(chatPrompt(), { target: { value: "Name a flower." } });

  switchTab("Prompt grid");
  fireEvent.change(gridPrompt(), { target: { value: "Name a fruit.\n\nName a color." } });
  expect(screen.getByText("2 prompts × 2 variants = 4 requests")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Run grid" }));
  await screen.findByRole("button", { name: "Export JSON" });
  fireEvent.change(gridPrompt(), { target: { value: "Name a bird." } });

  switchTab("Chat");
  expect(chatPrompt().value).toBe("Name a flower.");
  expect(within(screen.getByRole("table", { name: "Last comparison" })).getAllByText("Reply to Name a tree.")).toHaveLength(2);
  fireEvent.click(screen.getByText("Advanced"));
  fireEvent.change(screen.getByRole("spinbutton", { name: "Seed" }), { target: { value: "19" } });
  fireEvent.click(screen.getByRole("button", { name: "Add variant" }));
  switchTab("Prompt grid");
  expect(gridPrompt().value).toBe("Name a bird.");
  expect(screen.getByText("1 prompt × 3 variants = 3 requests")).toBeTruthy();
  expect(screen.getByText(changed)).toBeTruthy();
  expect(within(screen.getByRole("table")).getAllByRole("columnheader")).toHaveLength(3);
  expect(screen.getAllByText("Reply to Name a fruit.")).toHaveLength(2);

  const createObjectURL = vi.fn((_blob: Blob) => "blob:grid");
  vi.stubGlobal("URL", class extends URL {
    static override createObjectURL = createObjectURL;
    static override revokeObjectURL = vi.fn();
  });
  vi.stubGlobal("crypto", webcrypto);
  const download = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});
  fireEvent.click(screen.getByRole("button", { name: "Export JSON" }));
  await waitFor(() => expect(download).toHaveBeenCalledTimes(1));
  expect((download.mock.contexts[0] as HTMLAnchorElement).download).toBe("tenet-grid.json");
  const json = JSON.parse(await createObjectURL.mock.calls[0]![0].text());
  expect(json.prompts.map((p: { text: string }) => p.text)).toEqual(["Name a fruit.", "Name a color."]);
  expect(json.decoding.seed).toBe(0);
  expect(json.variants).toHaveLength(2);
  expect(json.cells.map((c: { output: string }) => c.output)).toEqual([
    "Reply to Name a fruit.", "Reply to Name a fruit.", "Reply to Name a color.", "Reply to Name a color.",
  ]);
});

it("tracks grid progress through a tab switch and keeps completed and partial replies on Stop", async () => {
  open([]);
  let finishFirst: () => void = () => {};
  const requestDone = new Promise<void>((resolve) => { finishFirst = resolve; });
  const chat = vi.spyOn(inferenceApi, "chat").mockImplementationOnce(async (_, emit) => {
    await requestDone;
    emit({ type: "delta", key: "content", text: "Completed reply" });
  }).mockImplementation(async (_, emit, signal) => {
    emit({ type: "delta", key: "content", text: "Partial grid reply" });
    await new Promise<void>((resolve) => signal!.addEventListener("abort", () => resolve(), { once: true }));
  });
  await screen.findByRole("tab", { name: "Prompt grid" });
  switchTab("Prompt grid");
  fireEvent.change(screen.getByRole("textbox", { name: "Prompts, one per line" }), { target: { value: "Name a tree.\nName a flower." } });
  fireEvent.click(screen.getByRole("button", { name: "Run grid" }));
  expect(screen.getByText("0 of 4 requests processed").getAttribute("role")).toBe("status");
  switchTab("Chat");
  expect(screen.getByRole<HTMLButtonElement>("button", { name: "Compare replies" }).disabled).toBe(true);
  await act(async () => finishFirst());
  switchTab("Prompt grid");
  expect(screen.getByText("1 of 4 requests processed").getAttribute("role")).toBe("status");

  fireEvent.click(screen.getByRole("button", { name: "Stop" }));
  await screen.findByText("stopped");
  expect(screen.getByText("1 of 4 requests processed · 1 stopped")).toBeTruthy();
  expect(screen.getByText("Completed reply")).toBeTruthy();
  expect(screen.getByText("Partial grid reply")).toBeTruthy();
  expect(screen.getAllByText("Skipped")).toHaveLength(2);
  expect(screen.getByRole("button", { name: "Export JSON" })).toBeTruthy();
  expect(chat).toHaveBeenCalledTimes(2);
});

it("counts a failed request as processed and reports the failure during and after the grid run", async () => {
  open([]);
  let finishSecond: () => void = () => {};
  const requestDone = new Promise<void>((resolve) => { finishSecond = resolve; });
  vi.spyOn(inferenceApi, "chat").mockRejectedValueOnce(new Error("Request failed")).mockImplementationOnce(async (_, emit) => {
    await requestDone;
    emit({ type: "delta", key: "content", text: "Oak" });
  });
  switchTab("Prompt grid");
  fireEvent.change(screen.getByRole("textbox", { name: "Prompts, one per line" }), { target: { value: "Name a tree." } });
  fireEvent.click(screen.getByRole("button", { name: "Run grid" }));

  const progress = await screen.findByText("1 of 2 requests processed · 1 failed");
  expect(progress.getAttribute("role")).toBe("status");
  expect(screen.getByText("Request failed")).toBeTruthy();
  await act(async () => finishSecond());
  expect(progress.textContent).toBe("2 of 2 requests processed · 1 failed");
  expect(screen.getByText("Oak")).toBeTruthy();
});

it("describes a deletion-only chat difference without an underline caption", async () => {
  open([]);
  vi.spyOn(inferenceApi, "chat").mockImplementationOnce(async (_, emit) => {
    emit({ type: "delta", key: "content", text: "The cat sleeps." });
  }).mockImplementationOnce(async (_, emit) => {
    emit({ type: "delta", key: "content", text: "The cat sleeps" });
  });
  fireEvent.click(await screen.findByRole("button", { name: "Compare replies" }));

  const caption = await screen.findByText(/Differs from Base model/);
  expect(caption.textContent).not.toContain("underlined");
  expect(caption.closest("td")?.querySelector("ins")).toBeNull();
});

it("counts expanded profile members and rejects overlapping digests", () => {
  const profile = { ...entry, files: ["a", "b", "c", "d"].map((d) => ({ ...entry.files[0]!, behavior_digest: d })) };
  expect(compatible(profile, [])).toBe(true);
  expect(compatible(entry, [profile])).toBe(false);
  expect(compatible(entry, [entry])).toBe(false);
});

it("puts Compare replies before the variant chips and edits a file and profile in one panel", async () => {
  const json = { ...entry, name: "json-format" };
  const persona: Registered = { ...entry, name: "persona", kind: "profile", files: [{ ...entry.files[0]!, behavior_digest: "persona" }] };
  open([json, persona]);

  const compare = await screen.findByRole("button", { name: "Compare replies" });
  const strip = screen.getByRole("group", { name: "Variants" });
  expect(compare.classList.contains("primary")).toBe(true);
  expect(compare.compareDocumentPosition(strip) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  const chips = within(strip);
  const table = within(screen.getByRole("table", { name: "Next comparison" }));
  expect(table.getByRole("columnheader", { name: "Base model · Reference" })).toBeTruthy();
  expect(table.getByRole("columnheader", { name: "System prompt" })).toBeTruthy();
  expect(table.getByRole("columnheader", { name: "Steering file · json-format ×1" })).toBeTruthy();
  fireEvent.focus(table.getByRole("button", { name: "About base model" }));
  expect(screen.getByText("Same model with no steering files.")).toBeTruthy();
  fireEvent.focus(table.getByRole("button", { name: "About system prompt" }));
  expect(screen.getByText("Same model with an instruction.")).toBeTruthy();

  fireEvent.click(chips.getByRole("button", { name: "json-format ×1" }));
  const editor = within(screen.getByRole("region", { name: "Edit steering" }));
  fireEvent.click(editor.getByRole("button", { name: "Add steering file" }));
  expect(editor.getAllByRole("spinbutton", { name: "Strength" })).toHaveLength(2);
  expect(editor.getByRole("group", { name: "persona" })).toBeTruthy();
  expect(chips.getByText("json-format ×1")).toBeTruthy();
  expect(chips.getByText("persona ×1")).toBeTruthy();
  fireEvent.focus(editor.getByRole("button", { name: "About strength" }));
  expect(editor.getByText("Strength scales how strongly a file changes replies. 1× uses the strength saved in the file.")).toBeTruthy();

  fireEvent.click(chips.getByRole("button", { name: "System prompt" }));
  expect(screen.queryByRole("region", { name: "Edit steering" })).toBeNull();
  expect(screen.getByRole("region", { name: "Edit system prompt" })).toBeTruthy();
});

it("clears strength validation when switching directly between steering variants", async () => {
  const user = userEvent.setup();
  const other: Registered = { ...entry, name: "mint", files: [{ ...entry.files[0]!, behavior_digest: "mint" }] };
  open([entry, other]);
  await user.click(await screen.findByRole("button", { name: "Add variant" }));

  const strength = () => screen.getByRole<HTMLInputElement>("spinbutton", { name: "Strength" });
  await user.clear(strength());
  await user.tab();
  expect(strength().getAttribute("aria-invalid")).toBe("true");

  await user.click(screen.getByRole("button", { name: "tea ×1" }));
  expect(strength().value).toBe("1");
  expect(strength().getAttribute("aria-invalid")).toBeNull();
  expect(within(screen.getByRole("region", { name: "Edit steering" })).queryByRole("alert")).toBeNull();
});

it.each(["Base model", "tea ×1"])("returns focus to the nearest chip when removing %s with the keyboard", async (name) => {
  const user = userEvent.setup();
  open([entry]);
  const variants = within(await screen.findByRole("group", { name: "Variants" }));
  variants.getByRole("button", { name }).focus();
  await user.keyboard("{Enter}");

  screen.getByRole("button", { name: "Remove variant" }).focus();
  await user.keyboard("{Enter}");
  expect(variants.queryByRole("button", { name })).toBeNull();
  expect(document.activeElement).toBe(variants.getByRole("button", { name: "System prompt" }));
});

it("reveals an added column in the keyboard-scrollable comparison region", async () => {
  let resize = () => {};
  vi.spyOn(HTMLElement.prototype, "clientWidth", "get").mockReturnValue(784);
  vi.spyOn(HTMLElement.prototype, "scrollWidth", "get").mockImplementation(function (this: HTMLElement) {
    return this.querySelectorAll("th").length * 256;
  });
  class Observer extends ObserverStub {
    constructor(callback?: () => void) {
      super();
      if (callback) resize = callback;
    }
  }
  open([entry], "/", Observer);
  const scroller = screen.getByRole("region", { name: "Next comparison" });
  const rect = (left: number, width: number) => new DOMRect(left, 0, width, 40);
  vi.spyOn(scroller, "getBoundingClientRect").mockImplementation(() => rect(0, scroller.clientWidth));
  scroller.querySelector("th")!.style.position = "sticky";
  vi.spyOn(HTMLTableCellElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLTableCellElement) {
    return rect(this.cellIndex === 0 ? 0 : this.cellIndex * 256 - scroller.scrollLeft, 256);
  });

  expect(screen.queryByText("Scroll to see all variants")).toBeNull();
  fireEvent.click(await screen.findByRole("button", { name: "Add variant" }));
  act(() => resize());
  expect(scroller.scrollLeft).toBe(240);
  expect(scroller.tabIndex).toBe(0);
  expect(screen.getByText("Scroll to see all variants").id).toBe(scroller.getAttribute("aria-describedby"));
  fireEvent.change(screen.getByRole("combobox", { name: "Show comparison in Next comparison" }), { target: { value: "1" } });
  expect(scroller.scrollLeft).toBe(0);
});
