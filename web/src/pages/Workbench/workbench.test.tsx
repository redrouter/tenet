import { renderToStaticMarkup as html } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { chunkEvents, inferenceApi, type InferenceInfo, type TenetReport } from "../../api/inference";
import { columnsReducer, initialColumns, type ColumnsState } from "./columns";
import { diffNote, tokenDiff, tokens } from "./diff";
import { DEFAULT_SETTINGS, STRONG_SYSTEM_PROMPT, chatRequest, curlCommand, modelName, pyFloat, serveArgv } from "./grammar";
import { exportGrid, sha256 } from "./grid";
import { runCells } from "./PromptGrid";
import { AppliedStack, SettingsBar, VariantEditor } from "./parts";

const report: TenetReport = {
  files: [{ file: "style", name: "style", multiplier: 0.5, behavior_digest: `sha256:${"ab".repeat(32)}`,
    ops: [{ id: "push", kind: "add", site: "resid_post", layers: [1], unit: "abs", effective_strength: 0.5 }] }],
  clamps: [{ file: 0, op: "push", requested: 3, effective: 2, range: [0, 2] }],
  forced_strengths: [], downgrades: [], conflicts: [], seed: 7,
};

describe("model-name grammar", () => {
  it("renders strengths as Python's repr, like tenet.serve.naming.render", () => {
    expect([0.8, 2, 0, -0.5, -0, 1e-20, 1e20, 1.5e-5, 1e16, 123.25].map(pyFloat))
      .toEqual(["0.8", "2.0", "0.0", "-0.5", "-0.0", "1e-20", "1e20", "1.5e-05", "1e16", "123.25"]);
    expect(() => pyFloat(NaN)).toThrow();
  });

  it("builds base+name@strength names and refuses bad ones", () => {
    expect(modelName("qwen3.5-4b", { kind: "stock" })).toBe("qwen3.5-4b");
    expect(modelName("qwen3.5-4b", { kind: "steered", stack: [{ file: "refusal-off", strength: 0.8 }, { file: "pirate", strength: 1 }] }))
      .toBe("qwen3.5-4b+refusal-off@0.8+pirate");
    expect(() => modelName("b", { kind: "steered", stack: [{ file: "../a", strength: 1 }] })).toThrow();
    const five = Array.from({ length: 5 }, (_, i) => ({ file: `f${i}`, strength: 1 }));
    expect(() => modelName("b", { kind: "steered", stack: five })).toThrow();
  });

  it("holds decoding fixed and adds the system prompt only to the baseline", () => {
    const stock = chatRequest("b", { kind: "stock" }, DEFAULT_SETTINGS, "Hi");
    const system = chatRequest("b", { kind: "system", prompt: STRONG_SYSTEM_PROMPT }, DEFAULT_SETTINGS, "Hi");
    expect(stock).toMatchObject({ model: "b", temperature: 0, seed: 0, max_tokens: 256, thinking: false, stream: true });
    expect(stock.messages).toEqual([{ role: "user", content: "Hi" }]);
    expect(system.messages[0]).toEqual({ role: "system", content: STRONG_SYSTEM_PROMPT });
    const curl = curlCommand("http://127.0.0.1:8000", stock, true);
    expect(curl).toContain("curl -sN http://127.0.0.1:8000/v1/chat/completions -H");
    expect(curl).toContain('"Authorization: Bearer $TENET_TOKEN"');
    expect(curlCommand("http://h", stock, false)).not.toContain("Authorization");
  });
});

describe("token diff", () => {
  it("marks only candidate tokens outside the common subsequence", () => {
    expect(tokens("Hi, there  you")).toEqual(["Hi", ",", " ", "there", "  ", "you"]);
    const pieces = tokenDiff("The cat sat on the mat.", "The dog sat on a mat.");
    expect(pieces.filter((p) => p.changed).map((p) => p.text)).toEqual(["dog", "a"]);
    expect(pieces.map((p) => p.text).join("")).toBe("The dog sat on a mat.");
    expect(tokenDiff("same", "same")).toEqual([{ text: "same", changed: false }]);
    expect(tokenDiff("a", "")).toEqual([]);
  });
  it.each([
    ["The capital is Paris.", "The capital is Paris"],
    ["The capital is Paris.", "The capital"],
    ["a", ""],
  ])("reports a difference when candidate tokens are deleted: %j → %j", (reference, candidate) => {
    const pieces = tokenDiff(reference, candidate);
    expect(pieces.every((p) => !p.changed)).toBe(true);
    expect(diffNote(reference, candidate, pieces)).toBe("Differs from column 1");
  });
  it("does not point to underlined text for an added blank line", () => {
    const reference = "One\nTwo";
    const candidate = "One\n\nTwo";
    expect(diffNote(reference, candidate, tokenDiff(reference, candidate), "Base model")).toBe("Differs from Base model");
  });
  it("recognizes two empty replies as identical", () => {
    expect(diffNote("", "", [])).toBe("identical to column 1");
  });
  it("says identical instead of pointing at highlights when nothing differs", () => {
    const reference = "The capital is Paris.";
    expect(diffNote(reference, reference, tokenDiff(reference, reference))).toBe("identical to column 1");
    const candidate = reference.toUpperCase();
    expect(diffNote(reference, candidate, tokenDiff(reference, candidate))).toBe("underlined text differs from column 1");
  });
});

describe("column state", () => {
  it("keeps two to four columns and always one system-prompt baseline", () => {
    let s: ColumnsState = initialColumns("style");
    expect(s.columns.map((c) => c.variant.kind)).toEqual(["stock", "system", "steered"]);
    s = columnsReducer(s, { type: "add", variant: { kind: "stock" } });
    expect(columnsReducer(s, { type: "add", variant: { kind: "stock" } })).toBe(s);
    expect(columnsReducer(s, { type: "remove", id: 1 })).toBe(s);
    expect(columnsReducer(s, { type: "variant", id: 1, variant: { kind: "stock" } })).toBe(s);
    s = columnsReducer(columnsReducer(s, { type: "remove", id: 3 }), { type: "remove", id: 2 });
    expect(s.columns.length).toBe(2);
    expect(columnsReducer(s, { type: "remove", id: 0 })).toBe(s);
  });

  it("accumulates a stream into one column", () => {
    let s = columnsReducer(initialColumns("style"), { type: "start", id: 2 });
    for (const event of [{ type: "report", report } as const, { type: "delta", key: "reasoning_content", text: "hmm" } as const,
      { type: "delta", key: "content", text: "Hel" } as const, { type: "delta", key: "content", text: "lo" } as const,
      { type: "finish", reason: "stop" } as const]) s = columnsReducer(s, { type: "event", id: 2, event });
    s = columnsReducer(s, { type: "done", id: 2, elapsedMs: 1234 });
    expect(s.columns[2]!.output).toMatchObject({ status: "done", content: "Hello", reasoning: "hmm", finish: "stop", elapsedMs: 1234, report });
    expect(s.columns[0]!.output.status).toBe("idle");
  });
});

describe("chat stream and disclosure", () => {
  it("parses server chunks and raises mid-stream errors", () => {
    expect(chunkEvents(JSON.stringify({ tenet: report, choices: [{ delta: { content: "a" }, finish_reason: null }] })))
      .toEqual([{ type: "report", report }, { type: "delta", key: "content", text: "a" }]);
    expect(chunkEvents("[DONE]")).toEqual([]);
    expect(() => chunkEvents(JSON.stringify({ error: { code: "generation_failed", message: "x" } }))).toThrow("generation_failed");
  });

  it("shows files, digests, effective strengths and clamps", () => {
    const out = html(<AppliedStack report={report} />);
    for (const s of ["style", `<code>sha256:${"ab".repeat(32)}</code>`, "push=0.5", "requested 3, applied 2", "seed 7"]) expect(out).toContain(s);
    expect(html(<AppliedStack report={{ ...report, files: [], clamps: [] }} />)).toContain("No steering applied");
  });

});

describe("grid export", () => {
  it("hashes prompts and outputs and withholds text from external sets", async () => {
    expect(await sha256("abc")).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    const cell = { variant: 0, content: "ok", report, usage: null, finish: "stop", elapsedMs: 10.4, error: null, stopped: false };
    const data = await exportGrid({ base: "b", revision: null, settings: DEFAULT_SETTINGS, created: "t",
      prompts: [{ text: "abc", source: "typed" }, { text: "abc", source: "external" }],
      models: ["b"], systems: [null], cells: [{ ...cell, prompt: 0 }, { ...cell, prompt: 1 }] });
    expect(data.prompts[0]).toEqual({ sha256: await sha256("abc"), source: "typed", text: "abc" });
    expect(data.prompts[1]).toEqual({ sha256: await sha256("abc"), source: "external" });
    expect(data.cells[0]).toMatchObject({ output: "ok", output_sha256: await sha256("ok"), elapsed_ms: 10 });
    expect(data.cells[1]).not.toHaveProperty("output");
    expect(data.cells[0]!.applied?.files[0]).toEqual({ file: "style", behavior_digest: `sha256:${"ab".repeat(32)}`, effective_strengths: [0.5] });
  });
});


describe("review regressions", () => {
  it("keeps the standalone server on the current device", () => {
    expect(serveArgv("b", "/files", "cpu")).toEqual(["serve", "--model", "b", "--files", "/files", "--device", "cpu"]);
  });
  it("disables settings and variant controls during generation", () => {
    const settings = html(<SettingsBar disabled settings={DEFAULT_SETTINGS} onChange={() => {}} />);
    const variant = html(<VariantEditor disabled variant={{ kind: "stock" }} info={{ files: [] } as unknown as InferenceInfo} onChange={() => {}} />);
    for (const markup of [settings, variant]) {
      const controls = markup.match(/<(?:select|textarea|input|button)\b[^>]*>/g) ?? [];
      expect(controls.length).toBeGreaterThan(0);
      for (const control of controls) expect(control).toContain('disabled=""');
    }
  });
  it("cancels the active grid cell, records stopped and skips queued cells", async () => {
    const control = new AbortController();
    const chat = vi.spyOn(inferenceApi, "chat").mockImplementation(async (_, onEvent, signal) => {
      expect(signal).toBe(control.signal);
      onEvent({ type: "delta", key: "content", text: "partial" });
      control.abort();
      throw new DOMException("Aborted", "AbortError");
    });
    const onCell = vi.fn();
    try {
      await runCells("b", [{ text: "Name a fruit.", source: "typed" }], [{ kind: "stock" }, { kind: "stock" }], DEFAULT_SETTINGS, onCell, control.signal);
      expect(chat).toHaveBeenCalledTimes(1);
      expect(onCell).toHaveBeenCalledWith(expect.objectContaining({ content: "partial", error: "stopped", variant: 0 }));
    } finally { chat.mockRestore(); }
  });
});
