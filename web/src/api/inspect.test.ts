import { describe, expect, it } from "vitest";
import { createClient } from "./client";
import { inspectApi, parseInspectEnvelope } from "./inspect";

const series = { values: [{}], nulls: { random_direction: { values: [{}] } } };
const run = { source: "b".repeat(64), layers: [0], alignment: [0],
  metrics: { metrics: Object.fromEntries(["auroc", "probe_accuracy", "probe_cosine", "norm", "relative_norm", "median_residual_norm", "layer_cosine", "reference_cosine"].map((k) => [k, [0]])) },
  causal: series, lens: series, histogram: series };
const data = { schema_version: 1, layers: [0], runs: [run], overlays: [] };

describe("inspect result parsing", () => {
  it("unwraps envelopes and rejects failures and unknown shapes", () => {
    expect(parseInspectEnvelope({ ok: true, data }).runs).toHaveLength(1);
    expect(() => parseInspectEnvelope({ ok: false, error: { code: "unavailable", message: "model is unavailable" } })).toThrow(/unavailable: model is unavailable/);
    expect(() => parseInspectEnvelope({ ok: true, data: { schema_version: 2 } })).toThrow(/schema_version 1/);
    expect(() => parseInspectEnvelope({ ok: true, data: { schema_version: 1, layers: [], runs: [{}], overlays: [] } })).toThrow(/missing/);
    expect(() => parseInspectEnvelope({ ok: true, data: { schema_version: 1, layers: [], runs: [] } })).toThrow(/no runs/);
    expect(() => parseInspectEnvelope("text")).toThrow(/envelope/);
  });

  it.each(["auroc", "probe_accuracy", "probe_cosine", "norm", "relative_norm", "median_residual_norm", "layer_cosine", "reference_cosine"])("rejects missing or misaligned metric %s", (key) => {
    for (const invalid of [undefined, {}, [], [0, 1]]) {
      const metrics = { metrics: { ...run.metrics.metrics, [key]: invalid } };
      expect(() => parseInspectEnvelope({ ok: true, data: { ...data, runs: [{ ...run, metrics }] } })).toThrow(`metrics.${key}`);
    }
  });
  it.each(["causal", "lens", "histogram"])("rejects missing or misaligned %s values and nulls", (key) => {
    for (const invalid of [undefined, {}, [], [0, 1]]) {
      for (const value of [{ ...series, values: invalid }, { ...series, nulls: { random_direction: { values: invalid } } }])
        expect(() => parseInspectEnvelope({ ok: true, data: { ...data, runs: [{ ...run, [key]: value }] } })).toThrow(key);
    }
  });
  it("checks union-layer alignment and overlays", () => {
    for (const alignment of [undefined, {}, [], [0, 1], [2], [-1], [0.5]])
      expect(() => parseInspectEnvelope({ ok: true, data: { ...data, runs: [{ ...run, alignment }] } })).toThrow("alignment");
    for (const overlays of [undefined, {}, null])
      expect(() => parseInspectEnvelope({ ok: true, data: { ...data, overlays } })).toThrow("overlays");
    expect(parseInspectEnvelope({ ok: true, data: { ...data, layers: [0, 1], runs: [{ ...run, alignment: [0, null] }] } }).runs[0]?.histogram.values).toHaveLength(1);
  });

  it("reads workspace listings through the authenticated client", async () => {
    const seen: string[] = [];
    const client = createClient({ token: () => null, fetch: async (input) => {
      seen.push(String(input));
      return new Response(JSON.stringify({ files: [{ name: "a.tenet.safetensors" }], models: [], concepts: [] }));
    } });
    const ws = inspectApi(client);
    expect((await ws.files())[0]?.name).toBe("a.tenet.safetensors");
    await ws.models();
    await ws.file("a b.tenet.safetensors");
    expect(seen).toEqual(["/api/files", "/api/models", "/api/files/a%20b.tenet.safetensors"]);
  });
});
