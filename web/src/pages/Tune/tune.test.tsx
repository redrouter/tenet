import { renderToStaticMarkup as html } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ConceptDoc } from "../../api/workspace";
import type { Calibration, TunedManifest } from "../../api/tune";
import { SimilarityView } from "./TunePage";
import { SweepDetails, SweepView } from "./SweepView";
import {
  PROXY,
  curvesByMetric,
  layerEdits,
  layerScales,
  scoreUnits,
  similaritySeries,
  sweepArgv,
  sweepProblem,
  sweepSeries,
  tunedName,
  type SweepForm,
} from "./tune";

// Synthetic test values only; not a recorded run.
const curve = (metric: string, ys: number[], op = "a") => ({
  metric,
  suite_digest: "sha256:" + "0".repeat(64),
  monotone: "inc" as const,
  op,
  points: ys.map((y, i) => [i * 0.5, y, y - 0.01, y + 0.01] as [number, number, number, number]),
});
const cal: Calibration = {
  curves: [
    curve(PROXY, [0, -0.1, -0.2]),
    curve(PROXY, [0, -0.1, -0.2], "b"),
    curve("first_64_token_kl", [0, 0.02, 0.09]),
  ],
  operating_points: { default: 0.5, max_safe: 0.5 },
  cliffs: [
    { metric: "first_64_token_kl", s_threshold: 1, op: "a" },
    { metric: "first_64_token_kl", s_threshold: 1, op: "b" },
  ],
  "x-unreached": ["conservative"],
  "x-validated-range": [0, 0.5],
  "x-budgets": { first_64_token_kl: 0.05 },
  "x-status": "proxy-only",
  "x-measurement": { prompt_sha256: "ab".repeat(32), n: 4, max_new_tokens: 64, behavior_digest: "sha256:x" },
};

describe("strength sweep", () => {
  const form: SweepForm = {
    neutral: "neutral.json", apply: "default", longPrompts: "4", longLimit: "512", longBudget: "0",
    file: "a.tenet.safetensors",
    model: "qwen3-0.6b",
    prompts: "p.json",
    doses: "0, 0.5 1",
    tokenIds: "7 9",
    defaultTarget: "-0.1",
    conservativeTarget: "-0.05",
    direction: "dec",
    klBudget: "0.05",
    lengthBudget: "0.1",
    degenerateBudget: "0.1",
    device: "auto",
    out: "o.tenet.safetensors",
  };
  it("builds the exact tune sweep line and checks the form", () => {
    const concept = { name: "fixture", origin: "workspace", track: "refusal", intent: "suppress", effective_scorer: "first_token_mass" } as ConceptDoc;
    expect(sweepArgv(form, "w/files/a.tenet.safetensors", "w/files/o.tenet.safetensors", concept, "w")).toEqual([
      "tune",
      "sweep",
      "w/files/a.tenet.safetensors",
      "--output",
      "w/files/o.tenet.safetensors",
      "--model",
      "qwen3-0.6b",
      "--concept",
      "w/concepts/fixture.json",
      "--prompts",
      "p.json",
      "--doses",
      "0",
      "0.5",
      "1",
      "--refusal-opening-token-ids",
      "7",
      "9",
      "--default-target",
      "-0.1",
      "--conservative-target",
      "-0.05",
      "--kl-budget",
      "0.05",
      "--length-budget",
      "0.1",
      "--degenerate-budget",
      "0.1", "--behavior-direction", "dec", "--json",
    ]);
    expect(sweepProblem(form, concept)).toBeNull();
    expect(sweepProblem({ ...form, tokenIds: "x" }, concept)).toMatchObject({ field: "tokenIds", message: expect.stringMatching(/token ids/) });
    expect(sweepProblem({ ...form, klBudget: "" }, concept)).toMatchObject({ field: "klBudget" });
  });

  it.each([
    ["json_parses", "share (0–1)", 0, 1],
    ["uppercase_ratio", "share (0–1)", 0, 1],
    ["language_is:zh", "share (0–1)", 0, 1],
    ["length_ratio", "× base length", 0, undefined],
    ["first_token_mass", "probability change (−1 to 1)", -1, 1],
    ["direction_projection", "projection units", undefined, undefined],
  ])("shows and validates the units for %s", (effective_scorer, unit, min, max) => {
    const concept = { track: "behavior", intent: "induce", effective_scorer } as ConceptDoc;
    const settings = { ...form, direction: "inc" as const, defaultTarget: String(max ?? 2), conservativeTarget: "0" };
    const score = scoreUnits(effective_scorer);
    expect([score.unit, score.min, score.max]).toEqual([unit, min, max]);
    expect(sweepProblem(settings, concept)).toBeNull();
    if (min !== undefined)
      expect(sweepProblem({ ...settings, defaultTarget: String(min - 0.1) }, concept)?.field).toBe("defaultTarget");
    if (max !== undefined)
      expect(sweepProblem({ ...settings, defaultTarget: String(max + 0.1) }, concept)?.field).toBe("defaultTarget");
    expect(sweepProblem({ ...settings, longLimit: "64" }, concept)?.field).toBe("longLimit");
  });

  it("dedupes per-op curves and marks operating points and the cliff on measured strengths", () => {
    expect(curvesByMetric(cal).size).toBe(2);
    const proxy = sweepSeries(cal, [PROXY]);
    expect(proxy.map((s) => s.id)).toEqual([PROXY, `${PROXY}-default`, `${PROXY}-max_safe`]);
    expect(proxy[0]!.band?.map((b) => b.x)).toEqual([0, 0.5, 1]);
    expect(proxy[0]!.band?.[0]).toEqual({ x: 0, lo: -0.01, hi: 0.01 });
    expect(proxy[1]!.points).toEqual([{ x: 0.5, y: -0.1 }]);
    const drift = sweepSeries(cal, ["first_64_token_kl"]);
    expect(drift.filter((s) => s.id.endsWith("cliff")).map((s) => s.points)).toEqual([[{ x: 1, y: 0.09 }]]);
  });

  it("renders proxy and measurement labels, with solver values in run details", () => {
    const out = html(<SweepView cal={cal} />);
    for (const s of [
      "Behavior proxy",
      "Tool, capability and judged behavior checks unmeasured",
      "Applied strength</dt><dd class=\"stat-value\">Unmeasured",
      "Tested range</dt><dd class=\"stat-value\">0 – 1",
      "Validated range</dt><dd class=\"stat-value\">0 – 0.5",
      "budget 0.05",
      "behavior prompts sha256 abababababab",
    ])
      expect(out).toContain(s);
    expect(html(<SweepView cal={{}} />)).toContain("records no curves");
    expect(out).not.toContain("proxy-only");
    expect(html(<SweepDetails cal={cal} />)).toContain("proxy-only");
  });

  it("uses the recorded applied point and distinguishes a missing range from no validated strengths", () => {
    const stored = {
      ...cal,
      "x-targets": { default: 0.9, conservative: 0.6 },
      "x-applied": { point: "conservative", strength: 0.5 },
    };
    const out = html(<SweepView cal={stored} retained={{ default: 0.5 }} />);
    expect(out).toContain('Applied strength</dt><dd class="stat-value">0.5');
    expect(out).toContain('Target</dt><dd class="stat-value">0.6');
    expect(out).not.toContain("Default target");
    expect(html(<SweepView cal={{}} />)).toContain('Validated range</dt><dd class="stat-value">Unmeasured');
    expect(html(<SweepView cal={{ ...cal, "x-validated-range": null }} />))
      .toContain('Validated range</dt><dd class="stat-value">None validated');
  });
});

describe("per-layer strengths", () => {
  const m = {
    ops: [{ id: "a", kind: "ablate", site: "resid_pre", layers: [3, 4], strength: { default: 1 } }],
  } as unknown as TunedManifest;
  it("reads current scales, defaulting to 1", () => {
    expect(layerScales(m)).toEqual([
      { layer: 3, scale: 1 },
      { layer: 4, scale: 1 },
    ]);
    const edited = {
      ...m,
      ops: [],
      "x-tune-original-ops": [{ layers: [4, 3] }],
      "x-tune-layer-scales": { "3": 0.5, "4": 1 },
    } as unknown as TunedManifest;
    expect(layerScales(edited)).toEqual([
      { layer: 3, scale: 0.5 },
      { layer: 4, scale: 1 },
    ]);
  });
  it("passes only changed layers and rejects bad values", () => {
    const cur = layerScales(m);
    expect(layerEdits(cur, { 3: "0.25", 4: "1" })).toEqual(["3=0.25"]);
    expect(layerEdits(cur, { 3: "" })).toEqual([]);
    expect(layerEdits(cur, { 3: "-1" })).toBeNull();
    expect(tunedName("x.tenet.safetensors", "layers")).toBe("x-layers.tenet.safetensors");
  });
});

describe("direction similarity", () => {
  it("identifies unequal ranks even when the sole cosine is one", () => {
    const out = html(
      <SimilarityView
        r={{
          a: "a",
          b: "b",
          interpretation: "",
          layers: [
            {
              site: "resid_pre",
              layer: 1,
              role: "read",
              comparable: true,
              principal_angle_cosines: [1],
              rank_a: 1,
              rank_b: 4,
            },
          ],
        }}
      />,
    );
    expect(out).toContain("containment is not equality");
    expect(out).toContain("resid_pre read L1: rank 1 vs 4");
    expect(out).toContain("largest cosine (L1: rank 1 vs 4)");
  });
  it("draws largest and smallest cosines with gaps where layers are not comparable", () => {
    const series = similaritySeries({
      a: "sha256:a",
      b: "sha256:b",
      interpretation: "",
      layers: [
        {
          site: "resid_pre",
          layer: 1,
          role: "read",
          comparable: true,
          principal_angle_cosines: [0.9, 0.2],
          rank_a: 2,
          rank_b: 2,
        },
        { site: "resid_pre", layer: 2, role: "read", comparable: false },
      ],
    });
    expect(series.map((s) => s.points)).toEqual([
      [
        { x: 1, y: 0.9 },
        { x: 2, y: null },
      ],
      [
        { x: 1, y: 0.2 },
        { x: 2, y: null },
      ],
    ]);
  });
});
