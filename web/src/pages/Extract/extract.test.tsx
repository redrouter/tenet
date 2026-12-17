import { renderToStaticMarkup as html } from "react-dom/server";
import { MemoryRouter } from "react-router";
import { describe, expect, it, vi } from "vitest";
import type { FileDetail, Manifest, MethodInfo } from "../../api/workspace";
import { asEnvelope } from "../../api/workspace";
import * as jobs from "../../jobs/JobsProvider";
import { PAGES } from "../routes";
import { FileDetailView } from "./FileSummary";
import { ExtractPage } from "./ExtractPage";
import * as loader from "../Concept/useLoad";
import { RecoverReport } from "./RecoverTab";
import {
  paramText, checkParam, defaultOut, extractArgv, formatLayers, methodBlocker, provenanceOf, recoverArgv,
  summarizeOps, validLayers, validOut,
} from "./extract";

// Captured from `tenet extract --list --json` (static catalog, no model).
const method: MethodInfo = {
  "name": "diff_means",
  "operation": "ablate",
  "source": "Arditi et al. 2024, arXiv:2406.11717",
  "intents": [
    "suppress"
  ],
  "positions": [
    "last"
  ],
  "defaults": {
    "direction_layer": 0.6
  },
  "parameters": {
    "direction_layer": {
      "kind": "float",
      "low": 0.3,
      "high": 0.9,
      "choices": [],
      "log": false
    }
  }
};

// Fixture values are illustrative stand-ins, not a recorded run.
const manifest: Manifest = {
  name: "verbosity", description: "Verbosity (diff_means)", conventions: { layer_index: "zero_based_block" },
  binding: { architecture: "Qwen3ForCausalLM", model_family: "qwen3", source: { hf_repo: "Qwen/Qwen3-0.6B", revision: "c1899de289a04d12100db370d81485cdf75e47ca" } },
  ops: [
    { id: "dir", kind: "ablate", site: "resid_post", layers: [3, 4, 5, 9], rank: 1, strength: { unit: "fraction", default: 1, min: 0, max: 1 } },
    { id: "push", kind: "add", site: "resid_post", layers: [7], strength: { default: 0.5 } },
  ],
  provenance: {
    method: { name: "diff_means", extraction_site: "resid_post", token_positions: "last" },
    datasets: [{ role: "positive", name: "verbosity:positive", n: 40, license: "CC0-1.0" }, { role: "negative", name: "verbosity:negative", n: 40 }],
    seed: 0, reproduce: { command: "tenet extract --concept verbosity" },
  },
};

describe("extract transforms", () => {
  it("passes concept names and bare outputs with an explicit configured workspace", () => {
    const workspace = "/srv/app workspace";
    for (const concept of ["uppercase", "tea"]) {
      const argv = extractArgv({ concept, workspace, method: "diff_means", model: "qwen3-0.6b", out: "tea.tenet.safetensors", seed: 0, layers: "", positions: "", params: {} });
      expect(argv.slice(0, 3)).toEqual(["extract", "--concept", concept]);
      expect(argv).toContain("tea.tenet.safetensors");
      expect(argv.slice(-2)).toEqual(["--workspace", workspace]);
    }
    expect(recoverArgv({ workspace, base: "/b", edited: "/e", out: "r.tenet.safetensors", rank: "", maxRank: "8", tolerance: "1e-5", hfRepo: "", revision: "" }).slice(-4)).toEqual(["--out", "r.tenet.safetensors", "--workspace", workspace]);
    expect(defaultOut("tea", "diff_means")).toBe("tea-diff-means.tenet.safetensors");
  });

  it("builds the extract line with only changed parameters", () => {
    const argv = extractArgv({ concept: "uppercase", method: "diff_means", model: "qwen3-0.6b", out: "workspace/files/x.tenet.safetensors", seed: 3, layers: "4, 5", positions: "", params: { direction_layer: "0.6" } }, method.defaults);
    expect(argv).toEqual(["extract", "--concept", "uppercase", "--method", "diff_means", "--model", "qwen3-0.6b", "--out", "workspace/files/x.tenet.safetensors", "--seed", "3", "--layers", "4,5"]);
    expect(extractArgv({ concept: "c", method: "m", model: "q", out: "o", seed: 0, layers: "", positions: "response_mean", params: {} }).slice(-2)).toEqual(["--positions", "response_mean"]);
  });

  it("checks parameters against the declared space", () => {
    const p = method.parameters.direction_layer!;
    expect([checkParam(p, "0.5"), checkParam(p, "3"), checkParam(p, "x"), checkParam(p, "")]).toEqual([null, "outside 0.3..0.9", "not a number", "not a number"]);
    const int = { kind: "int" as const, low: 1, high: 2000, choices: [], log: false };
    for (const text of ["2.5", "3.0", "1e3"]) expect(checkParam(int, text)).toBe("not an integer");
    expect(checkParam(int, "3")).toBeNull();
    const categorical = { ...int, kind: "categorical" as const, choices: [true, false, null, "raw"] };
    for (const value of categorical.choices) expect(checkParam(categorical, paramText(value))).toBeNull();
    expect(categorical.choices.map(paramText)).toEqual(["True", "False", "None", "raw"]);
    expect(checkParam(categorical, "true")).toBe("not one of the choices");
    const form = { concept: "c", method: "m", model: "q", out: "o", seed: 0, layers: "", positions: "", params: { flag: "False" } };
    expect(extractArgv(form, { flag: false })).not.toContain("--param=flag=False");
    expect(extractArgv(form, { flag: true })).toContain("--param=flag=False");
    expect(extractArgv(form)).not.toContain("--overwrite");
    expect(extractArgv({ ...form, overwrite: true })).toContain("--overwrite");
  });

  it("adds only an explicit device to the extract command", () => {
    const form = { concept: "c", method: "m", model: "q", out: "o", seed: 0, layers: "", positions: "", params: {} };
    const argv = extractArgv(form);
    expect(argv).not.toContain("--device");
    expect(extractArgv({ ...form, device: "auto" })).toEqual(argv);
    expect(extractArgv({ ...form, device: "cuda:1" })).toEqual([...argv, "--device", "cuda:1"]);
  });

  it("validates names, layers and method intents", () => {
    expect([validOut("a.tenet.safetensors"), validOut("../a.tenet.safetensors"), validOut("a.safetensors"), validOut("x/a.tenet.safetensors")]).toEqual([true, false, false, false]);
    expect([validLayers(""), validLayers("1, 2,3"), validLayers("1-3")]).toEqual([true, true, false]);
    expect(methodBlocker(method, { intent: "suppress" })).toBeNull();
    expect(methodBlocker(method, { intent: "induce" })).toBe("cannot induce a behavior (emits ablate)");
  });

  it("builds the recover line, omitting defaults", () => {
    const f = { base: "/m/base", edited: "/m/edited", out: "workspace/files/r.tenet.safetensors", rank: "", maxRank: "8", tolerance: "1e-5", hfRepo: "", revision: "" };
    expect(recoverArgv(f)).toEqual(["recover", "--base", "/m/base", "--edited", "/m/edited", "--out", "workspace/files/r.tenet.safetensors"]);
    expect(recoverArgv({ ...f, rank: "2", maxRank: "4", tolerance: "0.001", hfRepo: "Qwen/Qwen3-0.6B", revision: "abc" }).slice(7)).toEqual(
      ["--rank", "2", "--max-rank", "4", "--tolerance", "0.001", "--hf-repo", "Qwen/Qwen3-0.6B", "--revision", "abc"]);
  });

  it("summarizes ops and provenance from the manifest", () => {
    expect(formatLayers([9, 3, 4, 5, 11])).toBe("3–5, 9, 11");
    expect(summarizeOps(manifest)).toEqual([
      { id: "dir", kind: "ablate", site: "resid_post", layers: "3–5, 9", rank: 1, strength: "1", range: "0 – 1", unit: "fraction" },
      { id: "push", kind: "add", site: "resid_post", layers: "7", rank: null, strength: "0.5", range: "0.5 – 0.5", unit: "—" },
    ]);
    expect(provenanceOf(manifest)).toEqual({ promptSet: "verbosity:positive, verbosity:negative", tokenPosition: "last", hookSite: "resid_post", layerNumbering: "0-based blocks", n: 80 });
    expect(provenanceOf({ ...manifest, provenance: { datasets: [{ role: "positive", n: 40 }, { role: "negative" }] } }).n).toBeNull();
    expect(provenanceOf({ ...manifest, provenance: { datasets: [{ role: "positive", n: 0 }] } }).n).toBe(0);
    expect(provenanceOf({ ...manifest, provenance: {} })).toMatchObject({ promptSet: null, n: null });
  });

  it("requires equal paired rows only for methods that need them", () => {
    const m = { ...method, needs_rows: true }, counts = { positive: 8, negative: 9 };
    expect(methodBlocker(m, { intent: "suppress", paired: true, counts })).toMatch(/equal/);
    expect(methodBlocker(m, { intent: "suppress", paired: false })).toMatch(/paired/);
    expect(methodBlocker(m, { intent: "suppress", paired: true, counts: { positive: 8, negative: null } })).toBeNull();
  });
  it("reads command envelopes", () => {
    expect(asEnvelope({ ok: true, command: "extract", data: [], error: null }).ok).toBe(true);
    expect(() => asEnvelope({ data: [] })).toThrow(/envelope/);
  });
});

describe("extract components", () => {
  it("shows the produced file's operations, strengths and provenance", () => {
    const detail: FileDetail = { manifest: { ...manifest, digests: { behavior_digest: "fixture" } }, audit: {} };
    const out = html(<FileDetailView detail={detail} />);
    for (const s of ["Qwen/Qwen3-0.6B@c1899de289a0", "3–5, 9", "0 – 1", "verbosity:positive", "licence not recorded", "tenet extract --concept verbosity"]) expect(out).toContain(s);
  });

  it("reports recovery per writer with exact and approximate status", () => {
    const out = html(<RecoverReport r={{ path: "workspace/files/r.tenet.safetensors", behavior_digest: "d", status: "approximate", writers: [
      { name: "model.layers.3.mlp.down_proj.weight", site: "mlp_out", layer: 3, rank: 1, status: "exact" },
      { name: "model.layers.4.mlp.down_proj.weight", site: "mlp_out", layer: 4, rank: 2, status: "approximate" },
      { name: "model.layers.5.mlp.down_proj.weight", site: "mlp_out", layer: 5, rank: 0, status: "exact" },
    ] }} />);
    expect(out).toContain("<dt>Recovery</dt><dd>approximate</dd>");
    expect(out).toContain("2 of 3</dd>");
    expect(out).toContain('>approximate</td>');
    expect(out).not.toContain("layers.5.");
  });

  it("explains approximate recovery even when every writer is exact", () => {
    const scope = "selected writer matrices only; biases and LM head edits are not reproduced";
    const limitation = "changed tied embeddings also change the LM head; resid_pre:0 ablation does not reproduce the output-side edit after final normalization";
    const detail: FileDetail = { audit: {}, manifest: { ...manifest, provenance: {
      "x-recovery": { status: "approximate", scope, limitations: [limitation], unchanged_writers: 0, cross_layer_pairs: 0 },
    } } };
    const out = html(<RecoverReport detail={detail} r={{ path: "r.tenet.safetensors", behavior_digest: "d", status: "approximate", writers: [
      { name: "model.embed_tokens.weight", site: "resid_pre", layer: 0, rank: 1, status: "exact" },
    ] }} />);
    for (const text of ["<dt>Recovery</dt><dd>approximate</dd>", ">exact</td>", limitation, scope]) expect(out).toContain(text);
  });

  it("lists all preset groups and selects the linked refusal preset immediately", () => {
    const concepts = [
      { name: "birch", title: "Birch", track: "refusal", origin: "bundled" },
      { name: "willow", title: "Willow", track: "behavior", origin: "bundled" },
      { name: "mine", title: "Mine", track: "behavior", origin: "workspace" },
    ];
    const loaded = vi.spyOn(loader, "useLoad").mockImplementation((_load, key) => [key === "concepts" ? concepts : null, vi.fn()]);
    try {
      const out = html(<MemoryRouter initialEntries={["/extract?concept=birch"]}><jobs.JobsProvider><ExtractPage /></jobs.JobsProvider></MemoryRouter>);
      expect(out).toContain('<optgroup label="Behavior"><option value="willow">Willow</option></optgroup>');
      expect(out).toContain('<optgroup label="Refusal"><option value="birch" selected="">Birch</option></optgroup>');
      expect(out).toContain('<optgroup label="Your concepts"><option value="mine">Mine</option></optgroup>');
      expect(out).toContain("Loading methods…");
    } finally {
      loaded.mockRestore();
    }
  });

  it("is registered in the routes", () => expect(PAGES.Extract).toBeTypeOf("function"));
});
