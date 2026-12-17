import { renderToStaticMarkup as html } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { ExportReport } from "../../api/commands";
import { ExportReceipt } from "./Receipts";
import { canAllowApprox, exportArgv, importArgv, importProblems, isExportOf, isListTargets, sidecarName, sidecarText, type ImportForm } from "./exportPlan";
import { flagValue } from "./jobs";

const report = (patch: Partial<ExportReport> = {}): ExportReport => ({
  behavior_digest: "sha256:" + "a".repeat(64), target: "llamacpp", exactness: "exact_if", conditions: ["Use the source base revision."],
  dropped_features: [], parity: { status: "not_measured", max_logit_difference: null, kl: null }, output: "exports/x.llamacpp.gguf", ...patch,
});

describe("export plan", () => {
  it("builds export argv and matches jobs by file and target", () => {
    expect(exportArgv("f.tenet.safetensors", "glp", "", true)).toEqual(["export", "f.tenet.safetensors", "--to", "glp", "--out", ".", "--allow-approx"]);
    const argv = exportArgv("f.tenet.safetensors", "glp", "out", false);
    expect(isExportOf("f.tenet.safetensors", "glp")(argv)).toBe(true);
    expect(isExportOf("f.tenet.safetensors", "llamacpp")(argv)).toBe(false);
    expect(isListTargets(["export", "--list", "--json"])).toBe(true);
    expect(flagValue(argv, "--out")).toBe("out");
    expect(flagValue(["x", "--out"], "--out")).toBeNull();
  });

  it("offers --allow-approx only for refusals caused by dropped features", () => {
    expect(canAllowApprox(report({ exactness: "refused", dropped_features: ["op0: schedule"], conditions: ["approximate export requires allow_approx: op0: schedule"] }))).toBe(true);
    expect(canAllowApprox(report({ exactness: "refused" }))).toBe(false);
    expect(canAllowApprox(report({ exactness: "refused", dropped_features: ["op0: schedule"], conditions: ["op1: gates unsupported"] }))).toBe(false);
    expect(canAllowApprox(report())).toBe(false);
  });

  it("names and writes the sidecar as the exporter does", () => {
    expect(sidecarName(report(), "workspace/files/refusal.tenet.safetensors")).toBe("refusal.llamacpp.export.json");
    expect(JSON.parse(sidecarText(report()))).toEqual(report());
    expect(sidecarText(report()).endsWith("}\n")).toBe(true);
  });

  it("requires the import declarations and adds the layer convention for llama.cpp only", () => {
    const f: ImportForm = { path: "v.gguf", from: "llamacpp", binding: "binding.json", layers: "3,4", site: "resid_post", convention: "generator", out: "v.tenet.safetensors" };
    expect(importProblems(f)).toEqual([]);
    expect(importArgv(f)).toEqual(["import", "v.gguf", "--from", "llamacpp", "--binding", "binding.json", "--layers", "3,4", "--site", "resid_post", "--layer-convention", "generator", "--out", "v.tenet.safetensors"]);
    expect(importArgv({ ...f, from: "glp", layers: "" })).not.toContain("--layer-convention");
    expect(importProblems({ ...f, site: "", layers: "a", out: "v.bin", binding: "" })).toHaveLength(3);
  });
});

describe("export receipt", () => {
  it.each([
    ["exact", "File saved", "Copy server path"],
    ["exact_if", "File saved", "Exact under these conditions"],
    ["refused", "Conversion blocked", "Features the target could not carry"],
    ["approximate", "Approximate export", "Features removed"],
  ] as const)("shows the outcome first for %s", (exactness, title, detail) => {
    const saved = exactness !== "refused";
    const data = report({ exactness, output: saved ? "exports/x.llamacpp.gguf" : null,
      dropped_features: exactness === "approximate" || !saved ? ["op0: phases"] : [] });
    const out = html(<ExportReceipt report={data} source="x.tenet.safetensors" saved={saved} />);
    expect(out).toContain(`<h2>${title}</h2>`);
    for (const text of [detail, "Use the source base revision.", "Download conversion report", "Runtime match has not been measured"])
      expect(out).toContain(text);
    if (saved) {
      expect(out).toContain("<code>x.llamacpp.gguf</code>");
      expect(out).toContain("Use the saved GGUF as a control vector in llama.cpp.");
      expect(out.indexOf("<code>x.llamacpp.gguf</code>")).toBeLessThan(out.indexOf("Copy server path"));
    } else {
      expect(out).toContain("op0: phases");
      expect(out).not.toContain("Copy server path");
      expect(out).not.toContain("Use the saved GGUF");
    }
  });

  it("shows measured parity values when they are supplied", () => {
    const out = html(<ExportReceipt source="x.tenet.safetensors" saved
      report={report({ parity: { status: "measured", max_logit_difference: 0.001, kl: 0.0002 } })} />);
    for (const text of ["Runtime match measured", "max logit difference <code>0.001</code>", "kl <code>0.0002</code>"])
      expect(out).toContain(text);
    expect(out).not.toContain("Unmeasured");
  });
});
