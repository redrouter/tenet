import type { Exactness, ExportReport } from "../../api/commands";
import { flagValue } from "./jobs";

export const EXACTNESS_LABEL: Record<Exactness, string> = { exact: "exact", exact_if: "exact if", approximate: "approximate", refused: "refused" };

/** Arguments after `tenet` for `tenet export` (tenet/cli/commands/export.py). */
export function exportArgv(file: string, target: string, out: string, allowApprox: boolean, model?: string): string[] {
  return ["export", file, "--to", target, "--out", out || ".", ...(model ? ["--model", model] : []), ...(allowApprox ? ["--allow-approx"] : [])];
}

export const LIST_TARGETS = ["export", "--list"];
export const isListTargets = (argv: readonly string[]) => argv[0] === "export" && argv.includes("--list");

/** Matches an export job of this file to this target. */
export const isExportOf = (file: string, target: string) => (argv: readonly string[]) =>
  argv[0] === "export" && argv[1] === file && flagValue(argv, "--to") === target;

/** A report refused only for dropped features can be retried with an explicit opt-in. */
export const canAllowApprox = (r: ExportReport) => r.exactness === "refused" && r.dropped_features.length > 0
  && (r.conditions.at(-1)?.startsWith("approximate export requires allow_approx") ?? false);

/** Parity is measured only when the report says so; anything else reads "not measured". */
export const parityMeasured = (r: ExportReport) => r.parity.status === "measured";

/** The sidecar's bytes: ExportReport.write() uses json.dumps(indent=2) plus a newline. */
export const sidecarText = (r: ExportReport) => JSON.stringify(r, null, 2) + "\n";

/** The `.export.json` name the exporter writes beside the output. */
export function sidecarName(r: ExportReport, file: string): string {
  const stem = (file.split("/").pop() ?? file).replace(/\.tenet\.safetensors$/, "");
  return `${stem}.${r.target}.export.json`;
}

export interface ImportForm { path: string; from: string; binding: string; layers: string; site: string; convention: string; out: string }

export function importProblems(f: ImportForm): string[] {
  const out: string[] = [];
  if (!f.path.trim()) out.push("Give the foreign file.");
  if (!f.from) out.push("Choose the source format.");
  if (!f.binding.trim()) out.push("Give the verified base binding (JSON file).");
  if ((f.from === "svec" || f.layers.trim()) && !/^\d+(,\d+)*$/.test(f.layers.trim())) out.push("Layers are comma-separated zero-based block indices.");
  if (/[\\/]/.test(f.out) || !f.out.trim().endsWith(".tenet.safetensors")) out.push("Choose a workspace filename ending in .tenet.safetensors.");
  return out;
}

/** Arguments after `tenet` for `tenet import`. The layer convention applies to llama.cpp files only. */
export function importArgv(f: ImportForm): string[] {
  const argv = ["import", f.path.trim(), "--from", f.from, "--binding", f.binding.trim()];
  if (f.layers.trim()) argv.push("--layers", f.layers.trim());
  if (f.from === "svec" || f.site.trim()) argv.push("--site", f.from === "svec" ? "resid_post" : f.site.trim());
  if (f.from === "llamacpp") argv.push("--layer-convention", f.convention);
  argv.push("--out", f.out.trim());
  return argv;
}
