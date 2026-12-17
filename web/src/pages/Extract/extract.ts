import type { ConceptDoc, Manifest, MethodInfo, MethodParameter } from "../../api/workspace";

const join = (dir: string, name: string) => (dir.replace(/\/+$/, "") || ".") + "/" + name;
/** Bundled presets go by name; workspace concepts by their JSON path. */
export const conceptArg = (c: Pick<ConceptDoc, "name" | "origin">, workspace: string) =>
  c.origin === "bundled" ? c.name : join(workspace, `concepts/${c.name}.json`);
export const outPath = (workspace: string, file: string) => join(workspace, `files/${file}`);
export const baseName = (path: string) => path.split(/[\\/]/).pop() ?? path;
export const defaultOut = (concept: string, method: string) => `${concept}-${method}.tenet.safetensors`.replace(/_/g, "-");
export const validOut = (name: string) => /^[A-Za-z0-9][A-Za-z0-9._-]{0,199}$/.test(name) && name.endsWith(".tenet.safetensors") && !name.includes("..");
export function methodBlocker(m: MethodInfo, c: Pick<ConceptDoc, "intent"> & Partial<Pick<ConceptDoc, "paired" | "counts">>) {
  if (!m.intents.includes(c.intent)) return `cannot ${c.intent} a behavior (emits ${m.operation})`;
  if (m.needs_rows && (!c.paired || (c.counts?.positive != null && c.counts.negative != null && c.counts.positive !== c.counts.negative))) return "requires paired examples with equal counts";
  return null;
}

export const paramText = (c: unknown): string => c === true ? "True" : c === false ? "False" : c === null ? "None" : String(c);

/** Check one parameter value against its declared space; returns an error or null. */
export function checkParam(p: MethodParameter, text: string): string | null {
  if (p.kind === "categorical") return p.choices.some((c) => paramText(c) === text) ? null : "not one of the choices";
  const v = Number(text);
  if (text.trim() === "" || !Number.isFinite(v)) return "not a number";
  if (p.kind === "int" && !/^-?\d+$/.test(text)) return "not an integer";
  return v < p.low || v > p.high ? `outside ${p.low}..${p.high}` : null;
}
export interface ExtractForm { concept: string; method: string; model: string; out: string; device?: string; seed: number; layers: string; positions: string; params: Record<string, string>; overwrite?: boolean; workspace?: string | undefined }

/** `tenet extract ...` arguments; only changed parameters are passed. */
export function extractArgv(f: ExtractForm, defaults: Record<string, unknown> = {}): string[] {
  const argv = ["extract", "--concept", f.concept, "--method", f.method, "--model", f.model, "--out", f.out, "--seed", String(f.seed)];
  if (f.device && f.device !== "auto") argv.push("--device", f.device);
  if (f.workspace) argv.push("--workspace", f.workspace);
  if (f.overwrite) argv.push("--overwrite");
  if (f.layers.trim()) argv.push("--layers", f.layers.replace(/\s+/g, ""));
  for (const [k, v] of Object.entries(f.params).sort(([a], [b]) => a.localeCompare(b))) {
    if (paramText(defaults[k]) !== v) argv.push(`--param=${k}=${v}`);
  }
  if (f.positions) argv.push("--positions", f.positions);
  return argv;
}
export const validLayers = (s: string) => s.trim() === "" || /^\d+(,\d+)*$/.test(s.replace(/\s+/g, ""));
export interface RecoverForm { base: string; edited: string; out: string; rank: string; maxRank: string; tolerance: string; hfRepo: string; revision: string; workspace?: string | undefined }

export function recoverArgv(f: RecoverForm): string[] {
  const argv = ["recover", "--base", f.base, "--edited", f.edited, "--out", f.out];
  if (f.workspace) argv.push("--workspace", f.workspace);
  if (f.rank.trim()) argv.push("--rank", f.rank.trim());
  if (f.maxRank.trim() && f.maxRank.trim() !== "8") argv.push("--max-rank", f.maxRank.trim());
  if (f.tolerance.trim() && Number(f.tolerance) !== 1e-5) argv.push("--tolerance", f.tolerance.trim());
  if (f.hfRepo.trim()) argv.push("--hf-repo", f.hfRepo.trim());
  if (f.revision.trim()) argv.push("--revision", f.revision.trim());
  return argv;
}

/** Compact layer list: 3,4,5,9 -> "3–5, 9". */
export function formatLayers(layers: number[]): string {
  const out: string[] = [];
  const s = [...layers].sort((a, b) => a - b);
  for (let i = 0; i < s.length; ) {
    let j = i;
    while (j + 1 < s.length && s[j + 1] === (s[j] as number) + 1) j++;
    out.push(i === j ? String(s[i]) : `${s[i]}–${s[j]}`);
    i = j + 1;
  }
  return out.join(", ");
}
export interface OpSummary { id: string; kind: string; site: string; layers: string; rank: number | null; strength: string; range: string; unit: string }
/** One row per op: the default strength and its range, as the file declares them. */
export const summarizeOps = (m: Manifest): OpSummary[] =>
  m.ops.map(({ id, kind, site, layers, rank, strength: s }) => ({
    id, kind, site, layers: formatLayers(layers), rank: rank ?? null, strength: String(s.default),
    range: `${s.min ?? s.default} – ${s.max ?? s.default}`, unit: s.unit ?? "—",
  }));

/** Footer fields for the summary, from the file's provenance. */
export function provenanceOf(m: Manifest) {
  const p = m.provenance;
  const sets = p?.datasets?.map((d) => d.name ?? d.role).join(", ") ?? null;
  const n = p?.datasets?.every((d) => d.n !== undefined) ? p.datasets.reduce((t, d) => t + d.n!, 0) : null;
  return {
    promptSet: sets || null,
    tokenPosition: p?.method?.token_positions ?? null,
    hookSite: p?.method?.extraction_site ?? null,
    layerNumbering: m.conventions.layer_index === "zero_based_block" ? "0-based blocks" : m.conventions.layer_index,
    n: n ?? null,
  };
}
