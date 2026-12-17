// Workspace, model and command shapes, read from tenet/app/routes/workspace.py,
// tenet/app/routes/catalog.py, tenet/app/workspace.py and tenet/cli/commands/{extract,recover}.py.
import { ApiError, createRequest, type ClientOptions } from "./client";
import type { WorkspaceFile } from "./inspect";

export type Side = "positive" | "negative";
export interface SetRef { set: string; category: string | null; exclude_holds: string[]; licence?: string | null }
/** One side: inline items (sent only when the server allows) or a `ref` to a set by name, whose text is never sent. */
export interface ConceptSide { count: number | null; items?: { id: string; text: string }[]; items_withheld?: boolean; ref?: SetRef }
export interface ConceptWarning { code: string; side: Side | null; message: string }
export interface ConceptDoc {
  definition_digest?: string; effective_scorer?: string;
  name: string; title: string; description: string; track: "refusal" | "behavior"; intent: "induce" | "suppress";
  language: string; licence: string; paired: boolean; keep_refused: string[]; source: string | null;
  positive: ConceptSide; negative: ConceptSide; counts: Record<Side, number | null>; warnings: ConceptWarning[];
  origin: "bundled" | "workspace";
  /** Whether a build can get the examples; the last two always fail (tenet/concepts/registry.py `data_status`). */
  data_status?: "ready" | "needs_setup" | "unregistered" | "unresolvable";
}
/** A workspace concept file that failed to load. */
export interface InvalidConcept { name: string; origin: "workspace"; valid: false; error_code: string }
export type ConceptEntry = ConceptDoc | InvalidConcept;
export const isInvalid = (c: ConceptEntry): c is InvalidConcept => "valid" in c && c.valid === false;
/** POST /api/concepts/import success, and the CLI `concept import|validate` data. */
export interface ImportOk { valid: true; concept: Omit<ConceptDoc, "origin">; required_per_side: number; recommended_per_side: number }
/** The structured failure report; uploaded text never appears in it. */
export interface ImportFailure {
  valid: false; code: string; side: Side | null; row: number | null; counts: Partial<Record<Side, number | null>>;
  required_per_side: number; recommended_per_side: number;
}
export type ImportReport = ImportOk | ImportFailure;
export interface ModelSpec { name: string; repo: string; revision: string; layers: number; d_model: number; thinking: boolean; vision: boolean }
export interface Strength { unit?: string; default: number; min?: number; max?: number }
export interface ManifestOp { id: string; kind: string; site: string; layers: number[]; rank?: number; strength: Strength }
export interface ManifestDataset { role: string; name?: string; n?: number; license?: string; sha256?: string }
export interface Manifest {
  name: string; description?: string; conventions: { layer_index: string }; ops: ManifestOp[];
  binding: { architecture: string; model_family: string; source: { hf_repo: string; revision: string } };
  provenance?: {
    method?: { name: string; extraction_site?: string; token_positions?: string; params?: { track?: string; concept?: { name?: string; definition?: string } } };
    "x-recovery"?: {
      status: "exact" | "approximate"; limitations: string[]; scope: string; unchanged_writers: number; cross_layer_pairs: number;
      edited_weights_digest?: string; writers?: RecoveryRow[];
    };
    datasets?: ManifestDataset[]; seed?: number; reproduce?: { command: string }; created?: string;
  };
  digests?: { behavior_digest: string };
}
/** One writer row of `provenance["x-recovery"].writers` (tenet/extract/weightdiff.py `recover_matrix`). */
export interface RecoveryRow {
  name: string; site: string; layer: number; rank: number; status: "exact" | "approximate"; op_residual: number;
  explained_fraction: number; leading_direction_cosine?: number | null;
}
/** GET /api/files/{name}. */
export interface FileDetail { manifest: Manifest; audit: Record<string, unknown> }
export interface RegisteredImport { imported: boolean; file: WorkspaceFile & { behavior_digest: string } }
export const registeredImportPath = "/api/files/import-registered";
/** One entry of `tenet extract --list`. */
export interface MethodParameter { kind: "float" | "int" | "categorical"; low: number; high: number; choices: (string | number | boolean | null)[]; log: boolean }
export interface MethodInfo {
  needs_rows?: boolean;
  name: string; operation: string; source: string; intents: ("induce" | "suppress")[]; positions: string[];
  defaults: Record<string, unknown>; parameters: Record<string, MethodParameter>;
}
/** `tenet extract` data. */
export interface ExtractResult { path: string; behavior_digest: string; method: string; layers: number[]; n_pos: number; n_neg: number; warnings: ConceptWarning[] }
/** `tenet recover` data. */
export interface RecoverWriter { name: string; site: string; layer: number | null; rank: number; status: string }
export interface RecoverResult { path: string; behavior_digest: string; status: "exact" | "approximate"; writers: RecoverWriter[] }

/** The JSON envelope every command prints with --json. */
export interface Envelope<T> { ok: boolean; command: unknown; data: T | null; error: { code: string; message: string } | null }

export function asEnvelope<T>(value: unknown): Envelope<T> {
  if (typeof (value as Envelope<T> | null)?.ok !== "boolean") throw new Error("The job did not return a command envelope");
  return value as Envelope<T>;
}
export interface ImportParams { name: string; title: string; kind: "pairs" | "transcripts"; language: string; licence: string }

export interface ExportTarget { name: string; cli_export: boolean; cli_import: boolean }
export type InputKind = "prompt-list" | "training-pool";
export interface InputEntry {
  kind: InputKind; name: string; source: "workspace" | "bundled"; value: string;
  language?: string; count?: number; counts?: Record<string, number>;
}
export const uploadPath = (kind: InputKind, filename: string) => `/api/inputs/${kind}?${new URLSearchParams({ filename })}`;

async function optional<T>(request: Promise<T>): Promise<T | undefined> {
  try { return await request; } catch (error) {
    if (error instanceof ApiError && error.status === 404) return undefined;
    throw error;
  }
}

export function createWorkspaceClient(options: ClientOptions = {}) {
  const request = createRequest(options);
  const json = async <T,>(path: string, init?: RequestInit) => (await (await request(path, init)).json()) as T;
  return {
    configuration: () => optional(json<{ root: string; runs_root?: string }>("/api/workspace")),
    methods: async () => (await optional(json<{ methods: MethodInfo[] }>("/api/methods")))?.methods,
    exportTargets: async () => (await optional(json<{ targets: ExportTarget[] }>("/api/export-targets")))?.targets,
    inputs: async () => (await optional(json<{ inputs: InputEntry[] }>("/api/inputs")))?.inputs,
    uploadInput: async (kind: InputKind, file: File) =>
      (await optional(json<{ input: InputEntry }>(uploadPath(kind, file.name), { method: "POST", body: file })))?.input,
    concepts: async () => (await json<{ concepts: ConceptEntry[] }>("/api/concepts")).concepts,
    concept: (name: string) => json<ConceptDoc>(`/api/concepts/${encodeURIComponent(name)}`),
    models: async () => (await json<{ models: ModelSpec[] }>("/api/models")).models,
    file: (name: string, init?: RequestInit) => json<FileDetail>(`/api/files/${encodeURIComponent(name)}`, init),
    importRegistered: (name: string) => json<RegisteredImport>(registeredImportPath, {
      method: "POST", body: JSON.stringify({ name }), headers: { "Content-Type": "application/json" },
    }),
    downloadFile: async (name: string, signal: AbortSignal) =>
      (await request(`/api/files/${encodeURIComponent(name)}/download`, { cache: "no-store", signal }, "application/octet-stream")).blob(),
    /** Upload raw bytes. Resolves to the report on success and on a structured validation failure. */
    importConcept: (filename: string, body: BodyInit, p: ImportParams): Promise<ImportReport> =>
      json<ImportOk>(`/api/concepts/import?${new URLSearchParams({ filename, ...p })}`, { method: "POST", body }).catch((err: unknown) => {
        const report = err instanceof ApiError ? failureReport(err.body) : null;
        if (report) return report;
        throw err;
      }),
  };
}

/** FastAPI wraps the validator's report in {"detail": ...}; other errors carry a plain message. */
export function failureReport(body: string): ImportFailure | null {
  try {
    const detail = (JSON.parse(body) as { detail?: ImportFailure } | null)?.detail;
    return detail?.valid === false ? detail : null;
  } catch {
    return null; // not JSON
  }
}

export const workspaceApi = createWorkspaceClient();
