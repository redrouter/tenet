// Inference on the app origin: GET /api/inference and /v1 chat
// (tenet/app/routes/inference.py and tenet/serve/app.py are the source of truth).
import { ApiError, SSEParser, readToken } from "./client";

export interface RegisteredFile { label: string; behavior_digest: string | null; multiplier: number }
export interface Registered { name: string; kind: "file" | "profile"; source: string; files: RegisteredFile[] }

export interface InferenceInfo { enabled: boolean; model: string | null; revision: string | null; device: string | null; files_dir: string | null; files: Registered[]; skipped: { source: string; reason: string }[]; }

export interface AppliedOp { id: string; kind: string; site: string; layers: number[]; unit: string; effective_strength: number }
export interface AppliedFile { file: string; name: string; multiplier: number; behavior_digest: string | null; ops: AppliedOp[] }
/** The `tenet` object on every chat response: the applied stack, as compiled by the server. */
export interface TenetReport {
  files: AppliedFile[];
  clamps: { file: number; op: string; requested: number; effective: number; range: [number, number] }[];
  forced_strengths: unknown[]; downgrades: unknown[]; conflicts: unknown[]; seed: number;
}

export interface Usage { prompt_tokens: number; completion_tokens: number; total_tokens: number }

export interface ChatRequest { model: string; messages: { role: "system" | "user"; content: string }[]; temperature: number; max_tokens: number; seed: number; thinking: boolean; stream: true; stream_options: { include_usage: true }; }

export type ChatEvent = { type: "delta"; key: "content" | "reasoning_content"; text: string } | { type: "report"; report: TenetReport }
  | { type: "finish"; reason: string } | { type: "usage"; usage: Usage };

interface Chunk {
  tenet?: TenetReport; usage?: Usage; error?: { code: string; message: string };
  choices?: { delta: { content?: string; reasoning_content?: string }; finish_reason: string | null }[];
}

/** Turn one server-sent chunk into events; a mid-stream error throws. */
export function chunkEvents(data: string): ChatEvent[] {
  if (data === "[DONE]") return [];
  const chunk = JSON.parse(data) as Chunk;
  if (chunk.error) throw new Error(`${chunk.error.code}: ${chunk.error.message}`);
  const out: ChatEvent[] = [];
  if (chunk.tenet) out.push({ type: "report", report: chunk.tenet });
  if (chunk.usage) out.push({ type: "usage", usage: chunk.usage });
  for (const choice of chunk.choices ?? []) {
    for (const key of ["reasoning_content", "content"] as const) {
      const text = choice.delta[key];
      if (text) out.push({ type: "delta", key, text });
    }
    if (choice.finish_reason) out.push({ type: "finish", reason: choice.finish_reason });
  }
  return out;
}

async function call(path: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers({ Accept: path.startsWith("/v1") ? "text/event-stream" : "application/json" });
  if (init.body !== undefined) headers.set("Content-Type", "application/json");
  const token = readToken();
  if (token) headers.set("Authorization", `Bearer ${token}`);
  const response = await fetch(path, { ...init, headers });
  if (!response.ok) throw new ApiError(response.status, await response.text().catch(() => ""), path);
  return response;
}

export const inferenceApi = {
  info: async () => (await (await call("/api/inference")).json()) as InferenceInfo,

  /** Stream one chat completion from /v1 on this origin. */
  async chat(body: ChatRequest, onEvent: (event: ChatEvent) => void, signal?: AbortSignal): Promise<void> {
    const response = await call("/v1/chat/completions", { method: "POST", body: JSON.stringify(body), ...(signal ? { signal } : {}) });
    if (!response.body) throw new Error("The chat stream has no body");
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    const parser = new SSEParser();
    for (let r = await reader.read(); !r.done; r = await reader.read()) {
      for (const data of parser.feed(r.value)) chunkEvents(data).forEach(onEvent);
    }
  },
};
