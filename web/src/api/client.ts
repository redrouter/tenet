import type { Health, Job, JobEvent } from "./types";

export const TOKEN_KEY = "tenet.token";

/** The bearer token saved in this browser, or null. */
export function readToken(storage: Pick<Storage, "getItem"> | undefined = globalThis.localStorage): string | null {
  return storage?.getItem(TOKEN_KEY)?.trim() || null;
}

export class ApiError extends Error {
  constructor(readonly status: number, readonly body: string, path: string) {
    super(`${path} failed with HTTP ${status}${body ? `: ${body.slice(0, 200)}` : ""}`);
    this.name = "ApiError";
  }
}

/**
 * Incremental text/event-stream parser. EventSource cannot send an
 * Authorization header, so the client reads the stream with fetch.
 */
export class SSEParser {
  private buffer = "";
  private data: string[] = [];

  /** Feed a chunk; returns the data payloads of the events it completes. */
  feed(chunk: string): string[] {
    this.buffer += chunk;
    const out: string[] = [];
    let nl: number;
    while ((nl = this.buffer.search(/\r\n|\r|\n/)) >= 0) {
      // A trailing \r may be the first half of a \r\n split across chunks.
      if (this.buffer[nl] === "\r" && nl === this.buffer.length - 1) break;
      const line = this.buffer.slice(0, nl);
      this.buffer = this.buffer.slice(nl + (this.buffer.startsWith("\r\n", nl) ? 2 : 1));
      if (line === "") {
        if (this.data.length) out.push(this.data.join("\n"));
        this.data = [];
      } else if (line.startsWith("data:")) {
        this.data.push(line.slice(line.startsWith("data: ") ? 6 : 5));
      } // comments, event, id and retry fields are not used
    }
    return out;
  }
}

export interface ClientOptions {
  base?: string;
  fetch?: typeof fetch;
  token?: () => string | null;
}

export type Client = ReturnType<typeof createClient>;

export type ApiRequest = (path: string, init?: RequestInit, accept?: string) => Promise<Response>;

/**
 * The authenticated request every API client shares: adds Accept and the bearer token, keeps the
 * caller's other headers, and throws ApiError on a non-2xx status. It sets no Content-Type, so raw
 * uploads go through unchanged; JSON callers set it themselves.
 */
export function createRequest({ base = "", fetch: doFetch = (i, o) => fetch(i, o), token = () => readToken() }: ClientOptions = {}): ApiRequest {
  return async (path, init = {}, accept = "application/json") => {
    const headers = new Headers(init.headers);
    headers.set("Accept", accept);
    const t = token();
    if (t) headers.set("Authorization", `Bearer ${t}`);
    const response = await doFetch(base + path, { ...init, headers });
    if (!response.ok) throw new ApiError(response.status, await response.text().catch(() => ""), path);
    return response;
  };
}

export function createClient(options: ClientOptions = {}) {
  const request = createRequest(options);
  const json = async <T,>(path: string, init?: RequestInit) => (await (await request(path, init)).json()) as T;
  const post = <T,>(path: string, body?: unknown) =>
    json<T>(
      path,
      body === undefined
        ? { method: "POST" }
        : { method: "POST", body: JSON.stringify(body), headers: { "Content-Type": "application/json" } },
    );
  const job = (id: string) => `/api/jobs/${encodeURIComponent(id)}`;

  return {
    health: () => json<Health>("/api/health"),
    /** GET any read-only API path; callers type and check the body. */
    get: <T,>(path: string) => json<T>(path),
    listJobs: async (limit?: number) =>
      (await json<{ jobs: Job[] }>(limit === undefined ? "/api/jobs" : `/api/jobs?limit=${limit}`)).jobs,
    createJob: (argv: string[], label?: string, confirmDownload = false) =>
      post<Job>("/api/jobs", { argv, ...(label === undefined ? {} : { label }), ...(confirmDownload ? { confirm_download: true } : {}) }),
    getJob: (id: string) => json<Job>(job(id)),
    cancelJob: (id: string) => post<Job>(`${job(id)}/cancel`),
    requeueJob: (id: string, confirmDownload = false) =>
      post<Job>(`${job(id)}/requeue`, confirmDownload ? { confirm_download: true } : undefined),
    /** The command's JSON envelope, exactly as the CLI printed it. */
    jobResult: (id: string) => json<unknown>(`${job(id)}/result`),

    /**
     * Read a job's events until the server closes the stream or `signal` aborts.
     * Frames that are not a JSON event are skipped; resolves to how many were skipped.
     */
    async streamEvents(id: string, onEvent: (event: JobEvent) => void, signal?: AbortSignal): Promise<number> {
      const response = await request(`${job(id)}/events`, signal ? { signal } : {}, "text/event-stream");
      if (!response.body) throw new Error("The event stream has no body");
      const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
      const parser = new SSEParser();
      let skipped = 0;
      for (let r = await reader.read(); !r.done; r = await reader.read()) {
        for (const data of parser.feed(r.value)) {
          let event: Partial<JobEvent> | null = null;
          try {
            event = JSON.parse(data) as Partial<JobEvent> | null;
          } catch {
            // fall through and count it
          }
          if (typeof event?.type === "string") onEvent(event as JobEvent);
          else skipped++;
        }
      }
      return skipped;
    },
  };
}

export const api = createClient();

/** 409 from a job or model load that would download weights first (tenet/app/routes/jobs.py). */
export interface DownloadRequired {
  code: "download_required" | "model_not_downloaded";
  model: string;
  repo?: string;
  revision?: string;
  download_bytes: number | null;
  judges?: { role: string; model: string; repo: string; revision: string; download_bytes: number }[];
}
export function downloadRequired(err: unknown): DownloadRequired | null {
  if (!(err instanceof ApiError) || err.status !== 409) return null;
  try {
    const detail = (JSON.parse(err.body) as { detail?: DownloadRequired }).detail;
    return detail?.code === "download_required" || detail?.code === "model_not_downloaded" ? detail : null;
  } catch { return null; }
}
