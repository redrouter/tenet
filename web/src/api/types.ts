// Types for the Tenet app API (tenet/app is the source of truth).

/** ISO 8601 text or Unix time, as the server sends it. */
export type Timestamp = string | number;

export interface JobProgress { step: number; total: number | null; message: string | null }

export interface Job {
  id: string;
  attempt?: number;
  label: string | null;
  /** Arguments after `tenet`. */
  argv: string[];
  command: string;
  state: string;
  created: Timestamp;
  started: Timestamp | null;
  finished: Timestamp | null;
  exit_code: number | null;
  progress: JobProgress | null;
}

export interface Health { ok: boolean; version: string; device: string }

/** One message from GET /api/jobs/{id}/events. Fields beyond `type` vary by type. */
export type JobEvent = { type: "state" | "progress" | "log" } & Record<string, unknown>;

/** A job is live until the server records when it finished. */
export const isActive = (job: Job) => job.finished === null;
