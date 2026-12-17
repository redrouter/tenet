import type { Job, JobEvent, JobProgress } from "../api/types";

export const LOG_LINES_KEPT = 500;

export interface JobsState {
  order: string[]; // newest first
  byId: Record<string, Job>;
  logs: Record<string, string[]>;
  error: string | null;
  loaded: boolean; // the job list has arrived at least once
}

export type JobsAction =
  | { type: "loaded"; jobs: Job[] }
  | { type: "upsert"; job: Job }
  | { type: "event"; id: string; event: JobEvent }
  | { type: "error"; message: string | null };

export const initialJobsState: JobsState = { order: [], byId: {}, logs: {}, error: null, loaded: false };

const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** Progress fields may come flat on the event or nested under `progress`. */
function progressFrom(event: JobEvent): JobProgress | null {
  const src = (event.progress && typeof event.progress === "object" ? event.progress : event) as Record<string, unknown>;
  const step = num(src.step);
  return step === null ? null : { step, total: num(src.total), message: typeof src.message === "string" ? src.message : null };
}

export function logText(event: JobEvent): string {
  for (const key of ["line", "message", "text"]) if (typeof event[key] === "string") return event[key];
  const { type: _type, ...rest } = event;
  return JSON.stringify(rest);
}

function applyEvent(job: Job, event: JobEvent): Job {
  if (event.type === "progress") {
    const progress = progressFrom(event);
    return progress ? { ...job, progress } : job;
  }
  const next = typeof event.state === "string" ? { ...job, state: event.state } : job;
  return event.job && typeof event.job === "object" ? { ...next, ...(event.job as Job) } : next;
}

// A retry reuses the id but starts a fresh event log. Late polls can still carry the old attempt.
function mergeJob(byId: JobsState["byId"], logs: JobsState["logs"], job: Job) {
  const previous = byId[job.id];
  const attempt = job.attempt ?? 1, prior = previous?.attempt ?? 1;
  if (attempt < prior || (attempt === prior && previous?.finished != null && job.finished === null)) return;
  if (attempt > prior) delete logs[job.id];
  byId[job.id] = job;
}

export function jobsReducer(state: JobsState, action: JobsAction): JobsState {
  switch (action.type) {
    case "loaded": {
      const listed = action.jobs.map((j) => j.id);
      const seen = new Set(listed);
      const byId = { ...state.byId }, logs = { ...state.logs };
      for (const job of action.jobs) mergeJob(byId, logs, job);
      // Keep jobs this tab knows about that fell outside the listed page.
      const order = [...listed, ...state.order.filter((id) => !seen.has(id))];
      return { ...state, byId, logs, order, error: null, loaded: true };
    }
    case "upsert": {
      const order = action.job.id in state.byId ? state.order : [action.job.id, ...state.order];
      const byId = { ...state.byId }, logs = { ...state.logs };
      mergeJob(byId, logs, action.job);
      return { ...state, order, byId, logs };
    }
    case "event": {
      const { id, event } = action;
      if (event.type === "log") {
        const lines = [...(state.logs[id] ?? []), logText(event)].slice(-LOG_LINES_KEPT);
        return { ...state, logs: { ...state.logs, [id]: lines } };
      }
      const job = state.byId[id];
      return job ? { ...state, byId: { ...state.byId, [id]: applyEvent(job, event) } } : state;
    }
    case "error":
      return { ...state, error: action.message };
  }
}

export const jobsInOrder = (state: JobsState): Job[] => state.order.flatMap((id) => state.byId[id] ?? []);
