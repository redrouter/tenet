import type { Client } from "../api/client";
import { isActive, type Job } from "../api/types";
import { asEnvelope, type Envelope } from "../api/workspace";
import { useLoad } from "../pages/Concept/useLoad";
import { useJobs } from "./JobsProvider";

type AttemptResult = { attempt: number; result: Promise<unknown> };
const envelopes = new WeakMap<Client, Map<string, AttemptResult>>();
export function terminalResult(client: Client, job: Job) {
  const cache = envelopes.get(client) ?? new Map<string, AttemptResult>();
  envelopes.set(client, cache);
  const attempt = job.attempt ?? 1;
  const saved = cache.get(job.id);
  if (saved?.attempt === attempt) return saved.result;
  const result = client.jobResult(job.id);
  cache.set(job.id, { attempt, result });
  result.catch(() => { if (cache.get(job.id)?.result === result) cache.delete(job.id); });
  return result;
}

export function useEnvelope<T>(job: Job | undefined): Envelope<T> | string | null {
  const { client } = useJobs();
  const ready = job !== undefined && !isActive(job);
  const [result] = useLoad(async () => ready ? asEnvelope<T>(await terminalResult(client, job)) : null,
    JSON.stringify([job?.id, job?.attempt, ready]));
  return result;
}

export function useJob(id: string) {
  const { state, getJob, refresh } = useJobs();
  const job = state.byId[id];
  const lookup = !!id && state.loaded && !job;
  const [read, retry] = useLoad(async () => lookup ? getJob(id) : null, JSON.stringify([id, lookup]));
  return { job, error: typeof read === "string" ? read : !state.loaded ? state.error : null, retry: state.loaded ? retry : refresh };
}
