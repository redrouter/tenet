import { useEffect, useState } from "react";
import type { Envelope } from "../../api/commands";
import type { Job } from "../../api/types";
import { useJobs } from "../../jobs/JobsProvider";
import { jobsInOrder } from "../../jobs/reducer";

/** The value after `flag` in an argv, or null. */
export function flagValue(argv: readonly string[], flag: string): string | null {
  const i = argv.indexOf(flag);
  return i >= 0 && i + 1 < argv.length ? (argv[i + 1] ?? null) : null;
}

/** The newest job of this tab's job list that satisfies `match`. */
export function useLatestJob(match: (argv: readonly string[]) => boolean): Job | undefined {
  const { state } = useJobs();
  return jobsInOrder(state).find((j) => match(j.argv));
}

/** A finished job's JSON envelope, fetched once it finishes; an error message on failure. */
export function useJobResult<T>(job: Job | undefined): Envelope<T> | string | null {
  const { client } = useJobs();
  const [result, setResult] = useState<Envelope<T> | string | null>(null);
  const id = job?.id, done = job?.finished != null;
  useEffect(() => {
    setResult(null);
    if (!id || !done) return;
    let live = true;
    client.jobResult(id).then(
      (r) => live && setResult(r as Envelope<T>),
      (err: unknown) => live && setResult(err instanceof Error ? err.message : String(err)),
    );
    return () => void (live = false);
  }, [client, id, done]);
  return result;
}

/** A read-only GET, re-fetched when `path` or `nonce` changes. */
export function useGet<T>(path: string, nonce = 0): T | string | null {
  const { client } = useJobs();
  const [value, setValue] = useState<T | string | null>(null);
  useEffect(() => {
    let live = true;
    client.get<T>(path).then(
      (v) => live && setValue(v),
      (err: unknown) => live && setValue(err instanceof Error ? err.message : String(err)),
    );
    return () => void (live = false);
  }, [client, path, nonce]);
  return value;
}
