import { useEffect, useState } from "react";
import { useJobs } from "../jobs/JobsProvider";

/** A small JSON record kept for this tab, so it survives leaving the page. */
export function useSession<T>(key: string): [T | null, (value: T | null) => void] {
  const [value, setValue] = useState<T | null>(() => {
    try { return JSON.parse(sessionStorage.getItem(key) ?? "null") as T | null; } catch { return null; }
  });
  return [value, (next) => {
    if (next === null) sessionStorage.removeItem(key); else sessionStorage.setItem(key, JSON.stringify(next));
    setValue(next);
  }];
}

/**
 * Keeps the message of a failed job action on screen. `submit` and `cancel` report failure through
 * `state.error`, which the next poll of the job list clears.
 */
export function useActionError(fallback: string) {
  const { state } = useJobs();
  const [failed, setFailed] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  useEffect(() => { if (failed && state.error) setMessage((old) => old ?? state.error); }, [failed, state.error]);
  return { error: failed ? message ?? fallback : null, fail: () => setFailed(true), clear: () => { setFailed(false); setMessage(null); } };
}
