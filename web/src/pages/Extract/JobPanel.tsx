import { useState } from "react";
export { useEnvelope } from "../../jobs/useJob";
export { CommandJob as JobPanel } from "../Tune/CommandJob";

/** A job id kept for this tab, so the page shows the same run after navigating away. */
export function useStoredJob(key: string): [string | null, (id: string) => void] {
  const [id, setId] = useState<string | null>(() => globalThis.sessionStorage?.getItem(`tenet.job.${key}`) ?? null);
  return [id, (next) => (sessionStorage.setItem(`tenet.job.${key}`, next), setId(next))];
}
