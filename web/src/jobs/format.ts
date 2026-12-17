import type { Timestamp } from "../api/types";

/** Parse a server timestamp: ISO text, or Unix seconds (milliseconds if large). */
export function toDate(t: Timestamp | null): Date | null {
  const ms = t === null ? NaN : typeof t === "number" ? (t < 1e12 ? t * 1000 : t) : Date.parse(t);
  return Number.isFinite(ms) ? new Date(ms) : null;
}

export const formatTime = (t: Timestamp | null) =>
  toDate(t)?.toLocaleString(undefined, { dateStyle: "short", timeStyle: "medium" }) ?? "—";

/** Wall time from `start` to `end`, or to now while the job runs. */
export function formatElapsed(start: Timestamp | null, end: Timestamp | null, now = Date.now()): string {
  const a = toDate(start);
  if (!a) return "—";
  const s = Math.max(0, Math.round(((toDate(end)?.getTime() ?? now) - a.getTime()) / 1000));
  const [h, m] = [Math.floor(s / 3600), Math.floor((s % 3600) / 60)];
  return h ? `${h}h ${m}m` : m ? `${m}m ${s % 60}s` : `${s}s`;
}

/** Prepare the same invocation that the job runner records, including its JSON flag. */
export function jobArgv(args: readonly string[]) {
  const argv = [...args];
  const delimiter = argv.indexOf("--");
  if (argv.length && !argv.includes("--json")) argv.splice(delimiter < 0 ? argv.length : delimiter, 0, "--json");
  return argv;
}
