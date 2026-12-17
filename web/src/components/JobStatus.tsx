import { useEffect, useState } from "react";
import { isActive, type Job } from "../api/types";
import { formatElapsed } from "../jobs/format";
import { useJobs } from "../jobs/JobsProvider";
import { LOG_LINES_KEPT, logText } from "../jobs/reducer";

/** Finished jobs can predate this browser session. Replay their saved events only on demand. */
function FinishedLog({ id }: { id: string }) {
  const { client } = useJobs();
  const [text, setText] = useState<string | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    const lines: string[] = [];
    client.streamEvents(id, (event) => {
      if (event.type !== "log") return;
      lines.push(logText(event));
      if (lines.length > LOG_LINES_KEPT) lines.shift();
    }, controller.signal).then(
      () => { if (!controller.signal.aborted) setText(lines.join("\n")); },
      (err: unknown) => { if (!controller.signal.aborted) setError(String(err)); },
    );
    return () => controller.abort();
  }, [id, client]);
  if (error) return <p className="error">{error}</p>;
  return <pre className="log">{text === null ? "Loading log…" : text || "No log lines recorded."}</pre>;
}

export function JobLog({ job }: { job: Job }) {
  const { state } = useJobs();
  const [expanded, setExpanded] = useState(false);
  const active = isActive(job);
  return <details onToggle={(e) => setExpanded(e.currentTarget.open)}>
    <summary>Log</summary>
    {expanded && (active
      ? <pre className="log">{state.logs[job.id]?.join("\n") || "No log lines yet."}</pre>
      : <FinishedLog key={JSON.stringify([job.id, job.attempt])} id={job.id} />)}
  </details>;
}

export function JobStatus({ job }: { job: Job }) {
  const active = isActive(job);
  const p = job.progress;
  const failed = job.state === "failed" || (job.exit_code !== null && job.exit_code !== 0);
  return (
    <div>
      <p className="status">
        <span role="status" className={failed ? "bad" : undefined}>{job.state}</span>
        {" · elapsed "}<span className="mono">{formatElapsed(job.started, job.finished)}</span>
        {job.exit_code !== null && <> · exit <span className="mono">{job.exit_code}</span></>}
        {p && <> · step <span className="mono">{p.step}{p.total !== null && ` of ${p.total}`}</span>{p.message && ` · ${p.message}`}</>}
      </p>
      {(p || active) && <progress className="progress" aria-label="Job progress" value={p?.total && p.total > 0 ? p.step : undefined} max={p?.total || undefined} />}
      <JobLog job={job} />
    </div>
  );
}
