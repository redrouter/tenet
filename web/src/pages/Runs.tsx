import { Fragment, useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { ApiError, readToken, type Client } from "../api/client";
import { isActive, type Job } from "../api/types";
import { asEnvelope, type Envelope } from "../api/workspace";
import { CopyCommand, shellQuote } from "../components/CopyCommand";
import { EmptyState } from "../components/EmptyState";
import { JobLog } from "../components/JobStatus";
import { StatusBadge, type StatusTone } from "../components/StatusBadge";
import { formatElapsed, formatTime, toDate } from "../jobs/format";
import { useJobs } from "../jobs/JobsProvider";
import { jobsInOrder } from "../jobs/reducer";
import { terminalResult, useJob } from "../jobs/useJob";
import { useLoad } from "./Concept/useLoad";
import { matchFile, stackQuery, useWorkspace, useWorkspaceFiles, workspaceFilePath } from "./useWorkspace";

const columns = [
  { label: "Run" },
  { label: "Status", width: "8rem" },
  { label: "Progress", width: "10rem" },
  { label: "Created", width: "11rem" },
  { label: "Elapsed", width: "7rem" },
];

const statuses = new Map<string, { label: string; tone: StatusTone }>([
  ["queued", { label: "Queued", tone: "neutral" }],
  ["running", { label: "Running", tone: "neutral" }],
  ["done", { label: "Completed", tone: "success" }],
  ["failed", { label: "Failed", tone: "error" }],
  ["cancelled", { label: "Cancelled", tone: "neutral" }],
  ["interrupted", { label: "Interrupted", tone: "warning" }],
]);

type ResultData = {
  output?: string;
  path?: string;
  report?: string;
  behavior_digest?: string;
  digests?: { behavior_digest?: string };
};

function RunOutcome({ job, result, retry }: {
  job: Job;
  result: Envelope<ResultData> | string | null | undefined;
  retry(): void;
}) {
  const { root } = useWorkspace();
  const { files } = useWorkspaceFiles();
  const failure = job.state === "failed" ? "Run failed." : job.state === "interrupted" ? "Run interrupted." : null;
  if (result === null) return <p role="status">{failure ?? "Loading result…"}</p>;
  if (typeof result === "string") return <>
    {failure && <p className="error">{failure}</p>}
    <p className="error">{result} <button onClick={retry}>Retry loading result</button></p>
  </>;
  if (!result) return failure ? <p className="error">{failure}</p> : <p>No result recorded.</p>;

  const data = result.data;
  const command = job.argv[0];
  const path = data?.output ?? data?.path ?? data?.report;
  const name = typeof path === "string" ? path.split("/").pop() : undefined;
  const digest = data?.behavior_digest ?? data?.digests?.behavior_digest;
  const inspect = result.ok && ["extract", "recover", "import", "tune"].includes(command ?? "") &&
    root && name && digest && matchFile(files, name, digest) && workspaceFilePath(root, name) === path
    ? stackQuery([{ file: name, digest }]) : null;
  const report = command === "eval" && typeof data?.report === "string" && data.report &&
    new URLSearchParams({ view: "report", job: job.id });
  const error = result.error?.message || failure;
  return <>
    {error && <p className="error">{error}</p>}
    {name ? <p className="mono" style={{ overflowWrap: "anywhere" }}>{name}</p> : !error && <p>Command result</p>}
    {(inspect || report) && <div className="actions">
      {inspect && <Link className="button" to={`/inspect?${inspect}`}>Inspect file</Link>}
      {report && <Link className="button" to={`/evaluate?${report}`}>Open evaluation report</Link>}
    </div>}
  </>;
}

async function loadResult(client: Client, job: Job) {
  try {
    return asEnvelope<ResultData>(await terminalResult(client, job));
  } catch (e) {
    if (e instanceof ApiError && e.status === 409 && e.body.includes("did not produce a JSON envelope")) return undefined;
    throw e;
  }
}

type RunAction = "cancel" | "requeue";

function RunDetail({ job, busy, act }: { job: Job; busy: boolean; act(action: RunAction): void }) {
  const { client } = useJobs();
  const active = isActive(job);
  const started = job.started !== null;
  // Requeue leaves the previous attempt's result on disk until the worker starts this one.
  const canLoadResult = !active && started;
  const [result, retry] = useLoad(async () => canLoadResult ? loadResult(client, job) : undefined,
    JSON.stringify([job.id, job.attempt, canLoadResult]));
  const action = active
    ? (job.state === "queued" || job.state === "running" ? "cancel" : null)
    : (["failed", "cancelled", "interrupted"].includes(job.state) ? "requeue" : null);
  const actionLabel = action === "cancel" ? "Cancel run" : job.state === "cancelled" ? "Requeue run" : "Retry run";
  const auth = readToken() ? ' -H "Authorization: Bearer $TENET_TOKEN"' : "";

  return <tr><td colSpan={columns.length}>
    {!active && (started ? <RunOutcome job={job} result={result} retry={retry} /> : <p>This attempt did not run.</p>)}
    {action && <div className="actions" style={{ marginBlockStart: "var(--s2)" }}>
      <button disabled={busy} onClick={() => act(action)}>{actionLabel}</button>
    </div>}
    <details style={{ marginBlockStart: "var(--s2)" }}>
      <summary>Run details</summary>
      <p><code>{job.id}</code> · attempt <span className="mono">{job.attempt ?? 1}</span></p>
      {job.exit_code !== null && <p>Exit code <span className="mono">{job.exit_code}</span></p>}
      <CopyCommand argv={job.argv} />
      {action && <CopyCommand lines={[{ text: `curl -X POST${auth} ${shellQuote(location.origin + "/api/jobs/" + encodeURIComponent(job.id) + "/" + action)}` }]}
        buttonLabel={`Copy ${actionLabel.toLowerCase()} command`} />}
      <JobLog job={job} />
      {result && typeof result === "object" && <details>
        <summary>Result JSON</summary>
        <pre className="log">{JSON.stringify(result, null, 2)}</pre>
      </details>}
    </details>
  </td></tr>;
}

function RunProgress({ job }: { job: Job }) {
  const p = job.progress;
  if (!p) return <>—</>;
  return <>
    <span>Step <span className="mono">{p.step}{p.total !== null && ` of ${p.total}`}</span></span>
    {p.total !== null && p.total > 0 && <progress aria-label="Run progress" value={p.step} max={p.total} />}
    {p.message && <div className="status muted">{p.message}</div>}
  </>;
}

export function Runs() {
  const { state, refresh, cancel, requeue } = useJobs();
  const [query, setQuery] = useSearchParams();
  const id = query.get("job") ?? "";
  const { job, error, retry } = useJob(id);
  const selected = useRef<HTMLButtonElement>(null);
  const [busy, setBusy] = useState(false);
  const [movedJob, setMovedJob] = useState<Job | null>(null);
  const selectedMove = movedJob?.id === job?.id ? movedJob : null;
  useEffect(() => { selected.current?.focus(); }, [job?.id, selectedMove]);
  const jobs = jobsInOrder(state).sort((a, b) => Number(toDate(b.created)) - Number(toDate(a.created)));

  async function act(action: RunAction) {
    if (!job) return;
    setBusy(true);
    try {
      const updated = await (action === "cancel" ? cancel : requeue)(job.id);
      if (updated && isActive(updated) !== isActive(job)) setMovedJob(updated);
    } finally { setBusy(false); }
  }

  return <div className="page">
    {state.error && <p className="error">{state.error} <button onClick={refresh}>Retry</button></p>}
    {id && !job && error && state.loaded && <p>Run unavailable. <button onClick={() => setQuery({})}>Show runs</button> <button onClick={retry}>Retry</button></p>}
    {(!state.loaded || (id && !job && !error)) && <p className="status">Loading runs…</p>}
    {state.loaded && !jobs.length && !id && !state.error && <EmptyState
      message="No runs yet. Jobs you start in this workspace appear here."
      action={{ to: "/create", label: "Create a steering file" }} />}
    {["Active", "Finished"].map(title => {
      const rows = jobs.filter(j => isActive(j) === (title === "Active"));
      return rows.length > 0 && <section key={title} className="section"><h2>{title}</h2>
        <div className="table-wrap"><table className="table" aria-label={title} style={{ tableLayout: "fixed", minWidth: "44rem", overflowWrap: "anywhere" }}>
          <thead><tr>{columns.map(({ label, width }) => <th key={label} scope="col" style={{ width }}>{label}</th>)}</tr></thead>
          <tbody>{rows.map(j => <Fragment key={j.id}><tr>
            <th scope="row"><button aria-expanded={id === j.id} ref={id === j.id ? selected : undefined}
              onClick={() => setQuery(id === j.id ? {} : { job: j.id })}>{j.label || j.command}</button></th>
            <td><StatusBadge {...(statuses.get(j.state) ?? { label: j.state, tone: "neutral" })} /></td>
            <td><RunProgress job={j} /></td>
            <td className="mono">{formatTime(j.created)}</td>
            <td className="mono">{formatElapsed(j.started, j.finished)}</td>
          </tr>
            {id === j.id && <RunDetail key={j.attempt} job={j} act={act} busy={busy} />}
          </Fragment>)}</tbody>
        </table></div></section>;
    })}
  </div>;
}
