import { createContext, useCallback, useContext, useEffect, useMemo, useReducer, useRef, useState, type ReactNode } from "react";
import { api, downloadRequired, type Client, type DownloadRequired } from "../api/client";
import { isActive, type Job } from "../api/types";
import { initialJobsState, jobsReducer, type JobsState } from "./reducer";
import { JobStreams } from "./streams";

const LIST_LIMIT = 100, POLL_MS = 5000;

interface JobsContextValue {
  state: JobsState;
  client: Client;
  refresh: () => Promise<void>;
  getJob: (id: string) => Promise<Job>;
  cancel: (id: string) => Promise<Job | null>; // resolves to null on error, which lands in state.error
  requeue: (id: string) => Promise<Job | null>;
  submit: (argv: string[], label?: string) => Promise<Job | null>;
}

const JobsContext = createContext<JobsContextValue | null>(null);

export function useJobs(): JobsContextValue {
  const value = useContext(JobsContext);
  if (!value) throw new Error("useJobs must be used inside <JobsProvider>");
  return value;
}

function downloadSize(bytes: number) {
  return bytes >= 1e8 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.ceil(bytes / 1e6)} MB`;
}

/** Polls the job list and keeps one event stream open per live job. */
export function JobsProvider({ children, client = api }: { children: ReactNode; client?: Client }) {
  const [state, dispatch] = useReducer(jobsReducer, initialJobsState);
  const fail = (err: unknown) => dispatch({ type: "error", message: err instanceof Error ? err.message : String(err) });

  const serial = useRef(0);
  const refresh = useCallback(async () => {
    const read = ++serial.current;
    try {
      const jobs = await client.listJobs(LIST_LIMIT);
      if (read === serial.current) dispatch({ type: "loaded", jobs });
    } catch (err) { if (read === serial.current) fail(err); }
  }, [client]);
  const getJob = useCallback(async (id: string) => {
    const job = await client.getJob(id);
    dispatch({ type: "upsert", job });
    return job;
  }, [client]);

  useEffect(() => {
    void refresh();
    const timer = setInterval(() => document.visibilityState === "visible" && void refresh(), POLL_MS);
    return () => { ++serial.current; clearInterval(timer); };
  }, [refresh]);

  const streams = useRef<JobStreams | null>(null);
  // Re-run on every list or event update; the poll's updates also wake streams waiting out a backoff.
  useEffect(() => {
    streams.current ??= new JobStreams(client, dispatch);
    streams.current.sync(state.order.filter((id) => state.byId[id] && isActive(state.byId[id])), (id) => state.byId[id]?.attempt ?? 1);
  }, [state.order, state.byId, client]);

  useEffect(() => () => {
    streams.current?.close();
    streams.current = null;
  }, [client]);

  // A job that would download a model first waits for the user to confirm the size.
  const [pending, setPending] = useState<{ need: DownloadRequired; resolve: (ok: boolean) => void } | null>(null);
  const confirmDownload = useCallback((need: DownloadRequired) =>
    new Promise<boolean>((resolve) => setPending({ need, resolve })), []);

  const value = useMemo<JobsContextValue>(() => {
    const act = (run: () => Promise<Job>) => run().then((job) => (dispatch({ type: "upsert", job }), job), (err) => (fail(err), null));
    const start = async (run: (confirmed?: boolean) => Promise<Job>) => {
      try {
        const job = await run();
        dispatch({ type: "upsert", job });
        return job;
      } catch (err) {
        const need = downloadRequired(err);
        if (!need) { fail(err); return null; }
        if (!(await confirmDownload(need))) return null;
        return act(() => run(true));
      }
    };
    return {
      state,
      client, refresh, getJob,
      cancel: (id) => act(() => client.cancelJob(id)),
      requeue: (id) => start(confirmed => client.requeueJob(id, confirmed)),
      submit: (argv, label) => start(confirmed => client.createJob(argv, label, confirmed)),
    };
  }, [state, client, refresh, getJob, confirmDownload]);

  const answer = (ok: boolean) => { pending?.resolve(ok); setPending(null); };
  return <JobsContext.Provider value={value}>{children}
    {pending && <div className="modal-backdrop">
      <div className="modal" role="alertdialog" aria-modal="true" aria-labelledby="download-title">
        {pending.need.code === "model_not_downloaded" ? <>
          <h2 id="download-title">Download {pending.need.model} first</h2>
          <p>This step reads {pending.need.model} from this machine and cannot download it. Download it on the Compute page
            {pending.need.download_bytes ? ` (${(pending.need.download_bytes / 1e9).toFixed(1)} GB)` : ""}, or run
            {" "}<code>tenet models pull {pending.need.model}</code>, then try again.</p>
          <div className="actions">
            <a className="button primary" href="#/compute" onClick={() => answer(false)}>Open Compute</a>
            <button type="button" autoFocus onClick={() => answer(false)}>Close</button>
          </div>
        </> : <>
          {pending.need.judges ? <>
            <h2 id="download-title">Download evaluation judges?</h2>
            <p>If needed, this evaluation will download the following models to the Hugging Face cache.</p>
            <ul>{pending.need.judges.map(judge =>
              <li key={judge.role}>{judge.repo} ({judge.role}) · {downloadSize(judge.download_bytes)}</li>
            )}</ul>
          </> : <>
            <h2 id="download-title">Download {pending.need.model} first?</h2>
            <p>This job may download {pending.need.model}
              {pending.need.download_bytes ? ` (${downloadSize(pending.need.download_bytes)})` : " (size unknown)"} to the
              Hugging Face cache. The download is reused afterwards.</p>
          </>}
          <div className="actions">
            <button type="button" className="primary" autoFocus onClick={() => answer(true)}>Download and start</button>
            <button type="button" onClick={() => answer(false)}>Cancel</button>
          </div>
        </>}
      </div>
    </div>}
  </JobsContext.Provider>;
}
