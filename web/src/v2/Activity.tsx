import { useEffect } from "react";
import { Link } from "react-router";
import { isActive, type Job } from "../api/types";
import { useJobs } from "../jobs/JobsProvider";
import { useActionError } from "./session";

const STATE: Record<string, string> = {
  queued: "Waiting", running: "Running", done: "Finished", failed: "Failed", cancelled: "Cancelled", interrupted: "Interrupted",
};

/** Still working: a job the server already marks finished-in-state (e.g. cancelled while queued) is not live. */
export const running = (j: Job) => isActive(j) && (j.state === "queued" || j.state === "running");

function when(t: Job["created"]) {
  const d = new Date(typeof t === "number" ? t * 1000 : t);
  return Number.isNaN(d.getTime()) ? "" : d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function Activity({ onClose }: { onClose: () => void }) {
  const { state, cancel } = useJobs();
  const cancelError = useActionError("Tenet could not cancel the job.");
  const stop = async (id: string) => { cancelError.clear(); if (!(await cancel(id))) cancelError.fail(); };
  useEffect(() => {
    const esc = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", esc);
    return () => window.removeEventListener("keydown", esc);
  }, [onClose]);
  const all = state.order.map((id) => state.byId[id]!).filter(Boolean);
  const jobs = [...all.filter(running), ...all.filter((j) => !running(j)).slice(0, 30)];
  return <div className="drawer-backdrop" onClick={onClose}>
    <aside className="drawer" role="dialog" aria-modal="true" aria-label="Activity" onClick={(e) => e.stopPropagation()}>
      <div className="row-between"><h2>Activity</h2><button type="button" className="link" autoFocus onClick={onClose}>Close</button></div>
      {(cancelError.error ?? state.error) && <p className="error small">{cancelError.error ?? state.error}</p>}
      {jobs.length === 0 && state.loaded && <p className="muted">Nothing has run yet.</p>}
      <ul className="jobs">
        {jobs.map((j) => {
          const live = running(j);
          const p = j.progress;
          return <li key={j.id} className={`job job-${j.state}`}>
            <div className="row-between">
              <strong>{j.label ?? j.argv.slice(0, 2).join(" ")}</strong>
              <span className="small">{STATE[j.state] ?? j.state}</span>
            </div>
            <span className="muted small">{when(j.created)}{p?.message && ` · ${p.message}`}</span>
            {live && p?.total ? <div className="bar"><span style={{ width: `${(100 * p.step) / p.total}%` }} /></div> : live && <div className="bar indeterminate"><span /></div>}
            <div className="actions small">
              {live && <button type="button" className="link" onClick={() => void stop(j.id)}>Cancel</button>}
              <Link to={`/runs?job=${j.id}`} onClick={onClose}>Details</Link>
            </div>
          </li>;
        })}
      </ul>
    </aside>
  </div>;
}
