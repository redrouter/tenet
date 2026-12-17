import { DocsLink } from "../../components/DocsLink";
import { TaskForm } from "../../components/TaskForm";
import { useId, useState } from "react";
import { workspaceApi, type FileDetail, type RecoverResult } from "../../api/workspace";
import { CopyCommand } from "../../components/CopyCommand";
import { useJobs } from "../../jobs/JobsProvider";
import { baseName, recoverArgv, validOut, type RecoverForm } from "./extract";
import { useLoad } from "../Concept/useLoad";
import type { VerifiedOutput } from "../../components/FileReceipt";
import { FileDetailView } from "./FileSummary";
import { JobPanel } from "./JobPanel";

export function RecoverReport({ r, detail }: { r: RecoverResult; detail?: FileDetail | undefined }) {
  const recovery = detail?.manifest.provenance?.["x-recovery"];
  const changed = r.writers.filter((w) => w.rank > 0);
  return (
    <div>
      <dl className="kv">
        <div><dt>Recovery</dt><dd>{r.status}</dd></div>
        <div><dt>Changed writers</dt><dd className="mono">{changed.length} of {r.writers.length}</dd></div>
        {recovery && <div><dt>Scope</dt><dd>{recovery.scope}</dd></div>}
      </dl>
      {recovery ? recovery.limitations.map((text) => <p className="muted" key={text}>{text}</p>)
        : <p className="muted">Recovery scope and limitations unavailable.</p>}
      <div className="table-wrap">
        <table className="table">
          <thead><tr>{["Writer", "Site", "Layer", "Rank", "Status"].map((h) => <th key={h}>{h}</th>)}</tr></thead>
          <tbody>
            {changed.map((w) => (
              <tr key={w.name}>
                <td className="mono">{w.name}</td><td>{w.site}</td><td className="mono">{w.layer ?? "—"}</td><td className="mono">{w.rank}</td>
                <td>{w.status}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

const EMPTY: RecoverForm = { base: "", edited: "", out: "recovered.tenet.safetensors", rank: "", maxRank: "8", tolerance: "1e-5", hfRepo: "", revision: "" };
type Field = [keyof RecoverForm, string, string?];
const MAIN: Field[] = [
  ["base", "Base snapshot folder"], ["edited", "Edited snapshot folder"],
  ["out", "Output file"],
];
const SETTINGS: Field[] = [
  ["hfRepo", "Base repository", "optional"], ["revision", "Base revision", "optional"],
  ["rank", "Rank per writer", "spectral gap"], ["maxRank", "Maximum rank"], ["tolerance", "Tolerance"],
];

/** Weight-diff recovery: `tenet recover` on two local snapshot folders on the server. */
export function RecoverTab({ jobId, setJobId, onVerified }: {
  jobId: string | null;
  setJobId: (id: string) => void;
  onVerified: (file: VerifiedOutput | null) => void;
}) {
  const fieldId = useId();
  const { submit, state } = useJobs();
  const [failed, setFailed] = useState(false);
  const [f, setF] = useState(EMPTY);
  const [workspace, retry] = useLoad(() => workspaceApi.configuration(), "workspace");

  const ready = f.base.trim() && f.edited.trim() && validOut(f.out) && workspace && typeof workspace !== "string";
  const argv = ready ? [...recoverArgv({ ...f, workspace: workspace.root }), "--json"] : [];
  const run = async () => {
    const job = ready ? await submit(argv, `recover ${baseName(f.edited)}`) : null;
    setFailed(!job);
    if (job) setJobId(job.id);
  };
  const field = ([k, label, hint]: Field) => (
    <div className="form-row" key={k}>
      <span className="field-label"><label htmlFor={`${fieldId}-${k}`}>{label}</label>{k === "base" && <> <DocsLink topic="recovery" /></>}</span>
      <input id={`${fieldId}-${k}`} required={MAIN.some(([key]) => key === k)} ref={(el) => el?.setCustomValidity(k === "out" && !validOut(f.out) ? "Use a .tenet.safetensors filename." : "")} value={f[k]} placeholder={hint} onChange={(e) => setF({ ...f, [k]: e.target.value })} />
    </div>
  );
  return (
    <>
      <TaskForm label="Recover from checkpoints" onSubmit={run}>
        <p>Choose two model snapshot folders on this server.</p>
        {MAIN.map(field)}
        <details>
          <summary>Advanced</summary>
          <div className="form">{SETTINGS.map(field)}</div>
        </details>
        {failed && <p className="error">{state.error}</p>}
        {(typeof workspace === "string" || workspace === undefined) && <p>Workspace unavailable. <button type="button" onClick={retry}>Retry</button></p>}
        <div className="actions"><button className="primary" type="submit" disabled={!workspace || typeof workspace === "string"}>Recover file</button><CopyCommand argv={argv} /></div>
      </TaskForm>
      {jobId && <JobPanel<RecoverResult> id={jobId} savedFile={(r) => ({
        path: r.path, digest: r.behavior_digest, next: "inspect", onVerified,
        runDetails: (detail) => <><RecoverReport r={r} detail={detail} />{detail && <FileDetailView detail={detail} />}</>,
      })} />}
    </>
  );
}
