import { CopyValue } from "../../components/CopyValue";
import { EmptyState } from "../../components/EmptyState";
import { boundModel, matchFile, stackQuery, useWorkspaceFiles, workspaceFilePath } from "../useWorkspace";
import { TaskForm } from "../../components/TaskForm";
import { FileSelect } from "../../components/FileSelect";
import { PageTabs } from "../../components/PageTabs";
import { workspaceApi, type ExportTarget } from "../../api/workspace";
import { jobArgv } from "../../jobs/format";
import { useJob, useEnvelope } from "../../jobs/useJob";
import { useLoad } from "../Concept/useLoad";
import { Link, useSearchParams } from "react-router";
import { useEffect, useId, useRef, useState } from "react";
import type { Envelope, ExportReport, ImportResult } from "../../api/commands";
import type { WorkspaceFile } from "../../api/inspect";
import type { Job } from "../../api/types";
import { CopyCommand } from "../../components/CopyCommand";
import { JobStatus } from "../../components/JobStatus";
import { useJobs } from "../../jobs/JobsProvider";
import { canAllowApprox, exportArgv, importArgv, importProblems, type ImportForm } from "./exportPlan";
import { formatInfo } from "./formats";
import { CopyServerPath, ExportReceipt, UnmeasuredRuntime, outputName } from "./Receipts";

function RunStatus({ job }: { job: Job }) {
  return <><JobStatus job={job} /><Link to={`/runs?${new URLSearchParams({ job: job.id })}`}>View run</Link>
    <details><summary>Submitted run</summary><code>{job.id}</code> · attempt {job.attempt ?? 1}<CopyCommand argv={job.argv} /></details></>;
}

/** An envelope's error, or a failed fetch, as one line. */
function Failure({ result }: { result: Envelope<unknown> | string | null }) {
  const text = typeof result === "string" ? result : result?.error ? `${result.error.code}: ${result.error.message}` : null;
  return text ? <p className="error">{text}</p> : null;
}

function useOutputRoot() {
  const [config, retry] = useLoad(workspaceApi.configuration, "workspace");
  return { root: config && typeof config === "object" ? config.root : "",
    error: config === undefined || typeof config === "string", retry };
}

function ExportTab({ targets }: { targets: ExportTarget[] }) {
  const { submit, state } = useJobs();
  const { root, error: rootError, retry } = useOutputRoot();
  const { files, initialFile, status, error, selectFile, reload } = useWorkspaceFiles();
  const [query] = useSearchParams();
  const legacy = query.has("file") || query.has("digest") ? null : query.get("path");
  const local = root ? files.find(f => workspaceFilePath(root, f.name) === legacy) : undefined;
  const [choice, choose] = useState<string>();
  const [path, setPath] = useState<string>();
  const [useServerPath, setUseServerPath] = useState<boolean>();
  const destinationNoteId = useId();
  const name = choice ?? (legacy ? local?.name : initialFile) ?? "";
  const legacySettled = !!root && status !== "loading";
  const serverPath = useServerPath ?? !!(legacy && !local && legacySettled);
  const external = path ?? (legacy && !local ? legacy : "");
  const file = serverPath ? external.trim() : name && root ? workspaceFilePath(root, name) : "";
  const [target, setTarget] = useState("");
  const [models, retryModels] = useLoad(workspaceApi.models, "models");
  const [chosenModel, setModel] = useState<string>();
  const needsModel = target === "lora" || target === "merged";
  const model = needsModel ? chosenModel ?? boundModel(serverPath ? undefined : files.find(f => f.name === name), models) ?? "" : "";
  const [out, setOut] = useState("exports");
  const [version, setVersion] = useState(0);
  const [retryRejected, setRetryRejected] = useState(false);
  const retryCheck = useRef<AbortController | null>(null);
  useEffect(() => () => retryCheck.current?.abort(), []);
  const invalidate = () => {
    retryCheck.current?.abort();
    setRetryRejected(false);
    setVersion(v => v + 1);
  };
  const [receipt, setReceipt] = useState<{ id: string; key: string }>();
  const key = JSON.stringify([file, serverPath, target, model, out, version]);
  const { job } = useJob(receipt?.id ?? "");
  const result = useEnvelope<ExportReport>(job);
  const report = typeof result === "object" ? result?.data : null;
  const ready = (choice !== undefined || useServerPath !== undefined || !legacy || legacySettled) &&
    file && (!needsModel || model) && targets.some(t => t.name === target && t.cli_export) && out.trim();
  const argv = (drops: boolean) => ready ? jobArgv(exportArgv(file, target, out.trim(), drops, model)) : [];
  const busy = job?.finished === null;
  const canRetry = receipt?.key === key && !!report && canAllowApprox(report);
  const allowed = canRetry && !serverPath && !!report?.behavior_digest && !retryRejected;
  const [pending, setPending] = useState(false);
  async function run(drops: boolean) {
    if (!ready || busy || pending || (drops && !allowed)) return;
    setPending(true);
    try {
      if (drops) {
        if (!report) return;
        const controller = new AbortController();
        retryCheck.current = controller;
        const { signal } = controller;
        const detail = await workspaceApi.file(name, { cache: "no-store", signal }).catch(() => null);
        if (signal.aborted) return;
        if (detail?.manifest?.digests?.behavior_digest !== report.behavior_digest) {
          setRetryRejected(true);
          return;
        }
      }
      const j = await submit(argv(drops), `export ${target}`);
      if (j) {
        setRetryRejected(false);
        setReceipt({ id: j.id, key });
      }
    } finally {
      retryCheck.current = null;
      setPending(false);
    }
  }
  return <>
    <TaskForm label="Export file" busy={busy || pending} onSubmit={() => run(false)}>
      <label className="form-row">Where will you use this file?
        <select required value={target} aria-describedby={target ? destinationNoteId : undefined}
          onChange={e => { setTarget(e.target.value); invalidate(); }}>
          <option value="">Choose a destination</option>
          {targets.map(t => <option key={t.name} disabled={!t.cli_export} value={t.name}>
            {formatInfo(t.name).label}{!t.cli_export && " · SDK only"}
          </option>)}
        </select>
      </label>
      {target && <p id={destinationNoteId}>{formatInfo(target).note}</p>}
      {needsModel && <label className="form-row">Base model
        <select required value={model} onChange={e => { setModel(e.target.value); invalidate(); }}>
          <option value="">Choose a base model</option>
          {Array.isArray(models) && models.map(m => <option key={m.name} value={m.name}>{m.name}</option>)}
        </select>
      </label>}
      {needsModel && models !== null && (!Array.isArray(models) || !models.length) &&
        <p>Base models unavailable. <button type="button" onClick={retryModels}>Retry</button></p>}
      <details><summary>Destination details</summary><dl className="kv">
        {targets.map(t => <div key={t.name}><dt>{formatInfo(t.name).label} · <code>{t.name}</code></dt><dd>{formatInfo(t.name).note}</dd></div>)}
      </dl></details>
      <label><input type="checkbox" checked={serverPath}
        onChange={e => { setUseServerPath(e.target.checked); invalidate(); }} /> Use server path</label>
      {serverPath ? <div><label className="form-row">Steering file server path
        <input required pattern=".*\S.*" value={external} onChange={e => { setPath(e.target.value); invalidate(); }} />
      </label></div> : <>
        <div ref={div => div?.querySelector("select")?.setCustomValidity(file ? "" : "Choose a steering file.")}>
          <FileSelect label="Steering file" files={files} value={name}
            onChange={n => { choose(n); selectFile(n); invalidate(); }} />
        </div>
        {status === "loading" && <p>Loading files…</p>}
        {status === "empty" && <EmptyState message="No workspace files." action={{ label: "Extract a file", to: "/extract" }} />}
        {error && <p className="error">{error} {status === "error" && <button type="button" onClick={reload}>Retry</button>}</p>}
        {rootError && <p className="error">Workspace unavailable. <button type="button" onClick={retry}>Retry</button></p>}
      </>}
      {state.error && <p className="error">{state.error}</p>}
      {!targets.some(t => t.cli_export) && <p>No CLI export destinations available.</p>}
      <details><summary>Advanced</summary><label>Output folder<input required pattern=".*\S.*" value={out} onChange={e => { setOut(e.target.value); invalidate(); }} /></label></details>
      <div className="actions"><button className="primary" type="submit" disabled={busy || pending || !targets.some(t => t.cli_export) || (!serverPath && !root)}>Export file</button><CopyCommand argv={argv(false)} /></div>
    </TaskForm>
    {report && job ? <ExportReceipt report={report} source={job.argv[1]!} saved={typeof result === "object" && !!result?.ok}
      failure={<Failure result={result} />}
      retryAction={allowed && <div className="actions">
        <button type="button" disabled={busy || pending} onClick={() => void run(true)}>Export without these features</button>
      </div>}>
      {canRetry && serverPath && <p>Run the export again to review what would be removed.</p>}
      {retryRejected && <p className="error" role="alert">This file changed since the check. Run the export again to review what would be removed.</p>}
      {report.output && report.exactness !== "refused" && result && typeof result === "object" && result.ok &&
        files.some(f => root && workspaceFilePath(root, f.name) === job.argv[1] && f.behavior_digest === report.behavior_digest) &&
        <Link to={`/try?${stackQuery([{ file: job.argv[1]!, digest: report.behavior_digest }])}`}>Try the source file</Link>}
    </ExportReceipt> : (typeof result === "string" || result?.ok === false) && <section className="section">
      <h2>Conversion blocked</h2>
      <Failure result={result} />
    </section>}
    {job && <RunStatus job={job} />}
  </>;
}

function ImportTab({ targets }: { targets: string[] }) {
  const bindingId = useId();
  const bindingHelpId = useId();
  const layersHelpId = useId();
  const sourceHelpId = useId();
  const { client, submit, state } = useJobs();
  const [f, setF] = useState<ImportForm>({ path: "", from: "", binding: "", layers: "", site: "", convention: "zero_based_block_applier", out: "imported.tenet.safetensors" });
  const set = (patch: Partial<ImportForm>) => setF((x) => ({ ...x, ...patch }));
  const [id, setId] = useState("");
  const [pending, setPending] = useState(false);
  const { job } = useJob(id);
  const { root, error: rootError, retry } = useOutputRoot();
  const result = useEnvelope<ImportResult>(job);
  const problems = importProblems(f);
  const argv = !problems.length && root ? jobArgv(importArgv({ ...f, out: workspaceFilePath(root, f.out.trim()) })) : [];
  const data = result && typeof result === "object" && result.ok ? result.data : null;
  const [read, recheck] = useLoad(() => data ? client.get<{ files: WorkspaceFile[] }>("/api/files") : Promise.resolve(null),
    JSON.stringify([id, job?.attempt, data?.output, data?.behavior_digest]));
  const name = data && outputName(data.output);
  const verified = data && name && root && workspaceFilePath(root, name) === data.output && read && typeof read === "object" && matchFile(read.files, name, data.behavior_digest);
  const svec = f.from === "svec";
  const easysteer = f.from === "easysteer";
  const layers = <label className="form-row">{svec ? "Enter the layer numbers, starting at zero" : "Layers"}
    <input pattern="[0-9]+(,[0-9]+)*" required={svec} aria-describedby={svec ? layersHelpId : undefined}
      value={f.layers} onChange={e => set({ layers: e.target.value })} />
  </label>;
  return (
    <>
      <TaskForm label="Import file" busy={pending || job?.finished === null} onSubmit={async () => {
        if (!argv.length) return;
        setPending(true);
        try { const j = await submit(argv, "import"); if (j) setId(j.id); }
        finally { setPending(false); }
      }}>
        <label className="form-row">Format
          <select required value={f.from} onChange={(e) => set({ from: e.target.value })}>
            <option value="">Choose format</option>
            {targets.map((t) => <option key={t} value={t}>{formatInfo(t).label}</option>)}
          </select>
        </label>
        {f.from && <div>
          <strong>What you need</strong>
          <ul>
            <li>{formatInfo(f.from).importSource ?? "A source file in the selected format"} on the server</li>
            <li>A model binding JSON file on the server</li>
            {svec && <li>The comma-separated layer numbers for the vector</li>}
          </ul>
        </div>}
        <label className="form-row">Source path on the server
          <input required pattern=".*\S.*" aria-describedby={easysteer ? sourceHelpId : undefined}
            value={f.path} onChange={e => set({ path: e.target.value })} />
        </label>
        {easysteer && <p id={sourceHelpId}>For erase imports, enter the folder itself.</p>}
        <div className="form-row">
          <label htmlFor={bindingId}>Model binding file (JSON)</label>
          <input id={bindingId} aria-describedby={bindingHelpId} required pattern=".*\S.*" value={f.binding} onChange={e => set({ binding: e.target.value })} />
          <span id={bindingHelpId}>This file identifies the exact base model the steering file belongs to.</span>
          <a href="https://github.com/redrouter/tenet/blob/main/docs/exports.md#imports">Read the import guide</a>
        </div>
        {svec && <>{layers}<p id={layersHelpId}>Tenet uses the output of each selected block. Subtract one from each <code>directions</code> key in the <code>.svec</code> file. For keys <code>3,4</code>, enter <code>2,3</code>.</p></>}
        <label className="form-row">Output file<input required ref={el => { el?.setCustomValidity(problems.find(p => p.startsWith("Choose a workspace filename")) ?? ""); }}
          value={f.out} onChange={e => set({ out: e.target.value })} /></label>
        {rootError && <p className="error">Workspace unavailable. <button type="button" onClick={retry}>Retry</button></p>}
        {state.error && <p className="error">{state.error}</p>}
        {f.from && <details>
          <summary>Format details</summary>
          <div className="form">
            <p>Format ID <code>{f.from}</code>. Layer numbers are zero-based block indices.</p>
            {svec ? <p>Hook site <code>resid_post</code></p> : <>
              {layers}
              <label className="form-row">Hook site<input value={f.site} onChange={e => set({ site: e.target.value })} /></label>
              {f.from === "llamacpp" && (
                <label className="form-row">Layer convention
                  <select value={f.convention} onChange={(e) => set({ convention: e.target.value })}>
                    <option value="zero_based_block_applier">Zero-based applier</option>
                    <option value="generator">Generator</option>
                  </select>
                </label>
              )}
            </>}
          </div>
        </details>}
        <div className="actions"><button className="primary" type="submit" disabled={pending || !root || !targets.length || job?.finished === null}>Import file</button><CopyCommand argv={argv} /></div>
      </TaskForm>
      {data && <section className="section" aria-label="Import result">
        <h2>File saved</h2>
        <p><code>{name}</code></p>
        <CopyServerPath key={data.output} path={data.output} />
        {verified && <div className="actions">
          <Link className="button primary" to={`/inspect?${stackQuery([{ file: name!, digest: data.behavior_digest }])}`}>Inspect imported file</Link>
        </div>}
        {read === null && <p role="status">Checking the saved file…</p>}
        {read && !verified && <p className="status">Workspace file could not be verified. <button type="button" onClick={recheck}>Retry</button></p>}
        <UnmeasuredRuntime />
        <details><summary>Import details</summary><CopyValue name="Behavior digest" value={data.behavior_digest} /></details>
      </section>}
      {job && <RunStatus job={job} />}
      <Failure result={result} />
    </>
  );
}

export function Export() {
  const [query, setQuery] = useSearchParams();
  const tab = query.get("tab") === "import" ? "import" : "export";
  const [targets, retry] = useLoad(workspaceApi.exportTargets, "export-targets");
  return <div className="page"><PageTabs label="Conversion" items={[{ id: "export", label: "Export" }, { id: "import", label: "Import" }]}
    value={tab} onChange={t => { const next = new URLSearchParams(query); next.set("tab", t); setQuery(next); }}>
    {targets === null ? <p>Loading formats…</p> : !Array.isArray(targets) ? <p className="error">Formats unavailable. <button onClick={retry}>Retry</button></p> :
      tab === "import" && !targets.some(t => t.cli_import) ? <p>No importable formats. <button onClick={retry}>Retry</button></p> :
      tab === "export" ? <ExportTab key={query.toString()} targets={targets} /> : <ImportTab targets={targets.filter(t => t.cli_import).map(t => t.name)} />}
  </PageTabs></div>;
}
