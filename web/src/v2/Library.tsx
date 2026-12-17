import { useState } from "react";
import { Link } from "react-router";
import { api } from "../api/client";
import { inspectApi, type WorkspaceFile } from "../api/inspect";
import { workspaceApi, type Manifest } from "../api/workspace";
import { useLoad } from "../pages/Concept/useLoad";
import { errorText, useEngine, type EngineModel } from "./engine";

type Detail = { manifest: Manifest & { calibration?: { operating_points?: Record<string, number> } | null } };

/** `loaded` is the model in chat, null when there is none, and undefined while that is not known yet. */
function FileRow({ f, loaded, models }: { f: WorkspaceFile & { behavior_digest: string }; loaded: EngineModel | null | undefined; models: EngineModel[] }) {
  const [detail] = useLoad(() => workspaceApi.file(f.name) as Promise<Detail>, f.name);
  const [downloading, setDownloading] = useState(false);
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const m = detail && typeof detail !== "string" ? detail.manifest : null;
  const source = f.binding?.source;
  const known = models.find((x) => x.repo === source?.hf_repo);
  const model = known?.name ?? source?.hf_repo ?? "an unknown model";
  // Weights can change between revisions, so only the pinned one counts as a match.
  const otherRevision = !!known && !!source?.revision && source.revision !== known.revision;
  const usable = !!loaded && loaded === known && !otherRevision;
  const concept = m?.provenance?.method?.params?.concept?.name;
  const created = m?.provenance?.created ? new Date(m.provenance.created).toLocaleString() : null;
  const calibrated = Object.keys(m?.calibration?.operating_points ?? {}).length > 0;
  const q = `file=${encodeURIComponent(f.name)}&digest=${encodeURIComponent(f.behavior_digest)}`;
  const download = async () => {
    setDownloading(true); setDownloadError(null);
    try {
      const blob = await workspaceApi.downloadFile(f.name, new AbortController().signal);
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob); a.download = f.name; a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    } catch (e) { setDownloadError(`Download failed: ${errorText(e)}`); } finally { setDownloading(false); }
  };
  return <li className="file">
    <div className="file-main">
      <strong>{f.name.replace(/\.tenet\.safetensors$/, "")}</strong>
      <span className="muted small">
        {concept && <>{concept} · </>}{model}{m?.provenance?.method?.name && <> · {m.provenance.method.name}</>}{created && <> · {created}</>}
      </span>
      <span className="chips">
        {usable ? <span className="badge good">Works with the loaded model</span>
          : otherRevision ? <span className="badge">Made for another revision of {model}</span>
            : loaded !== undefined && <span className="badge">Needs {model}</span>}
        {m && (calibrated ? <span className="badge">Strength calibrated</span> : <span className="badge muted-badge">Strength not calibrated</span>)}
        {typeof detail === "string" && <span className="badge">Details could not be read</span>}
      </span>
      {downloadError && <span className="error small">{downloadError}</span>}
    </div>
    <div className="file-actions">
      {usable ? <Link className="button" to={`/try?${q}`}>Try</Link>
        : loaded !== undefined && known && !otherRevision && <Link className="button" to="/compute">Load {model}</Link>}
      <details className="more">
        <summary className="button">More ▾</summary>
        <div className="menu-panel">
          <Link to={`/tune?${q}`}>Calibrate strength</Link>
          <Link to={`/evaluate?${q}`}>Evaluate</Link>
          <Link to={`/inspect?${q}`}>Inspect layers</Link>
          <Link to={`/export?${q}`}>Export to another format</Link>
          <button type="button" className="link" disabled={downloading} onClick={() => void download()}>Download file</button>
        </div>
      </details>
    </div>
  </li>;
}

export function LibraryPage() {
  const { engine } = useEngine();
  const [files, reload] = useLoad(() => inspectApi(api).files(), "library");
  const models = engine?.models ?? [];
  const loaded = !engine ? undefined : engine.state === "ready" ? models.find((m) => m.name === engine.model) ?? null : null;
  const valid = Array.isArray(files) ? files.filter((f): f is WorkspaceFile & { behavior_digest: string } => f.valid !== false && !!f.behavior_digest) : [];
  const invalid = Array.isArray(files) ? files.filter((f) => f.valid === false) : [];
  return <div className="page narrow">
    <div className="row-between">
      <header className="page-head"><h1>Library</h1><p className="lede">Your steering files. Each one is made for one base model.</p></header>
      <div className="actions"><Link className="button" to="/export?tab=import">Import a file</Link>
        {valid.length > 0 && <Link className="button primary" to="/create">Create new</Link>}</div>
    </div>
    {files === null && <p className="status">Loading…</p>}
    {typeof files === "string" && <p className="error">{files} <button type="button" onClick={reload}>Retry</button></p>}
    {Array.isArray(files) && valid.length === 0 && <div className="callout"><p>{invalid.length ? "None of your files can be used." : "No steering files yet."}</p><Link className="button primary" to="/create">{invalid.length ? "Create one" : "Create your first"}</Link></div>}
    <ul className="files">{valid.map((f) => <FileRow key={f.name} f={f} loaded={loaded} models={models} />)}</ul>
    {invalid.length > 0 && <details className="quiet"><summary>{invalid.length} file{invalid.length > 1 ? "s" : ""} could not be read</summary>
      <ul>{invalid.map((f) => <li key={f.name}><code>{f.name}</code> <span className="muted">{f.error_code}</span></li>)}</ul></details>}
  </div>;
}
