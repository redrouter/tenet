import { useState } from "react";
import { Link } from "react-router";
import { matchingInspectRunCount, parseInspectEnvelope, type WorkspaceFile } from "../../api/inspect";
import { isInvalid, workspaceApi, type Manifest } from "../../api/workspace";
import { fmt } from "../../charts/scale";
import { CopyCommand } from "../../components/CopyCommand";
import { useJobs } from "../../jobs/JobsProvider";
import { useLoad } from "../Concept/useLoad";
import { boundConcept, preferredModel, useModelOptions, useWorkspace, useWorkspaceFiles } from "../useWorkspace";
import { useStoredJob } from "../Extract/JobPanel";
import { JobStatus } from "../../components/JobStatus";
import { TaskForm } from "../../components/TaskForm";
import { baseName } from "../Extract/extract";
import { useJob } from "../../jobs/useJob";
import { flagValue } from "../Export/jobs";
import { CAPTURE, EXAMPLE_PROMPTS, emptyForm, formProblem, inspectArgv, type InspectForm } from "./form";
import { Results } from "./Results";
import { InspectionChanged } from "./InspectionChanged";
import { BuildSteps } from "../../components/BuildSteps";
import { Chip } from "../../components/Chip";
import { SteeringFileEmptyState } from "../../components/SteeringFileEmptyState";
import { fileLabels, Identifier, shortName } from "./Identifier";
import "./inspect.css";

type Recovery = NonNullable<NonNullable<Manifest["provenance"]>["x-recovery"]>;

const RECOVERY_COLUMNS = ["Writer", "Site", "Layer", "Rank", "Status", "Op residual", "Explained", "Cosine to leading"];

/** Weight-diff view: the per-writer report `tenet recover` stores in `provenance["x-recovery"]`. */
export function RecoveryView({ report }: { report: Recovery | undefined }) {
  if (!report) return <p className="empty">This file's provenance carries no weight-diff recovery report.</p>;
  if (!report.writers?.length) return <p className="empty">The recovery report lists no writer rows.</p>;
  return (
    <>
      <p className="muted">
        Recovery {report.status} · {report.unchanged_writers} unchanged writers · {report.scope}
      </p>
      <div className="table-wrap"><table className="table">
        <thead>
          <tr>
            {RECOVERY_COLUMNS.map((h) => (
              <th key={h}>{h}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {report.writers.map((r) => (
            <tr key={r.name}>
              <td className="mono">{r.name}</td>
              <td>{r.site}</td>
              <td>{r.layer}</td>
              <td>{r.rank}</td>
              <td>{r.status}</td>
              <td>{fmt(r.op_residual)}</td>
              <td>{fmt(r.explained_fraction)}</td>
              <td>{fmt(r.leading_direction_cosine ?? null)}</td>
            </tr>
          ))}
        </tbody>
      </table></div>
      {report.limitations.length > 0 && (
        <ul className="muted">
          {report.limitations.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      )}
    </>
  );
}

/** Check the job's data against the inspect shape before charting it. */
function CheckedResults({ files, id, selectedSource, onRecover }: {
  files: WorkspaceFile[]; id: string; selectedSource: string; onRecover: () => void;
}) {
  const { job, error, retry } = useJob(id), { client } = useJobs();
  const [result, reread] = useLoad(async () => job?.finished != null ? parseInspectEnvelope(await client.jobResult(id)) : null,
    JSON.stringify([id, job?.attempt, job?.finished]));
  if (!job) return error ? <p>{error} <button onClick={retry}>Retry</button></p> : <p>Loading…</p>;
  const source = baseName(job.argv[1] ?? "");
  const previous = source !== selectedSource;
  const heading = source === CAPTURE
    ? previous ? "Previous direction capture" : "Direction capture results"
    : previous ? `Previous inspection of ${source}` : `Inspection results for ${source}`;
  const concept = baseName(flagValue(job.argv, "--concept") ?? "").replace(/\.json$/, "");
  const digest = result && typeof result !== "string" ? result.runs[0]?.source : "";
  const file = files.find((f) => f.name === source);
  return <div className="inspect-run">
    {typeof result === "string" ? <p className="error">{result} <button onClick={reread}>Retry</button></p> : result &&
      <Results key={JSON.stringify([id, job.attempt])} result={result} heading={heading} nextAction={
        source === CAPTURE ? <Link to={"/extract?" + new URLSearchParams({ concept })}>Extract file</Link> :
        !file || !digest ? <p>The inspected file is missing or has changed.</p> :
        file.behavior_digest !== digest ? <InspectionChanged file={file.name} onRecover={onRecover} /> :
        matchingInspectRunCount(result.runs, digest) === 1 ?
          <Link to={"/tune?" + new URLSearchParams({ file: source, digest, inspection: id })}>Tune layers from this run</Link> :
          <p>Rerun inspection without the duplicate overlay to tune layers.</p>
      } />}
    {result && typeof result !== "string" ? <details>
      <summary>Run details</summary>
      <JobStatus job={job} />
      <Link to={"/runs?" + new URLSearchParams({ job: id })}>View run</Link>
      {source !== CAPTURE && <Identifier label="Steering file" value={source} />}
      <CopyCommand argv={job.argv} />
    </details> : <>
      <JobStatus job={job} />
      <Link to={"/runs?" + new URLSearchParams({ job: id })}>View run</Link>
      <CopyCommand argv={job.argv} />
    </>}
  </div>;
}

interface Option {
  value: string;
  label: string;
  filename?: string;
}

function Select(props: { label: string; value: string; empty: string; options: Option[]; onChange: (v: string) => void }) {
  return (
    <label className="form-row">
      {props.label}
      <select required={props.empty !== "None"} value={props.value} onChange={(e) => props.onChange(e.target.value)}>
        <option value="">{props.empty}</option>
        {props.options.map((o) => (
          <option key={o.value} value={o.value} title={o.filename} aria-label={o.filename}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}

const asList = <T,>(v: T[] | string | null): T[] => (Array.isArray(v) ? v : []);
const loadError = (...vs: unknown[]) => vs.find((v): v is string => typeof v === "string") ?? null;

/** Step 3: measure a steering file layer by layer with `tenet inspect`, run as a job, and chart what it returns. */
export function Inspect() {
  const { submit } = useJobs();
  const { root: ws, error: workspaceError } = useWorkspace();
  const [edits, setForm] = useState<Partial<InspectForm>>({});
  const [jobId, setJobId] = useStoredJob("inspect");
  const { files, initialFile, status, isEmpty, selectFile, clearFileSelection, reload, error: fileError } = useWorkspaceFiles();
  const { models: modelsRaw, servedModel } = useModelOptions();
  const [conceptsRaw, reloadConcepts] = useLoad(() => workspaceApi.concepts(), "concepts");
  const set = (patch: Partial<InspectForm>) => setForm((f) => ({ ...f, ...patch }));

  const concepts = asList(conceptsRaw).flatMap((c) => (isInvalid(c) ? [] : [c]));
  const capturing = edits.source === CAPTURE;
  const sourceName = capturing ? CAPTURE : initialFile;
  const source = files.find((f) => f.name === sourceName);
  const [manifest, retryManifest] = useLoad(async () => {
    if (!source) return null;
    const { manifest } = await workspaceApi.file(source.name);
    if (source.behavior_digest && manifest.digests?.behavior_digest !== source.behavior_digest) throw new Error("The steering file changed.");
    return manifest;
  }, JSON.stringify([sourceName, source?.behavior_digest]));
  const model = preferredModel(source, modelsRaw, servedModel);
  const matched = manifest && typeof manifest !== "string" ? boundConcept(manifest, concepts) : "";
  const form = { ...emptyForm, model: model ?? "", concept: (sourceName === CAPTURE ? concepts.find((c) => c.track === "behavior")?.name : matched) || "", ...edits, source: sourceName };
  const [example, setExample] = useState("0");
  const concept = concepts.find((c) => c.name === form.concept);
  const labels = fileLabels(files.map((f) => f.name));
  const fileOptions = files.map(({ name }) => ({ value: name, label: labels.get(name)!, filename: name }));
  const revision = asList(modelsRaw).find((m) => m.name === form.model)?.revision;
  const conceptSelect = <Select
    label="Concept"
    value={form.concept}
    empty="Choose…"
    onChange={(v) => set({ concept: v, refusalOpenings: "" })}
    options={concepts.map((c) => ({ value: c.name, label: shortName(c.title) }))}
  />;
  const unresolved = concept && (concept.counts.positive === null || concept.counts.negative === null);
  const problem = formProblem(form, ws) || unresolved || (concept?.track === "refusal" && !form.refusalOpenings.trim());
  const argv = [...inspectArgv(form, ws, concept), "--json"];

  const pickSource = (name: string) => {
    if (name !== CAPTURE) selectFile(name);
    setForm(({ prompt }) => ({ prompt: prompt ?? emptyForm.prompt, source: name }));
  };
  const recoverSource = () => {
    clearFileSelection();
    setForm(({ prompt }) => ({ prompt: prompt ?? emptyForm.prompt }));
  };
  const setOverlay = (i: number, v: string) => {
    const next = [...form.overlays];
    next[i] = v;
    set({ overlays: next.filter(Boolean).slice(0, 2) });
  };
  const toggleReference = (name: string, on: boolean) =>
    set({ references: on ? [...form.references, name] : form.references.filter((r) => r !== name) });
  const run = async () => {
    const created = await submit(argv, `inspect ${form.source}`);
    if (created) setJobId(created.id);
  };

  return (
    <div className="page inspect-page">
      <BuildSteps current="inspect" selectedFile={source ?? null} />
      <section className="section">
        <h2>{capturing ? "Capture a new direction" : "Inspect a steering file"}</h2>
        {loadError(sourceName !== CAPTURE && fileError, modelsRaw, conceptsRaw, manifest) && <p className="error">{loadError(sourceName !== CAPTURE && fileError, modelsRaw, conceptsRaw, manifest)} <button onClick={() => { reload(); retryManifest(); reloadConcepts(); }}>Retry</button></p>}
        {status === "loading" && <p role="status">Reading steering files…</p>}
        {isEmpty && !capturing && <SteeringFileEmptyState refresh={reload} />}
        {(capturing || files.length > 0) && <TaskForm label="Inspect" onSubmit={() => { if (!problem) return run(); }}>
          {!capturing && <Select
            label="Source"
            value={form.source}
            empty="Choose…"
            onChange={pickSource}
            options={fileOptions}
          />}
          {files.length > 0 && <details>
            <summary>Full filenames</summary>
            <ul className="inspect-filenames">
              {fileOptions.map(({ value, label }) => <li key={value}><strong>{label}</strong> · {value}</li>)}
            </ul>
          </details>}
          {(model && source || matched && concept) && <div className="actions">
            {model && source && <Chip>Base model {shortName(model)}</Chip>}
            {matched && concept && <Chip>Concept {shortName(concept.title)}</Chip>}
          </div>}
          {(!source || !model) && <Select
            label="Base model"
            value={form.model}
            empty="Choose…"
            onChange={(v) => set({ model: v })}
            options={asList(modelsRaw).map((m) => ({ value: m.name, label: shortName(m.name) }))}
          />}
          {!matched && conceptSelect}
          {Array.isArray(conceptsRaw) && !concepts.length && <Link to="/concept">Choose a concept</Link>}
          {unresolved && <p>This concept requires external resolution. Choose an inline or bundled concept.</p>}
          {!unresolved && concept?.track === "refusal" && (
            <label className="form-row">
              Verified openings
              <textarea required rows={2} placeholder="One per line" ref={(el) => { el?.setCustomValidity(form.refusalOpenings.trim() ? "" : "Enter a verified opening."); }} value={form.refusalOpenings} onChange={(e) => set({ refusalOpenings: e.target.value })} />
            </label>
          )}
          <details>
            <summary>Token-level example</summary>
            <div className="form">
              <label>Example prompt<select value={example} onChange={(e) => {
                setExample(e.target.value); if (e.target.value !== "custom") set({ prompt: EXAMPLE_PROMPTS[Number(e.target.value)]! });
              }}>{["Autumn poem", "Rainbow explanation", "Dog names"].map((name, i) => <option key={name} value={i}>{name}</option>)}<option value="custom">Custom</option></select></label>
              <label className="form-row">Prompt<textarea rows={2} value={form.prompt} onChange={(e) => { setExample("custom"); set({ prompt: e.target.value }); }} /></label>
            </div>
          </details>
          <details>
            <summary>Advanced</summary>
            <div className="form">
              {source && <Identifier label="Steering file" value={source.name} />}
              {revision && <Identifier label="Model revision" value={revision} />}
              {matched && conceptSelect}
              <label className="form-row">
                Layer (0-based)
                <input placeholder="Last layer" type="number" min="0" step="1" value={form.layer} onChange={(e) => set({ layer: e.target.value })} />
              </label>
              {[0, 1].map((i) => (
                <Select
                  key={i}
                  label={`Overlay ${i + 1} (optional)`}
                  value={form.overlays[i] ?? ""}
                  empty="None"
                  onChange={(v) => setOverlay(i, v)}
                  options={fileOptions.filter((o) => o.value !== sourceName && !form.overlays.some((v, index) => index !== i && v === o.value) &&
                    (!form.model || !files.find((f) => f.name === o.value)?.binding?.source?.revision ||
                      preferredModel(files.find((f) => f.name === o.value), modelsRaw) === form.model))}
                />
              ))}
              <div className="form" role="group" aria-label="References">
                <p>Reference directions</p>
                {files.length === 0 && <span className="muted">No steering files in the workspace.</span>}
                {fileOptions.map(({ value, label }) => (
                  <label key={value} className="form-row inspect-filenames" title={value}>
                    <input
                      type="checkbox"
                      aria-label={value}
                      checked={form.references.includes(value)}
                      onChange={(e) => toggleReference(value, e.target.checked)}
                    />
                    {label}
                  </label>
                ))}
              </div>
            </div>
          </details>
          {workspaceError && <p className="error">Workspace configuration unavailable.</p>}
          <div className="actions"><button type="submit" className="primary" disabled={!ws || status === "loading" || conceptsRaw === null || modelsRaw === null || !!unresolved || !!source && (!manifest || typeof manifest === "string")}>Inspect {sourceName === CAPTURE ? "capture" : "file"}</button>
            <CopyCommand argv={problem || (source && (!manifest || typeof manifest === "string")) ? [] : argv} /></div>
        </TaskForm>}
        {status !== "loading" && <button type="button" onClick={() => pickSource(capturing ? "" : CAPTURE)}>
          {capturing ? "Back to steering files" : "Capture a new direction"}
        </button>}
      </section>
      {manifest && typeof manifest !== "string" && manifest.provenance?.["x-recovery"] &&
        <details><summary>Weight recovery</summary><RecoveryView report={manifest.provenance["x-recovery"]} /></details>}
      {jobId && <CheckedResults files={files} id={jobId} selectedSource={sourceName} onRecover={recoverSource} />}
    </div>
  );
}

export default Inspect;
