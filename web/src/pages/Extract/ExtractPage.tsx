import { preferredModel, useModelOptions, useWorkspaceFiles } from "../useWorkspace";
import { Link, useSearchParams } from "react-router";
import { useCallback, useId, useState } from "react";
import { PageTabs } from "../../components/PageTabs";
import { BuildSteps } from "../../components/BuildSteps";
import { TaskForm } from "../../components/TaskForm";
import { workspaceApi, type ConceptDoc, type ExtractResult } from "../../api/workspace";
import { DeviceSelect } from "../../components/DeviceSelect";
import { CopyCommand } from "../../components/CopyCommand";
import { InfoTip } from "../../components/InfoTip";
import type { VerifiedOutput } from "../../components/FileReceipt";
import { useJobs } from "../../jobs/JobsProvider";
import { useLoad } from "../Concept/useLoad";
import { groupConcepts } from "../Concept/concepts";
import { FileDetailView } from "./FileSummary";
import { JobPanel, useStoredJob } from "./JobPanel";
import { RecoverTab } from "./RecoverTab";
import {
  paramText, checkParam, defaultOut, extractArgv, methodBlocker, validLayers, validOut,
  type ExtractForm,
} from "./extract";

function ConceptOptions({ label, concepts }: { label: string; concepts: ConceptDoc[] }) {
  if (!concepts.length) return null;
  return (
    <optgroup label={label}>
      {concepts.map((c) => <option key={c.name} value={c.name}>{c.title}</option>)}
    </optgroup>
  );
}

const EMPTY: ExtractForm = { concept: "", method: "", model: "", out: "", device: "auto", seed: 0, layers: "", positions: "", params: {} };
const SUFFIX = ".tenet.safetensors";
const MEAN_DESCRIPTION = "Compares the two example groups to find a steering direction";
const METHOD_DESCRIPTIONS: Record<string, string> = {
  easysteer_diffmean: MEAN_DESCRIPTION,
  diff_means: MEAN_DESCRIPTION,
  layerwise_diff_means: "Compares the example groups to find a separate steering direction for each layer.",
  easysteer_pca: "Finds the main pattern in how paired examples differ.",
  clamp: "Limits changes to places where the behavior signal crosses a threshold.",
  writer_site: "Compares how the model processes the two example groups to find where to change its outputs.",
};

function ExtractTab({ files, jobId, setJobId, onVerified }: {
  files: ReturnType<typeof useWorkspaceFiles>["files"];
  jobId: string | null;
  setJobId: (id: string) => void;
  onVerified: (file: VerifiedOutput | null) => void;
}) {
  const filenameId = useId();
  const { submit, state } = useJobs();
  const [failed, setFailed] = useState(false);
  const [catalog, retryMethods] = useLoad(workspaceApi.methods, "methods");
  const { models, servedModel, chatDevice } = useModelOptions();
  const [concepts, retryConcepts] = useLoad(() => workspaceApi.concepts(), "concepts");
  const [workspace, retryWorkspace] = useLoad(() => workspaceApi.configuration(), "workspace");
  const [query] = useSearchParams();
  const [edits, setF] = useState<Partial<ExtractForm>>({});
  const groups = groupConcepts(Array.isArray(concepts) ? concepts : []);
  const available = [...groups.behavior, ...groups.refusal, ...groups.workspace];
  const linkedBase = query.has("model") || query.has("revision");
  const requested = edits.concept ?? query.get("concept") ?? (linkedBase ? "" : available.find((c) => c.track === "behavior")?.name);
  const concept = available.find((c) => c.name === requested);
  const methods = Array.isArray(catalog) && concept ? catalog.filter((m) => !methodBlocker(m, concept)) : [];
  const recommended = methods.find((m) => m.name === "easysteer_diffmean") ?? methods[0];
  const method = methods.find((m) => m.name === edits.method) ?? recommended;
  const initialModel = linkedBase ? Array.isArray(models) && models.find((m) => m.name === query.get("model") && m.revision === query.get("revision"))?.name
    : preferredModel(undefined, models, servedModel);
  const defaults = Object.fromEntries(Object.entries(method?.defaults ?? {}).map(([k, v]) => [k, paramText(v)]));
  const f: ExtractForm = {
    ...EMPTY, model: initialModel || "", concept: concept?.name ?? "",
    out: concept && method ? defaultOut(concept.name, method.name) : "",
    positions: method?.positions[0] ?? "", ...edits, method: method?.name ?? "", params: { ...defaults, ...edits.params },
  };
  const set = (patch: Partial<ExtractForm>) => setF((old) => ({ ...old, ...patch }));
  const pickMethod = (method: string) => setF(({ overwrite: _w, params: _p, positions: _t, out: _o, ...old }) => ({ ...old, method }));
  const pickConcept = (concept: string) => setF(({ overwrite: _w, params: _p, positions: _t, out: _o, method: _m, ...old }) => ({ ...old, concept }));
  const paramErrors = Object.entries(method?.parameters ?? {}).flatMap(([k, p]) => {
    const e = checkParam(p, f.params[k] ?? "");
    return e ? [`${k}: ${e}`] : [];
  });
  const model = Array.isArray(models) && models.find((m) => m.name === f.model);
  const collision = files.some((file) => file.name === f.out) && !f.overwrite;
  const stem = f.out.slice(0, -SUFFIX.length);
  function unusedName() {
    let n = 2;
    const candidate = () => `${stem.slice(0, 200 - SUFFIX.length - String(n).length - 1)}-${n}${SUFFIX}`;
    while (files.some((file) => file.name === candidate())) n++;
    set({ out: candidate() });
  }
  const ready = f.model && concept && method && !collision && !paramErrors.length && validOut(f.out) && validLayers(f.layers) && workspace && typeof workspace !== "string";
  const argv = ready ? [...extractArgv({ ...f, workspace: workspace.root, positions: f.positions === method.positions[0] ? "" : f.positions }, method.defaults), "--json"] : [];
  const run = async () => {
    if (!ready) return;
    const job = await submit(argv, `extract ${f.concept} · ${f.method}`);
    setFailed(!job);
    if (job) setJobId(job.id);
  };

  return (
    <>
      <TaskForm label="Create steering file" onSubmit={run}>
        <label className="form-row">
          Behavior
          {typeof concepts === "string" ? <span className="error">Could not list concepts. <button type="button" onClick={retryConcepts}>Retry</button></span> : (
            <select required value={f.concept} onChange={(e) => pickConcept(e.target.value)}>
              <option value="">Choose a behavior</option>
              <ConceptOptions label="Behavior" concepts={groups.behavior} />
              <ConceptOptions label="Refusal" concepts={groups.refusal} />
              <ConceptOptions label="Your concepts" concepts={groups.workspace} />
            </select>
          )}
        </label>
        <label className="form-row">
          Base model
          {typeof models === "string" ? <span className="error">Reload to list models.</span> : (
            <select required value={f.model} onChange={(e) => setF(({ out: _o, overwrite: _w, ...old }) => ({ ...old, model: e.target.value }))}>
              <option value="">Choose a base model</option>
              {models?.map((m) => <option key={m.name} value={m.name}>{m.name}</option>)}
            </select>
          )}
        </label>
        {concepts === null && <p>Loading concepts…</p>}
        {models === null && <p>Loading models…</p>}
        {Array.isArray(concepts) && !available.length && <Link to="/concept">Choose a concept</Link>}
        {catalog === null ? <p>Loading methods…</p> : !Array.isArray(catalog) ? <p>Method catalog unavailable. <button type="button" onClick={retryMethods}>Retry</button></p> :
          recommended ? <div>
            <strong>Recommended method</strong>{" "}
            <InfoTip label="About the recommended method" text="The default uses a method that supports the selected behavior and its examples. You can choose another method in Method settings." />
            <p>{METHOD_DESCRIPTIONS[recommended.name] ?? "Uses the selected behavior’s examples to build a steering file."}</p>
            {method !== recommended && <p className="muted">Using a different method from Method settings.</p>}
          </div> : concept && <p>No eligible methods for this behavior.</p>}
        <div className="form-row">
          <label htmlFor={filenameId}>Output filename</label>
          <div className="actions">
            <input id={filenameId} required aria-describedby={`${filenameId}-suffix ${filenameId}-hint`}
              ref={(el) => el?.setCustomValidity(!stem || validOut(f.out) ? "" : "Use letters, numbers, dots, dashes, or underscores. Start with a letter or number and avoid consecutive dots.")}
              maxLength={200 - SUFFIX.length} value={stem}
              onChange={(e) => set({ out: e.target.value.replace(/\.tenet\.safetensors$/, "") + SUFFIX })} />
            <code id={`${filenameId}-suffix`}>{SUFFIX}</code>
            {collision && <button type="button" onClick={unusedName}>Use a new name</button>}
          </div>
          <span id={`${filenameId}-hint`} className="muted">Saved in workspace files{collision && ". A file already uses this name."}</span>
        </div>
        <details>
          <summary>Method settings</summary>
          {model && <p><code>{model.repo}@{model.revision}</code> · {model.layers} layers</p>}{method && <p>{method.source}</p>}
          <div className="form">
            {method && <label className="form-row">Method<select value={method.name} onChange={(e) => pickMethod(e.target.value)}>
              {methods.map((m) => <option key={m.name} value={m.name}>{m.name} · {m.operation}</option>)}
            </select></label>}
            {Object.entries(method?.parameters ?? {}).map(([k, p]) => (
              <label className="form-row" key={k}>
                {k} <span className="muted">({p.kind === "categorical" ? p.choices.map(paramText).join(" | ") : `${p.kind} ${p.low}..${p.high}${p.log ? ", log" : ""}`}; default {paramText(method?.defaults[k])})</span>
                {p.kind === "categorical" ? (
                  <select value={f.params[k] ?? ""} onChange={(e) => set({ params: { ...f.params, [k]: e.target.value } })}>
                    {p.choices.map((c) => <option key={paramText(c)} value={paramText(c)}>{paramText(c)}</option>)}
                  </select>
                ) : <input type="number" required ref={(el) => el?.setCustomValidity(checkParam(p, f.params[k] ?? "") ?? "")} min={p.low} max={p.high} step={p.kind === "int" ? 1 : "any"} value={f.params[k] ?? ""} onChange={(e) => set({ params: { ...f.params, [k]: e.target.value } })} />}
              </label>
            ))}
            {method && method.positions.length > 1 && (
              <label className="form-row">Token positions <select value={f.positions} onChange={(e) => set({ positions: e.target.value })}>{method.positions.map((p) => <option key={p}>{p}</option>)}</select></label>
            )}
            <label className="form-row">Layers (0-based) <input ref={(el) => el?.setCustomValidity(validLayers(f.layers) ? "" : "Enter comma-separated layer numbers.")} placeholder="Method default" value={f.layers} onChange={(e) => set({ layers: e.target.value })} /></label>
            <DeviceSelect value={f.device ?? "auto"} onChange={(device) => set({ device })} chatDevice={chatDevice} />
            <label className="form-row">Seed <input type="number" value={f.seed} onChange={(e) => set({ seed: Math.trunc(Number(e.target.value)) || 0 })} /></label>
            <label className="form-row"><input type="checkbox" checked={f.overwrite ?? false} onChange={(e) => set({ overwrite: e.target.checked })} /> Overwrite output</label>
          </div>
        </details>
        {workspace === null && <p>Loading workspace…</p>}
        {(typeof workspace === "string" || workspace === undefined) && <p>Workspace unavailable. <button type="button" onClick={retryWorkspace}>Retry</button></p>}
        {failed && <p className="error">{state.error}</p>}
        <div className="actions"><button className="primary" type="submit" disabled={!ready}>Create steering file</button>
          <CopyCommand argv={argv} /></div>
      </TaskForm>
      {jobId && (
        <JobPanel<ExtractResult> id={jobId} savedFile={(r) => ({
          path: r.path, digest: r.behavior_digest, next: "inspect", onVerified,
          runDetails: (detail) => (
            <>
              <p>{r.method} at layers {r.layers.join(", ")} from {r.n_pos} positive and {r.n_neg} negative prompts.</p>
              {r.warnings.map((w) => <p key={w.code + (w.side ?? "")} className="muted">warning: {w.message}</p>)}
              {detail && <FileDetailView detail={detail} />}
            </>
          ),
        })} />
      )}
    </>
  );
}

/** Step 2: extract a steering file from a concept, or recover one from an edited checkpoint. */
export function ExtractPage() {
  const [tab, setTab] = useState<"extract" | "recover">("extract");
  const [query] = useSearchParams();
  const key = query.toString();
  const { files, listedFiles, reload } = useWorkspaceFiles();
  const [extractId, setExtractId] = useStoredJob("extract");
  const [recoverId, setRecoverId] = useStoredJob("recover");
  const jobId = tab === "extract" ? extractId : recoverId;
  const resultKey = JSON.stringify([key, tab, jobId]);
  const [output, setOutput] = useState<{ key: string; file: VerifiedOutput | null }>();
  const onVerified = useCallback((file: VerifiedOutput | null) => {
    setOutput({ key: resultKey, file });
    if (file) reload();
  }, [resultKey, reload]);
  return (
    <div className="page">
      <BuildSteps current="extract" files={files} selectedFile={output?.key === resultKey ? output.file : jobId ? null : undefined} />
      <PageTabs<typeof tab> label="Creation" value={tab} onChange={setTab}
        items={[{ id: "extract", label: "Extract" }, { id: "recover", label: "Recover from checkpoints" }]}>
        {tab === "extract" ? <ExtractTab key={key} files={listedFiles} jobId={extractId} setJobId={setExtractId} onVerified={onVerified} /> :
          <RecoverTab jobId={recoverId} setJobId={setRecoverId} onVerified={onVerified} />}
      </PageTabs>
    </div>
  );
}
