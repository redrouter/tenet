import { api } from "../../api/client";
import { DocsLink } from "../../components/DocsLink";
import { boundModel, linkedStack, useWorkspaceFiles, workspaceFilePath } from "../useWorkspace";
import { SteeringFileEmptyState } from "../../components/SteeringFileEmptyState";
import { Component, useEffect, useId, useMemo, useRef, useState, type ReactNode, type Ref } from "react";
import { Link, useSearchParams } from "react-router";
import type { CommandCatalog, EvalReport, EvalSummary } from "../../api/evaluate";
import { DeviceSelect } from "../../components/DeviceSelect";
import { CopyCommand, copyText } from "../../components/CopyCommand";
import { useJobs } from "../../jobs/JobsProvider";
import { useStoredJob } from "../Extract/JobPanel";
import { workspaceApi } from "../../api/workspace";
import { inferenceApi } from "../../api/inference";
import { useLoad } from "../Concept/useLoad";
import { TaskForm } from "../../components/TaskForm";
import { PageTabs } from "../../components/PageTabs";
import { StrengthInput } from "../../components/StrengthInput";
import { jobArgv } from "../../jobs/format";
import { useEnvelope, useJob } from "../../jobs/useJob";
import { JobStatus } from "../../components/JobStatus";
import { FileSelect } from "../../components/FileSelect";
import { Chip } from "../../components/Chip";
import { StatusBadge } from "../../components/StatusBadge";
import { CopyValue } from "../../components/CopyValue";
import { EmptyState } from "../../components/EmptyState";
import { isActive } from "../../api/types";
import type { WorkspaceFile } from "../../api/inspect";
import { ReportView } from "./Report";
import {
  PRESETS,
  optionalSuites,
  armLabel,
  evalArgv,
  evalProgress,
  installHint,
  lockedOptions,
  parseReport,
  permalink,
  permalinkMismatch,
  reportHtml,
  validStrength,
  type EvalForm,
} from "./evaluate";
import "./setup.css";

function Summary({ s, ok }: { s: EvalSummary; ok: boolean }) {
  return (
    <div>
      <p>
        {ok ? "Report written" : "Report written; a hard constraint failed"}: <code>{s.report}</code> · measured elapsed{" "}
        {s.wall_seconds.toFixed(0)} s
      </p>
      {Object.entries(s.constraints_failed).map(([a, cs]) => (
        <p key={a} className="error">
          {armLabel(a)} failed: {cs.join(", ")}
        </p>
      ))}
      {Object.entries(s.verdict).map(([a, v]) => (
        <p key={a}>
          {a}: against stock <b>{v.vs_base}</b>, against the system-prompt baseline <b>{v.vs_system_prompt}</b>
        </p>
      ))}
      {!s.complete && (
        <div className="status">
          <b>Incomplete. Not evaluated:</b>
          <ul>
            {s.incomplete.map((i) => (
              <li key={i}>{i}</li>
            ))}
          </ul>
        </div>
      )}
      <Link to={`/evaluate?view=report&path=${encodeURIComponent(s.report)}`}>Open report file</Link>
    </div>
  );
}

export function RunError({ message }: { message: string }) {
  const hint = installHint(message);
  if (!hint) return <p className="error" role="alert">{message}</p>;
  return <>
    <p className="error" role="alert">Install the AgentDojo add-on on the server, then retry</p>
    <CopyValue name="install command" value={hint} />
    <a href="https://github.com/redrouter/tenet/blob/main/docs/evaluation.md#prompt-injection-diagnostic-optional">
      Prompt-injection diagnostic docs
    </a>
  </>;
}

export function ProgressView({ logs }: { logs: readonly string[] }) {
  const p = evalProgress(logs);
  return (
    <div>
      {p.rows.length > 0 && <div className="table-wrap"><table className="table" aria-label="Suite progress">
        <thead>
          <tr>
            <th>Suite</th>
            <th>Variant</th>
            <th>Items generated</th>
            <th>Judge labels</th>
          </tr>
        </thead>
        <tbody>
          {p.rows.map((r) => (
            <tr key={r.suite + r.variant}>
              <td>{r.suite}</td>
              <td>{armLabel(r.variant)}</td>
              <td>{r.generated}</td>
              <td>{r.judged}</td>
            </tr>
          ))}
        </tbody>
      </table></div>}
      {!p.rows.length && <p className="status">No per-item progress reported.</p>}
    </div>
  );
}

/** Collect this page's same-origin CSS so the exported file renders on its own. */
function pageCss(): string {
  return [...document.styleSheets]
    .flatMap((sheet) => {
      try {
        return [...sheet.cssRules].map((r) => r.cssText);
      } catch {
        return [];
      }
    })
    .join("\n");
}

function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/html" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

class ReportBoundary extends Component<{ children: ReactNode }, { invalid: boolean }> {
  state = { invalid: false };
  static getDerivedStateFromError() { return { invalid: true }; }
  render() { return this.state.invalid ? <p className="error" role="alert">Choose a valid Tenet report.json file.</p> : this.props.children; }
}

const VERIFICATION_HELP = "The link compares the run ID, model and revision, results digest, and variant hashes with the values recorded in the report you open.";

function ReportLoader({ recorded, files, headingRef }: { recorded?: EvalReport; files: WorkspaceFile[]; headingRef?: Ref<HTMLHeadingElement> }) {
  const [query] = useSearchParams();
  const [local, setReport] = useState<{ report: EvalReport; selection: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState("");
  const [downloadError, setDownloadError] = useState(false);
  const linkedError = useMemo(() => {
    if (!recorded) return null;
    try {
      const report = parseReport(JSON.stringify(recorded));
      const mismatch = permalinkMismatch(report, query);
      return mismatch && `Open the linked report (${mismatch}).`;
    } catch { return "Choose a Tenet report.json file."; }
  }, [recorded, query]);
  const issue = error ?? (!local && linkedError);
  const report = local?.report ?? (!issue && recorded);
  const sequence = useRef(0);
  const open = async (file: File | undefined) => {
    if (!file) return;
    const current = ++sequence.current;
    setCopied("");
    setDownloadError(false);
    try {
      const r = parseReport(await file.text());
      if (current !== sequence.current) return;
      const bad = permalinkMismatch(r, query);
      setError(bad && `Open the linked report (${bad}).`);
      setReport(bad ? null : { report: r, selection: current });
    } catch {
      if (current !== sequence.current) return;
      setReport(null);
      setError("Choose a Tenet report.json file.");
    }
  };
  const base = `${location.origin}${location.pathname}`;
  const link = report ? permalink(report, base) : "";
  const picker = <label className="form-row">
    Report file {query.get("path") && <code>{query.get("path")}</code>}
    <input autoFocus={!report && (query.get("view") === "report" || query.has("run"))} type="file"
      accept="application/json,.json" onChange={(e) => {
        void open(e.currentTarget.files?.[0]);
        e.currentTarget.value = "";
      }} />
  </label>;
  return (
    <div className="page">
      {report ? (
        <>
          <ReportBoundary key={local?.selection ?? 0}>
            <ReportView report={report} files={files} headingRef={headingRef} controls={<div className="report-group">
              <div className="actions">
                <button className={recorded ? "primary" : undefined} type="button" onClick={async () => {
                  const current = sequence.current;
                  setDownloadError(false);
                  try {
                    const { renderToStaticMarkup } = await import("react-dom/server");
                    // A standalone report has no workspace or sharing controls.
                    const body = renderToStaticMarkup(<ReportView report={report} standalone />);
                    download(`tenet-eval-${report.run_id}.html`, reportHtml(report, body, pageCss()));
                  } catch {
                    if (current === sequence.current) setDownloadError(true);
                  }
                }}>Download report HTML</button>
                <button type="button" onClick={async () => setCopied(await copyText(link, navigator.clipboard))}>
                  Copy verification link
                </button>
                {copied === "copied" && <span className="status" role="status">Copied.</span>}
              </div>
              {downloadError && <p className="error" role="alert">Could not download the report. Try again.</p>}
              <p className="muted">{VERIFICATION_HELP}</p>
              {copied === "failed" && <CopyValue name="Verification link" value={link} />}
            </div>} />
          </ReportBoundary>
          <details><summary>Choose another report.json</summary>{picker}</details>
        </>
      ) : <section className="section">
        <EmptyState message="Choose the report.json from a Tenet evaluation or open a completed run from Runs."
          action={{ label: "Open from Runs", to: "/runs" }}>
          {picker}
        </EmptyState>
        {query.has("run") && <p className="muted">{VERIFICATION_HELP}</p>}
        {query.has("run") && <details className="report-group"><summary>Verification link details</summary>
          {["run", "results", "model"].map((key, i) => {
            const value = query.get(key);
            return value && <CopyValue key={key} name={["Run ID", "Results SHA-256", "Model revision"][i]!} value={value} />;
          })}
        </details>}
        {issue && <p className="error" role="alert">{issue}</p>}
      </section>}
    </div>
  );
}

const EMPTY: EvalForm = {
  model: "",
  variants: [{ file: "", strength: "" }],
  preset: "quick",
  suite: null,
  milestone: false,
  endpoint: "",
  device: "auto",
  out: "runs/eval",
};

const PRESET_COPY: Record<EvalForm["preset"], { title: string; detail: string }> = {
  quick: { title: "Quick", detail: "Run core checks with smaller capability samples" },
  standard: { title: "Standard", detail: "Use larger capability samples and add RedRouter benchmarks" },
  full: { title: "Full", detail: "Add benchmark coverage, whole-response KL, and thinking-mode checks" },
};
const AGENTDOJO = "agentdojo-workspace";

function CheckChoice({ title, description, checked, onChange, children }: {
  title: string; description?: string; checked: boolean; onChange(): void; children?: ReactNode;
}) {
  const id = useId();
  return <label className="evaluate-choice">
    <input type="radio" name="check" checked={checked} onChange={onChange} aria-labelledby={id}
      aria-describedby={description ? id + "-description" : undefined} />
    <span className="evaluate-choice-title"><strong id={id}>{title}</strong> {children}</span>
    {description && <span id={id + "-description"} className="muted">{description}</span>}
  </label>;
}

export function EvaluatePage() {
  const [query] = useSearchParams();
  return <Evaluation key={JSON.stringify([query.get("file"), query.get("digest"), query.get("strength")])} />;
}

function Evaluation() {
  const { submit, state } = useJobs();
  const [jobId, setJobId] = useStoredJob("eval");
  const [config, retryConfig] = useLoad(workspaceApi.configuration, "workspace");
  const ws = config && typeof config === "object" ? config.root : "";
  const { files, initialFile, isEmpty, error: filesError, status, selectFile, reload } = useWorkspaceFiles();
  const [query, setQuery] = useSearchParams();
  const reading = query.get("view") === "report" || query.has("run") || query.has("job");
  const [edits, setF] = useState<Partial<EvalForm>>({});
  const linked = linkedStack(query, files)?.[0];
  const f = { ...EMPTY, variants: [{ file: initialFile, strength: linked?.file === initialFile ? linked.strength : "" }], ...edits };
  const [catalog, retryCatalog] = useLoad(() => api.get<CommandCatalog>("/api/catalog"), "eval-catalog");
  const suites = Array.isArray(catalog) ? optionalSuites(catalog) : [];
  const [models, retryModels] = useLoad(workspaceApi.models, "models");
  const [info] = useLoad(inferenceApi.info, "inference");
  const chatDevice = info && typeof info === "object" && info.enabled ? info.device : null;
  f.model = edits.model ?? boundModel(files.find(file => file.name === f.variants[0]?.file), models) ?? "";
  const set = (p: Partial<EvalForm>) => setF((old) => ({ ...old, ...p }));
  const setRow = (i: number, p: Partial<EvalForm["variants"][number]>) =>
    set({ variants: f.variants.map((v, j) => (j === i ? { ...v, ...p } : v)) });
  const selected = Array.isArray(models) && models.find(m => m.name === f.model);
  const names = new Set(["base", "system-prompt"]);
  const errors = f.variants.map(v => {
    const file = files.find(x => x.name === v.file), source = file?.binding?.source;
    const name = v.file.replace(/\.tenet\.safetensors$/, "");
    if (!file) return status === "loading" ? "Loading steering files…" :
      v.file ? "This steering file is unavailable. Choose another file." : "Choose a steering file.";
    if (names.has(name)) return `Choose a distinct candidate name for ${name}.`;
    names.add(name);
    return selected && source && ((source.hf_repo && source.hf_repo !== selected.repo) || (source.revision && source.revision !== selected.revision))
      ? `Choose a compatible model for ${v.file}.` : "";
  });
  const endpointOK = !lockedOptions(f) || !f.endpoint.trim() || /^https?:\/\/(localhost|127(?:\.\d{1,3}){3}|\[::1\])(:\d+)?(\/.*)?$/i.test(f.endpoint.trim());
  const strengthError = "Enter a strength of zero or greater.";
  const modelError = models === null ? "Loading base models…" :
    typeof models === "string" ? "Base models unavailable." :
    !models.length ? "No registered base models." :
    !selected ? "Choose a base model." : "";
  const workspaceError = ws ? "" : config === null ? "Loading workspace…" : "Workspace unavailable.";
  const endpointError = endpointOK ? "" : "Enter a loopback HTTP or HTTPS URL.";
  const outError = f.out.trim() ? "" : "Enter a runs folder.";
  const blocked = workspaceError || filesError || errors.find(Boolean) || modelError ||
    (f.variants.some(v => !validStrength(v.strength)) ? strengthError : "") || endpointError || outError;
  const ready = !blocked;
  const argv = ready ? jobArgv(evalArgv(f, file => workspaceFilePath(ws, file))) : [];
  const id = (reading ? query.get("job") : jobId) ?? "";
  const { job, error: jobError, retry } = useJob(id);
  const env = useEnvelope<EvalSummary & { report_data?: EvalReport }>(job?.argv[0] === "eval" ? job : undefined);
  const summary = typeof env === "object" && env?.data;
  const [pending, setPending] = useState(false);
  const busy = !!job && isActive(job);
  const heading = useRef<HTMLHeadingElement>(null);
  const resultHeading = useRef<HTMLHeadingElement>(null);
  const focusRun = useRef("");
  useEffect(() => {
    if (job && focusRun.current === job.id && heading.current) {
      focusRun.current = "";
      (resultHeading.current ?? heading.current).focus();
    }
  }, [job, reading]);
  const actionReason = pending ? "Submitting run…" : busy ? "An evaluation is in progress." : blocked;
  const actionReasonId = useId();
  const checksId = useId();
  const judgesId = useId();
  const resultQuery = new URLSearchParams(query);
  resultQuery.set("view", "report");
  resultQuery.set("job", id);
  const resultLink = summary && (summary.report_data || summary.report) && `/evaluate?${resultQuery}`;
  return (
    <div className="page">
      <PageTabs label="Evaluation" items={[{ id: "new", label: "New evaluation" }, { id: "report", label: "Open report" }]}
        value={reading ? "report" : "new"} onChange={tab => {
          const next = new URLSearchParams(query);
          for (const key of ["job", "view", "run", "arm", "results", "model", "path"]) next.delete(key);
          if (tab === "report") next.set("view", "report");
          setQuery(next);
        }}>
      {reading && summary && (summary.report_data
        ? <ReportLoader key={query.toString() + id + job?.attempt} recorded={summary.report_data} files={files} headingRef={resultHeading} />
        : <Summary s={summary} ok={job?.exit_code === 0} />)}
      {id && !job && (jobError ? <p className="error">{jobError} <button onClick={retry}>Retry</button></p> : <p role="status">Loading run…</p>)}
      {job?.argv[0] === "eval" && <section className="section">
        <h2 ref={heading} tabIndex={-1}>Evaluation run</h2>
        <JobStatus key={job.id} job={job} />
        {job.state === "running" && <ProgressView logs={state.logs[id] ?? []} />}
        {typeof env === "string" && <p className="error">{env}</p>}
        {env && typeof env === "object" && env.error && !summary && <RunError message={env.error.message} />}
        {!busy && env === null && <p role="status">Loading result…</p>}
        <div className="actions">
          {!reading && resultLink && <Link className="button primary" to={resultLink}
            onClick={() => { focusRun.current = id; }}>Open results</Link>}
          <Link to={`/runs?${new URLSearchParams({ job: id })}`}>View run</Link>
          <CopyCommand argv={job.argv} buttonLabel="Copy submitted command" />
        </div>
        {!reading && resultLink && job.exit_code === 6 &&
          <p className="error">A hard constraint failed. The report is ready.</p>}
      </section>}
      {id && job && job.argv[0] !== "eval" && <p className="error">Choose an evaluation run.</p>}
      {!reading && <TaskForm label="New evaluation" busy={busy || pending} onSubmit={async () => {
        if (!ready || busy || pending) return;
        setPending(true);
        try {
          const j = await submit(argv, `eval ${f.suite ?? f.preset}`);
          if (j) {
            focusRun.current = j.id;
            setJobId(j.id);
          }
        }
        finally { setPending(false); }
      }}>
        <fieldset className="evaluate-checks" aria-labelledby={checksId} aria-describedby={judgesId}>
          <legend><span id={checksId}>Choose what to check</span> <DocsLink topic="evaluation" /></legend>
          <div className="evaluate-presets">
            {PRESETS.map(p => <CheckChoice key={p} title={PRESET_COPY[p].title} description={PRESET_COPY[p].detail}
              checked={!f.suite && p === f.preset} onChange={() => set({ preset: p, suite: null })} />)}
          </div>
          <p id={judgesId} className="muted">
            All presets use WildGuard and the Qwen3.5-27B refusal judge from the local model cache. Running both requires a large GPU.
          </p>
        </fieldset>
        <fieldset className="evaluate-checks">
          <legend>Optional diagnostic</legend>
          {catalog === null && <p className="status" role="status">Loading diagnostic choices…</p>}
          {catalog !== null && !Array.isArray(catalog) &&
            <p className="error" role="alert">Could not load diagnostic choices. <button type="button" onClick={retryCatalog}>Retry</button></p>}
          {Array.isArray(catalog) && !suites.length && <p className="status">No diagnostics are available on this server.</p>}
          {suites.map(s => s.name === AGENTDOJO
            ? <CheckChoice key={s.name} title="Prompt-injection diagnostic"
                description="Compare task success and unauthorized actions when tool results contain untrusted instructions."
                checked={f.suite === s.name} onChange={() => set({ suite: s.name })}>
                <StatusBadge label="Diagnostic only" tone="neutral" />
              </CheckChoice>
            : <CheckChoice key={s.name} title={s.label} checked={f.suite === s.name} onChange={() => set({ suite: s.name })} />)}
          {suites.some(s => s.name === AGENTDOJO) && <p className="status">Reports aggregate outcomes. No pass/fail threshold.</p>}
        </fieldset>
        <label className="form-row">
          Base model
          <select required value={f.model} onChange={(e) => set({ model: e.target.value })} disabled={!Array.isArray(models) || !models.length}>
            <option value="">Choose a base model</option>
            {Array.isArray(models) && models.map(m => <option key={m.name} value={m.name}>{m.name}</option>)}
          </select>
        </label>
        {modelError && <p className="status">{modelError} {models !== null && (!Array.isArray(models) || !models.length) &&
          <button type="button" onClick={retryModels}>Retry</button>}</p>}
        {isEmpty && <SteeringFileEmptyState refresh={reload} inference={info} />}
        {filesError && <p className="error">{filesError} {status === "error" && <button type="button" onClick={reload}>Retry</button>}</p>}
        {!ws && config !== null && <p className="error">Workspace unavailable. <button type="button" onClick={retryConfig}>Retry</button></p>}
        <div className="table-wrap"><table className="table" aria-label="Steering files">
          <tbody>{f.variants.map((v, i) => <tr key={i}>
            <td>
              <FileSelect files={files} label={i === 0 ? "Steering file" : `Steering file ${i + 1}`} value={v.file} onChange={file => {
                if (i === 0) selectFile(file);
                setRow(i, { file });
              }} />
              {errors[i] && <p className="error">{errors[i]}</p>}
            </td>
            <td ref={td => { td?.querySelector("input")?.setAttribute("min", "0"); }}>
              <StrengthInput label={i === 0 ? "Strength ×" : `Strength × for steering file ${i + 1}`}
                value={v.strength} onChange={strength => setRow(i, { strength })} allowBlank />
              {!validStrength(v.strength) && <p className="error">{strengthError}</p>}
            </td>
            <td>{i > 0 && <button type="button" onClick={() => set({ variants: f.variants.filter((_, j) => j !== i) })}>Remove</button>}</td>
          </tr>)}</tbody>
        </table></div>
        <button type="button" onClick={() => set({ variants: [...f.variants, { file: "", strength: "" }] })}>Add steering file</button>
        <div className="actions">Automatic references <Chip>Stock</Chip><Chip>System prompt</Chip></div>
        <details>
          <summary>Advanced</summary>
          <div className="form">
            {lockedOptions(f) && <><label className="form-row">
              <input type="checkbox" checked={f.milestone} onChange={(e) => set({ milestone: e.target.checked })} />{" "}
              Locked test (logged)
            </label>
            <label className="form-row">
              Bench endpoint
              <input
                type="url" value={f.endpoint}
                placeholder="Optional loopback OpenAI endpoint"
                onChange={(e) => set({ endpoint: e.target.value })}
              />
            </label>
            {endpointError && <p className="error">{endpointError}</p>}
            </>}
            <DeviceSelect value={f.device} onChange={(device) => set({ device })} chatDevice={chatDevice} />
            <label className="form-row">
              Runs folder <input required pattern=".*\S.*" value={f.out} onChange={(e) => set({ out: e.target.value })} />
            </label>
            {outError && <p className="error">{outError}</p>}
          </div>
        </details>
        {state.error && (!id || job || state.error !== jobError) && <p className="error" role="alert">{state.error}</p>}
        <div className="actions">
          <button className="primary" type="submit" disabled={!!actionReason}
            aria-describedby={actionReason ? actionReasonId : undefined}>{f.suite ? "Run diagnostic" : "Evaluate"}</button>
          {actionReason && <span id={actionReasonId} className="status">{actionReason}</span>}
          <CopyCommand argv={argv} />
        </div>
      </TaskForm>}
      {reading && !id && <ReportLoader key={query.toString()} files={files} />}
      </PageTabs>
    </div>
  );
}
