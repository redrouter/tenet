import { isInvalid, workspaceApi, type ConceptDoc, type Manifest } from "../../api/workspace";
import { useLoad } from "../Concept/useLoad";
import { InputPicker } from "../../components/InputPicker";
import { TaskForm } from "../../components/TaskForm";
import { PageTabs } from "../../components/PageTabs";
import { BuildSteps } from "../../components/BuildSteps";
import { SteeringFileEmptyState } from "../../components/SteeringFileEmptyState";
import { FileReceipt, type VerifiedOutput } from "../../components/FileReceipt";
import { useEnvelope, useJob } from "../../jobs/useJob";
import { flagValue } from "../Export/jobs";
import { RequiredChoice, useInputs } from "./fields";
import { DocsLink } from "../../components/DocsLink";
import { InfoTip } from "../../components/InfoTip";
import { DOCS_BASE, docs } from "../../docs";
import { isActive } from "../../api/types";
import { SweepDetails, SweepView } from "./SweepView";
import { Link, useSearchParams } from "react-router";
import { matchingInspectRunCount, type WorkspaceFile } from "../../api/inspect";
import { boundConcept, boundModel, useModelOptions, useWorkspace, useWorkspaceFiles } from "../useWorkspace";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import type { OperatingPoints, SimilarityResult, TuneResult, TunedManifest } from "../../api/tune";
import { LineChart, type LineSeries } from "../../charts";
import { DeviceSelect } from "../../components/DeviceSelect";
import { CopyCommand } from "../../components/CopyCommand";
import { useJobs } from "../../jobs/JobsProvider";
import { useStoredJob } from "../Extract/JobPanel";
import { baseName, outPath, validOut } from "../Extract/extract";
import { InspectionChanged } from "../Inspect/InspectionChanged";
import { CommandJob, FileSelect, JobDetails, useManifest } from "./CommandJob";
import {
  layerEdits,
  layerScales,
  similaritySeries,
  scoreUnits,
  sweepArgv,
  sweepProblem,
  sweepRetry,
  tunedName,
  type SweepForm,
} from "./tune";

const EMPTY_SWEEP: SweepForm = {
  file: "",
  model: "",
  prompts: "",
  doses: "0 0.5 1 1.5 2",
  tokenIds: "",
  defaultTarget: "",
  conservativeTarget: "",
  direction: "",
  neutral: "",
  apply: "default",
  longPrompts: "4",
  longLimit: "512",
  longBudget: "0",
  klBudget: "",
  lengthBudget: "",
  degenerateBudget: "",
  device: "auto",
  out: "",
};

type TabProps = { ws: string; files: WorkspaceFile[]; initialFile: string; choose: (name: string) => void; runsRoot?: string | undefined };
type OnVerified = (file: VerifiedOutput | null) => void;
type Stored = TunedManifest & { provenance?: { derived_from?: { behavior_digest: string; relation: string }[] } };
const evalFile = (file: string, digest: string) => "/evaluate?" + new URLSearchParams({ file, digest });

function SweepTab({ ws, files, initialFile: file, choose, onVerified }: TabProps & { onVerified: OnVerified }) {
  const digest = files.find((f) => f.name === file)?.behavior_digest;
  const [m, retry] = useLoad(async () => {
    if (!file) return null;
    const { manifest } = await workspaceApi.file(file);
    if (digest && manifest.digests?.behavior_digest !== digest) throw new Error("The file changed. Choose it again.");
    return manifest as Stored;
  }, JSON.stringify([file, digest]));
  const [jobId, setJobId] = useStoredJob("tune-sweep");
  const [choice, setChoice] = useState<string>();
  const [setupVersion, setSetupVersion] = useState(0);
  const [catalog, retryConcepts] = useLoad(workspaceApi.concepts, "concepts");
  const concepts = Array.isArray(catalog) ? catalog.filter((c): c is ConceptDoc => !isInvalid(c)) : [];
  const name = choice ?? (m && typeof m !== "string" ? boundConcept(m, concepts) : "") ?? "";
  const concept = concepts.find((c) => c.name === name);
  const cal = m && typeof m !== "string" ? m.calibration : null;
  const original = m && typeof m !== "string" ? m.provenance?.derived_from?.slice().reverse().find((p) => p.relation === "calibration") : null;
  const parent = original && files.find((f) => f.behavior_digest === original.behavior_digest);
  const strengths = m && typeof m !== "string" ? m.ops.map((op) => op.strength) : [];
  const first = strengths[0];
  const sharedStrength = first && strengths.every((s) => s.default === first.default && s.unit === first.unit) ? first : undefined;
  return <div className="tune-task">
    <div className="form">
      <p>Test a range of strengths on your prompts and save a copy at the strength that meets your settings.</p>
      <FileSelect label="Steering file" value={file} files={files} onChange={choose} />
    </div>
    {typeof m === "string" ? <p className="error">{m} <button onClick={retry}>Retry</button></p> :
      !m ? file && <p>Reading steering file…</p> : (cal?.operating_points || cal?.["x-requested"]) ? <section className="section">
        <h2>Stored calibration</h2>
        <SweepView cal={cal} retained={sharedStrength} />
        <details><summary>Run details</summary>
          <p>{m.ops.map((o) => o.id + " default " + o.strength.default + " " + (o.strength.unit ?? "")).join(" · ")}</p>
          <SweepDetails cal={cal} />
        </details>
        {digest && <Link to={evalFile(file, digest)}>Evaluate file</Link>}{" "}
        {parent ? <button onClick={() => choose(parent.name)}>Choose original</button> : <Link to="/extract">Extract original</Link>}
      </section> : !sharedStrength || sharedStrength.default <= 0 ?
        <p>Sweeps require a shared positive default strength and unit across operations.</p> :
        typeof catalog === "string" ? <p>{catalog} <button onClick={retryConcepts}>Retry</button></p> :
        <SweepSetup key={setupVersion} {...{ file, files, ws, concept, concepts, setJobId, jobId, onVerified }} chooseConcept={setChoice}
          conceptField={<label>Concept<select required value={name} onChange={(e) => {
            setChoice(e.target.value);
            setSetupVersion((version) => version + 1);
          }}>
            <option value="">Choose a concept</option>{concepts.map((c) => <option key={c.name} value={c.name}>{c.title}</option>)}
          </select></label>} />}
  </div>;
}

function SweepSetup({ file, files, ws, concept, concepts, chooseConcept, conceptField, jobId, setJobId, onVerified }: {
  file: string; files: WorkspaceFile[]; ws: string; concept: ConceptDoc | undefined; conceptField: React.ReactNode;
  concepts: ConceptDoc[]; chooseConcept(name: string): void;
  jobId: string | null; setJobId(id: string): void; onVerified: OnVerified;
}) {
  const { submit } = useJobs();
  const { models, chatDevice } = useModelOptions();
  const inputs = useInputs();
  const [edits, setEdits] = useState<Partial<SweepForm>>({});
  const [targets, setTargets] = useState(false);
  const prefix = useId();
  const heading = useRef<HTMLHeadingElement>(null);
  const previousStage = useRef(targets);
  useEffect(() => {
    if (targets !== previousStage.current) heading.current?.focus();
    previousStage.current = targets;
  }, [targets]);
  const model = boundModel(files.find((f) => f.name === file), models);
  const f = { ...EMPTY_SWEEP, file, model: model ?? "", out: tunedName(file, "calibrated"), ...edits };
  if (concept?.track === "behavior" && edits.neutral === undefined) f.neutral = inputs.entries.find((e) =>
    e.kind === "prompt-list" && e.source === "bundled" && e.language === concept.language && e.value !== f.prompts)?.value ?? "";
  const problem = concept && sweepProblem(f, concept);
  const change = (key: keyof SweepForm, value: string) => setEdits((old) => ({ ...old, [key]: value }));
  const outputOK = validOut(f.out) && !files.some((item) => item.name === f.out);
  const field = (key: keyof SweepForm, label: string, { type = "number", min, max, step = "any", tip, help }: {
    type?: string; min?: number | undefined; max?: number | undefined; step?: string; tip?: string; help?: string;
  } = {}) => {
    const id = prefix + key;
    return <div className="form-row">
      <div className="field-label">
        <label htmlFor={id}>{label}</label>
        {tip && <> <InfoTip label={`About ${label.toLowerCase()}`} text={tip}
          docs={{ href: DOCS_BASE + docs.strength, label: "Read the tuning guide" }} /></>}
      </div>
      <input id={id} type={type} required step={step} min={min} max={max} value={f[key]}
        aria-describedby={help ? id + "-help" : undefined} onChange={(e) => change(key, e.target.value)}
        ref={(el) => { el?.setCustomValidity(problem?.field === key ? problem.message : key === "out" && !outputOK ? "Choose a new .tenet.safetensors filename." : ""); }} />
      {help && <p className="muted" id={id + "-help"}>{help}</p>}
    </div>;
  };
  const picker = (key: "prompts" | "neutral", label: string, description: string) =>
    <div className="form-row"><RequiredChoice message={!f[key].trim() || (key === "neutral" && f.neutral.trim() === f.prompts.trim()) ? "Choose a distinct prompt list." : ""}>
      <InputPicker kind="prompt-list" label={label} value={f[key]} onChange={(v) => change(key, v)} inputs={inputs.entries} onUploaded={inputs.onUploaded} />
    </RequiredChoice><p className="muted">{description}</p></div>;
  const argv = concept?.effective_scorer && !problem && outputOK && ws
    ? sweepArgv(f, outPath(ws, file), outPath(ws, f.out), concept, ws) : [];
  const { label, unit, help, min, max } = scoreUnits(concept?.effective_scorer);
  const stage = targets ? "Set targets and limits" : "Choose test prompts";
  const edit = (argv: string[], savedPath?: string) => {
    const retry = sweepRetry(argv, concepts, ws);
    const priorOutput = flagValue(argv, "--output");
    let out = (retry && priorOutput ? baseName(priorOutput) : f.out);
    if (savedPath && baseName(savedPath) === out) {
      const saved = out;
      let copy = 2;
      do { out = tunedName(saved, String(copy++)); } while (files.some((item) => item.name === out));
    }
    if (retry) {
      chooseConcept(retry.concept.name);
      setEdits({ ...retry.edits, out });
    } else if (out !== f.out) change("out", out);
    const ready = !!retry || (!!concept && !!f.model && !!f.prompts.trim() &&
      (concept.track !== "behavior" || (!!f.neutral.trim() && f.neutral.trim() !== f.prompts.trim())));
    if (ready === targets) heading.current?.focus();
    else setTargets(ready);
  };
  return <>
    <TaskForm key={stage} label={stage} onSubmit={async () => {
      if (!targets) { setTargets(true); return; }
      if (argv.length) { const job = await submit(argv, "tune sweep " + file); if (job) setJobId(job.id); }
    }}>
      <h2 ref={heading} tabIndex={-1}>{stage}</h2>
      {!targets ? <>{conceptField}
        {model ? <p>Model <code>{model}</code></p> : <label>Model<select required value={f.model} onChange={(e) => change("model", e.target.value)}>
          <option value="">Choose a model</option>{Array.isArray(models) && models.map((m) => <option key={m.name}>{m.name}</option>)}</select></label>}
        {concept && <p>Score · {concept.effective_scorer ? label : "Unavailable"}</p>}
        {picker("prompts", "Behavior prompts", "Behavior prompts check whether the file does what you want.")}
        {concept?.track === "behavior" && picker("neutral", "Comparison prompts", "Comparison prompts check for unintended changes.")}
        {inputs.error && <p>{inputs.error} <button type="button" onClick={inputs.reload}>Retry</button></p>}
        <button type="submit" className="primary" disabled={inputs.loading || !ws || !models || !!concept && !concept.effective_scorer}>Set targets and limits</button>
      </> : <>
        <p>{concept?.title} · {f.model} <button type="button" onClick={() => setTargets(false)}>Change test prompts</button></p>
        {field("defaultTarget", "Target " + label.charAt(0).toLowerCase() + label.slice(1), { min, max, tip: help, help: unit })}
        {field("conservativeTarget", "Conservative target", { min, max, help: `Use the same units (${unit}) for an easier target.` })}
        {field("klBudget", "Allowed output drift (nats, first 64 tokens)", { min: 0,
          tip: "KL measures how much next-token probabilities change from the base. When comparison prompts are required, this limit applies to those prompts." })}
        {field("lengthBudget", "Allowed increase in replies cut off at the token limit", { min: 0, max: 1,
          help: "Use 0.05 for 5 percentage points.",
          tip: "This is the allowed rise over the base in the share of replies that hit the 64-token limit. When comparison prompts are required, this limit applies to those prompts." })}
        {field("degenerateBudget", "Allowed share of empty or repetitive replies", { min: 0, max: 1, help: "Enter a share from 0 to 1." })}
        {concept?.effective_scorer === "first_token_mass" && field("tokenIds", "Opening token IDs", { type: "text" })}
        <details><summary>Advanced</summary><div className="form">{field("doses", "Strength multipliers", { type: "text" })}<DocsLink topic="strength" />
          <label>Score direction<select value={f.direction} onChange={(e) => change("direction", e.target.value)}>
            <option value="">Concept default</option><option value="inc">Increase</option><option value="dec">Decrease</option></select></label>
          <label>Apply point<select value={f.apply} onChange={(e) => change("apply", e.target.value)}>
            <option value="default">Default</option><option value="conservative">Conservative</option><option value="max_safe">Maximum safe</option></select></label>
          {field("longPrompts", "Long probe prompts", { min: 0, step: "1" })}{field("longLimit", "Long token limit", { min: 65, step: "1" })}
          {field("longBudget", "Allowed share cut off only with steering in the long probe", { min: 0, max: 1 })}
          <DeviceSelect value={f.device} onChange={(v) => change("device", v)} chatDevice={chatDevice} />
          <code>{Array.isArray(models) && models.find((m) => m.name === f.model)?.revision}</code>
        </div></details>{field("out", "Output file", { type: "text" })}
        <div className="actions"><button type="submit" className="primary">Run sweep</button><CopyCommand argv={argv} /></div>
      </>}
    </TaskForm>
    {jobId && <SweepReceipt id={jobId} file={outPath(ws, file)} onVerified={onVerified} edit={edit} />}
  </>;
}

const SWEEP_FAILURES: Record<string, string> = {
  target_unreached: "No tested strength reached your target within the limits",
  point_at_zero: "The base model already meets your target at zero strength.",
  point_above_max: "The selected strength exceeds the file’s allowed maximum.",
  point_below_min: "The selected strength is below the file’s allowed minimum.",
  hard_constraint_failed: "No tested strength above zero stayed within the limits.",
  recovery_strength_protected: "The file’s reconstruction strength is protected.",
};

function SweepReceipt({ id, file, edit, onVerified }: { id: string; file: string; edit(argv: string[], savedPath?: string): void; onVerified: OnVerified }) {
  const { job } = useJob(id);
  const env = useEnvelope<TuneResult>(job);
  if (!job || job.argv[2] !== file) return null;
  const r = env && typeof env !== "string" ? env : null;
  const written = r?.data?.output && r.data.digests?.behavior_digest ? r.data : null;
  const point = (flagValue(job.argv, "--apply") ?? "default") as keyof OperatingPoints;
  const calibration = r?.data?.calibration;
  const code = r?.error?.code;
  const missed = code === "target_unreached";
  const active = isActive(job);
  const details = <>
    <JobDetails job={job} />
    {r?.error && <p><code>{code}</code> · {r.error.message}</p>}
    {typeof env === "string" && <p>{env}</p>}
    {calibration && <SweepDetails cal={calibration} />}
  </>;
  return <section className="section" aria-label="Sweep result">
    {active && <>
      <p role="status">Sweep in progress…</p>
      <progress className="progress" aria-label="Sweep progress"
        value={job.progress?.total ? job.progress.step : undefined} max={job.progress?.total || undefined} />
    </>}
    {!active && !r && <p role="status">{env ? "The sweep result could not be read." : "Reading the sweep result…"}</p>}
    {r && !r.ok && <div className="form">
      <h2>{(code && SWEEP_FAILURES[code]) || "The sweep could not finish."}</h2>
      {missed && written && <p>The copy contains the measured curves and keeps the original strength.</p>}
      {!missed && r.error?.message && <p>{r.error.message}</p>}
      <button type="button" onClick={() => edit(job.argv, written?.output)}>{missed ? "Edit targets and limits" : "Edit sweep"}</button>
    </div>}
    {written ?
      <FileReceipt key={JSON.stringify([id, job.attempt])} path={written.output} digest={written.digests.behavior_digest} next="evaluate" onVerified={onVerified}
        runDetails={() => <>{details}<TuneDigests digests={written.digests} /></>} /> :
      <details><summary>Run details</summary>{details}</details>}
    {calibration && <SweepView cal={calibration} point={point} missed={missed}
      applied={r?.ok ? calibration.operating_points?.[point] : undefined} />}
  </section>;
}

/** The scales an `auto` job wrote, read back from its output file. */
function AutoScales({ manifest, onLoad }: { manifest: Manifest; onLoad: (s: { layer: number; scale: number }[]) => void }) {
  useEffect(() => {
    onLoad(layerScales(manifest));
  }, [manifest]);
  return null;
}

function TuneDigests({ digests }: { digests: TuneResult["digests"] }) {
  return <dl className="kv">
    {digests.tensor_digest && <div><dt>Tensor digest</dt><dd><code>{digests.tensor_digest}</code></dd></div>}
    {digests.content_digest && <div><dt>Content digest</dt><dd><code>{digests.content_digest}</code></dd></div>}
  </dl>;
}

function LayersTab({ ws, files, initialFile: file, choose, runsRoot, fromInspection, initialInspection, onVerified }: TabProps & {
  fromInspection: boolean; initialInspection: string; onVerified: OnVerified;
}) {
  const { submit, state } = useJobs();
  const [jobId, setJobId] = useStoredJob("tune-layers");
  const [mode, setMode] = useState<"set" | "auto" | "reset">(fromInspection ? "auto" : "set");
  const [inspection, setInspection] = useState(initialInspection);
  const { job: inspected } = useJob(inspection);
  const env = useEnvelope<{ runs?: { source: string }[] }>(inspected);
  const digest = files.find((f) => f.name === file)?.behavior_digest;
  const matched = inspected?.argv[0] === "inspect" && inspected.exit_code === 0 && env && typeof env !== "string" &&
    env.command === "inspect" && env.ok && digest && Array.isArray(env.data?.runs) && matchingInspectRunCount(env.data.runs, digest) === 1;
  const runPath = matched && runsRoot ? runsRoot.replace(/\/$/, "") + "/" + inspected.id + "/stdout.json" : "";
  const [output, setOut] = useState<string>();
  const out = output ?? (file ? tunedName(file, "layers") : "");
  const [edits, setEdits] = useState<Record<number, string>>({});
  const [inspect, setInspect] = useState("");
  const [bandwidth, setBandwidth] = useState("1");
  const [auto, setAuto] = useState<{ file: string; scales: { layer: number; scale: number }[] } | null>(null);
  const detail = useManifest<TunedManifest>(file, digest);
  const m = detail && typeof detail !== "string" ? detail.manifest : undefined;
  const missing = detail && typeof detail !== "string" && detail.missing;
  const fileChanged = detail && typeof detail !== "string" && detail.changed;
  const current = m ? layerScales(m) : [];
  const changed = layerEdits(current, edits);
  const src = outPath(ws, file),
    dst = outPath(ws, out);
  const argvs = {
    set: ["tune", "set", src, "--output", dst, ...(changed ?? []).flatMap((l) => ["--layer", l])],
    auto: [
      "tune",
      "auto",
      src,
      "--output",
      dst,
      "--inspect-result",
      inspect.trim() || runPath,
      "--bandwidth",
      bandwidth,
    ],
    reset: ["tune", "reset", src, "--output", dst],
  };
  const ok = !!ws && !!m && validOut(out) && !files.some((f) => f.name === out);
  const blocked = {
    set: !ok || !changed?.length,
    auto: !ok || !(inspect.trim() || runPath) || !(Number(bandwidth) > 0),
    reset: !ok,
  };
  const run = async (k: keyof typeof argvs) => {
    const j = await submit([...argvs[k], "--json"], `tune ${k} ${file}`);
    if (j) setJobId(j.id);
  };
  const series: LineSeries[] = [
    {
      id: "current",
      label: "current scale",
      color: "var(--accent)",
      points: current.map((r) => ({ x: r.layer, y: r.scale })),
    },
  ];
  if (changed?.length)
    series.push({
      id: "edit",
      label: "edited (not saved)",
      color: "var(--fg)",
      points: current.map((r) => ({ x: r.layer, y: edits[r.layer]?.trim() ? Number(edits[r.layer]) : r.scale })),
    });
  if (auto)
    series.push({
      id: "auto",
      label: `automatic curve (${auto.file})`,
      color: "var(--muted)",
      points: auto.scales.map((r) => ({ x: r.layer, y: r.scale })),
    });
  return (
    <div className="tune-task">
      <p>Change individual layer scales manually or use measurements from an inspection.</p>
      <TaskForm label="Adjust layers" onSubmit={() => { if (!blocked[mode]) return run(mode); }}>
        <FileSelect files={files} label="Steering file" value={file} onChange={choose} />
        <fieldset><legend>Mode</legend>{(["set", "auto", "reset"] as const).map((key, i) =>
          <label key={key}><input type="radio" name="mode" checked={mode === key} onChange={() => setMode(key)} />{["Manual", "From inspection", "Reset"][i]}</label>)}</fieldset>
        {typeof detail === "string" && <p className="error">{detail}</p>}
        {(fileChanged || missing) && (initialInspection ? <InspectionChanged file={missing ? undefined : file} /> :
          <p className="error">{missing ? `${file} is missing. Choose another steering file.` : `Choose ${file} again. Its digest changed.`}</p>)}
        {mode === "set" && m && current.length > 0 && (
          <>
            <LineChart
              title="Per-layer strength scale"
              xLabel="layer"
              yLabel="scale (× original)"
              series={series}
              yDomain={[0, Math.max(1, ...series.flatMap((s) => s.points.map((p) => p.y ?? 0)))]}
              provenance={{
                promptSet: null,
                tokenPosition: null,
                hookSite: [...new Set(m.ops.map((o) => o.site))].join(", "),
                layerNumbering: "0-based blocks",
                n: null,
              }}
            />
            <div className="table-wrap"><table className="table">
              <thead>
                <tr>
                  <th>Layer</th>
                  <th>Current</th>
                  <th>New scale</th>
                </tr>
              </thead>
              <tbody>
                {current.map((r) => (
                  <tr key={r.layer}>
                    <td className="mono">{r.layer}</td>
                    <td className="mono">{r.scale}</td>
                    <td>
                      <input
                        type="number" min="0" step="any" aria-label={`scale for layer ${r.layer}`}
                        value={edits[r.layer] ?? ""}
                        placeholder={String(r.scale)}
                        onChange={(e) => setEdits({ ...edits, [r.layer]: e.target.value })}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table></div>
          </>
        )}
        {changed === null && <p className="error">Scales must be nonnegative numbers.</p>}
        <label className="form-row">
          Output file <input value={out} onChange={(e) => setOut(e.target.value)} />
        </label>
        {mode === "auto" && <>
          {auto && <p>Fitted scales · {auto.scales.map((s) => "L" + s.layer + " × " + s.scale).join(", ")}</p>}
          <label>Inspection run<select value={inspection} onChange={(e) => { setInspection(e.target.value); setInspect(""); }}>
            <option value="">Choose inspection</option>{Object.values(state.byId).filter((j) => j.argv[0] === "inspect" && j.exit_code === 0).map((j) =>
              <option key={j.id} value={j.id}>{j.label ?? "Inspect"} · {j.id}</option>)}</select></label>
          {m && !runPath && <Link to={"/inspect?" + new URLSearchParams({ file, ...(digest ? { digest } : {}) })}>Inspect file</Link>}
          {env && !matched && <p>{typeof env === "string" ? env : "Inspection must contain one matching source digest."}</p>}
          <details><summary>Advanced</summary><label>Bandwidth (layers)<input type="number" step="any" value={bandwidth} onChange={(e) => setBandwidth(e.target.value)} /></label>
            <label>Other server result<input value={inspect} onChange={(e) => { setInspect(e.target.value); setInspection(""); }} /></label></details>
        </>}
        {files.some((f) => f.name === out) && <p>Choose a new output file.</p>}
        <div className="actions"><button className="primary" type="submit" disabled={blocked[mode]}>{ {set: "Save scales", auto: "Fit scales", reset: "Save reset copy"}[mode] }</button>
          <CopyCommand argv={blocked[mode] ? [] : [...argvs[mode], "--json"]} /></div>
      </TaskForm>
      {jobId && (
        <CommandJob<TuneResult> id={jobId} savedFile={(r, job) => r.output && r.digests?.behavior_digest && job.argv[2] === src ? ({
          path: r.output, digest: r.digests.behavior_digest, next: "evaluate", onVerified,
          runDetails: (detail) => <>
            <TuneDigests digests={r.digests} />
            {detail && job.argv[1] === "auto" &&
              <AutoScales manifest={detail.manifest} onLoad={(scales) => setAuto({ file: baseName(r.output), scales })} />}
          </>,
        }) : undefined} />
      )}
    </div>
  );
}

export function SimilarityView({ r }: { r: SimilarityResult }) {
  const missing = r.layers.filter((l) => !l.comparable);
  const mismatched = r.layers.filter((l) => l.comparable && l.rank_a !== l.rank_b);
  return (
    <>
      <LineChart
        title="Direction similarity by layer"
        xLabel="layer"
        yLabel="principal-angle cosine"
        series={similaritySeries(r)}
        yDomain={[0, 1]}
        provenance={{
          promptSet: null,
          tokenPosition: null,
          hookSite: [...new Set(r.layers.map((l) => l.site))].join(", "),
          layerNumbering: "0-based blocks",
          n: null,
        }}
        note={`A ${r.a} · B ${r.b} · ${r.interpretation}`}
      />
      <details><summary>Measured angles</summary><div className="table-wrap"><table className="table">
        <thead><tr>{["Site", "Layer", "Role", "Rank A", "Rank B", "Cosines"].map((v) => <th key={v}>{v}</th>)}</tr></thead>
        <tbody>{r.layers.map((l) => <tr key={[l.site, l.layer, l.role].join("/")}><td>{l.site}</td><td>{l.layer}</td><td>{l.role}</td>
          <td>{l.rank_a ?? "—"}</td><td>{l.rank_b ?? "—"}</td><td>{l.comparable ? l.principal_angle_cosines?.join(", ") : "Not comparable"}</td></tr>)}</tbody>
      </table></div></details>
      {mismatched.length > 0 && (
        <p className="muted">
          Unequal ranks (containment is not equality):{" "}
          {mismatched.map((l) => `${l.site} ${l.role} L${l.layer}: rank ${l.rank_a} vs ${l.rank_b}`).join(", ")}
        </p>
      )}
      {missing.length > 0 && (
        <p className="muted">
          Not comparable (present in one file only, or empty):{" "}
          {missing.map((l) => `${l.site} ${l.role} L${l.layer}`).join(", ")}
        </p>
      )}
    </>
  );
}

function SimilarityTab({ ws, files, initialFile: a, choose }: TabProps) {
  const { submit } = useJobs();
  const [jobId, setJobId] = useStoredJob("tune-compare");
  const [second, setB] = useState<string>();
  const { job: submitted } = useJob(jobId ?? "");
  const source = files.find((f) => f.name === a)?.binding?.source;
  const compatible = files.filter((f) => f.name !== a && source?.hf_repo && source.revision &&
    f.binding?.source?.hf_repo === source.hf_repo && f.binding?.source?.revision === source.revision);
  const b = second ?? compatible[0]?.name ?? "";
  const argv = a && b && ws ? ["compare", "files", outPath(ws, a), outPath(ws, b), "--json"] : [];
  return (
    <>
      <TaskForm label="Compare files" onSubmit={async () => {
        if (!argv.length) return;
        const job = await submit(argv, `compare ${a} ${b}`);
        if (job) setJobId(job.id);
      }}>
        <FileSelect files={files} label="File A" value={a} onChange={choose} />
        <FileSelect files={compatible} label="File B" value={b} onChange={setB} />
        {!compatible.length && <Link to="/extract">Extract another file</Link>}
        <CopyCommand argv={argv} />
        <button className="primary" type="submit" disabled={!ws.trim() || !a || !b}>Compare directions</button>
      </TaskForm>
      {jobId && <CommandJob<SimilarityResult> id={jobId}>{(r) => <><SimilarityView r={r} />{submitted?.argv[2] && <Link to={evalFile(baseName(submitted.argv[2]), r.a)}>Evaluate file A</Link>}</>}</CommandJob>}
    </>
  );
}

const TABS = [{ id: "sweep", label: "Find a strength" }, { id: "layers", label: "Adjust layers" }, { id: "similarity", label: "Compare files" }] as const;

export function TunePage() {
  const [query] = useSearchParams();
  const inspection = query.get("inspection") ?? "";
  return <TuneWorkspace key={inspection ? query.toString() : ""} inspection={inspection} digest={query.get("digest")} />;
}

function TuneWorkspace({ inspection, digest }: { inspection: string; digest: string | null }) {
  const [tab, setTab] = useState<typeof TABS[number]["id"]>(inspection ? "layers" : "sweep");
  const { root: ws, runsRoot, error } = useWorkspace();
  const workspace = useWorkspaceFiles();
  const props = { ws, runsRoot, files: workspace.files, initialFile: workspace.initialFile, choose: workspace.selectFile };
  const selectedFile = workspace.files.find((f) => f.name === props.initialFile);
  const key = selectedFile?.behavior_digest;
  const sourceKey = JSON.stringify([ws, props.initialFile, key]);
  const resultKey = JSON.stringify([tab, sourceKey]);
  const [output, setOutput] = useState<{ key: string; file: VerifiedOutput | null }>();
  const onVerified = useCallback<OnVerified>((file) => setOutput({ key: resultKey, file }), [resultKey]);
  const staleInspection = !!inspection && !!digest && !!workspace.requested && workspace.status === "stale";
  const currentFile = workspace.files.find((f) => f.name === workspace.requested);
  const linkedInspection = !workspace.requested || (props.initialFile === workspace.requested && key === digest) ? inspection : "";
  return <div className="page">
    <BuildSteps current="tune" selectedFile={(output?.key === resultKey ? output.file : null) ?? selectedFile ?? null} />
    {error && <p className="error">Workspace configuration unavailable.</p>}
    {staleInspection ? <InspectionChanged file={currentFile?.name} /> :
      workspace.error && <p>{workspace.error} <button onClick={workspace.reload}>Retry</button></p>}
    {workspace.status === "loading" ? <p role="status">Reading steering file…</p> : workspace.isEmpty ?
      <SteeringFileEmptyState refresh={workspace.reload} /> : workspace.status !== "error" &&
      <PageTabs<typeof tab> label="Tune" items={TABS} value={tab} onChange={setTab}>
        {tab === "sweep" ? <SweepTab key={sourceKey} {...props} onVerified={onVerified} /> : tab === "layers" ?
          <LayersTab key={sourceKey} {...props} onVerified={onVerified} fromInspection={!!inspection} initialInspection={linkedInspection} /> :
          <SimilarityTab key={sourceKey} {...props} />}
      </PageTabs>}
  </div>;
}
