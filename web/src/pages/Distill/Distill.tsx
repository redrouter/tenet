import { boundModel, linkedStack, useModelOptions, useWorkspaceFiles, useWorkspace } from "../useWorkspace";
import { Link, useSearchParams } from "react-router";
import { useState } from "react";
import type { DistillSummary as RecordedSummary } from "../../api/commands";
import type { WorkspaceFile } from "../../api/inspect";
import type { Job } from "../../api/types";
import { JobStatus } from "../../components/JobStatus";
import { DeviceSelect } from "../../components/DeviceSelect";
import { CopyCommand } from "../../components/CopyCommand";
import { CopyValue } from "../../components/CopyValue";
import { Chip } from "../../components/Chip";
import { formatElapsed, toDate } from "../../jobs/format";
import { useJobs } from "../../jobs/JobsProvider";
import { flagValue } from "../Export/jobs";
import { distillArgv, formatSeconds, formProblems, stepsFromLog, type DistillForm } from "./distillForm";
import { LossChart } from "./LossChart";

import { TaskForm } from "../../components/TaskForm";
import { FileSelect } from "../../components/FileSelect";
import { InputPicker } from "../../components/InputPicker";
import { StrengthInput } from "../../components/StrengthInput";
import { useJob, useEnvelope } from "../../jobs/useJob";
import { useStoredJob } from "../Extract/JobPanel";
import { RequiredChoice, useInputs } from "../Tune/fields";
import { baseName, outPath } from "../Extract/extract";
import { SteeringFileEmptyState } from "../../components/SteeringFileEmptyState";
import "./distill.css";

const distillationGuide = "https://github.com/redrouter/tenet/blob/main/docs/distillation.md";

type DistillSummary = Omit<RecordedSummary, "gpu_time_method" | "gpu_seconds" | "repair_status"> & {
  gpu_time_method: RecordedSummary["gpu_time_method"] | "unmeasured"; gpu_seconds: number | null;
  repair_status?: string;
  identity?: { model?: { hf_repo: string; revision: string | null } };
};

export function DistillSummaryView({ summary, job, out }: { summary: DistillSummary; job: Job | null; out: string | null }) {
  const model = job && flagValue(job.argv, "--model");
  const checkpoint = summary.identity?.model;
  const folder = out?.replace(/\/+$/, "");
  const rows: [string, string][] = [
    ["Wall time (job)", job && toDate(job.started) && toDate(job.finished) ? formatElapsed(job.started, job.finished) : "Unmeasured"],
    ["Training loop time", formatSeconds(summary.elapsed_seconds)],
    ["GPU time", summary.gpu_time_method === "cpu_no_gpu" ? "no GPU used (CPU run)" : summary.gpu_time_method === "cuda_events" && typeof summary.gpu_seconds === "number" ? formatSeconds(summary.gpu_seconds) : "Unmeasured"],
    ["Steps", String(summary.steps)],
    ["Adapter digest", summary.adapter_digest],
    ["Adapter config digest", summary.adapter_config_digest],
    ["Teacher files", summary.teacher_stack_digests.join(", ")],
    ["How to apply", summary.application.replaceAll("_", " ")],
  ];
  if (summary.repaired_file || summary.repair_status) {
    rows.push(["Repaired file", summary.repaired_file ?? `not produced: ${summary.repair_status}`]);
  }
  return (
    <>
      <h2>Adapter saved</h2>
      <p>Matching base model {model && <Chip>{model}</Chip>} {checkpoint && <code>{checkpoint.hf_repo}{checkpoint.revision && `@${checkpoint.revision}`}</code>}</p>
      {out && <div className="distill-folder">
        <CopyValue name="Adapter folder" value={`${folder}/adapter`} />
        <code>{folder}/adapter</code>
      </div>}
      <p>Load the PEFT adapter with the matching base model and leave steering off.{" "}
        <a href={distillationGuide + "#outputs"}>How to use this adapter</a>
      </p>
      <details>
        <summary>Training details</summary>
        <dl className="kv">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd className="mono">{v}</dd></div>)}</dl>
        {out && <>
          <h3>Outputs</h3>
          <ul className="mono">
            {["adapter/adapter_model.safetensors", "adapter/adapter_config.json", "summary.json"].map((f) => <li key={f}>{`${folder}/${f}`}</li>)}
          </ul>
        </>}
      </details>
    </>
  );
}

function LatestRun({ id, root, files }: { id: string; root: string; files: WorkspaceFile[] }) {
  const { state } = useJobs();
  const { job, error, retry } = useJob(id);
  const result = useEnvelope<DistillSummary>(job);
  if (!job) return error ? <p>{error} <button onClick={retry}>Retry</button></p> : <p>Loading…</p>;
  const summary = job.exit_code === 0 && typeof result === "object" && result?.ok ? result.data : null;
  const stack = job.argv.flatMap((v, i) => v === "--stack" ? [job.argv[i + 1]!] : []);
  const teacher = files.find((f) => f.behavior_digest && stack.some((arg, i) =>
    summary?.teacher_stack_digests[i] === f.behavior_digest && arg.replace(/@[-+.\deE]+$/, "") === outPath(root, f.name)));
  const steps = summary ? summary.losses : stepsFromLog(state.logs[job.id] ?? []);
  const total = Number(flagValue(job.argv, "--steps")) || null;
  return (
    <section className="section" aria-label="Training run">
      {summary ? <DistillSummaryView summary={summary} job={job} out={flagValue(job.argv, "--out")} /> : <h2>Training run</h2>}
      <p><code>{stack.join(" · ")}</code></p>
      <JobStatus job={job} />
      <CopyCommand argv={job.argv} />
      <LossChart steps={steps} pool={flagValue(job.argv, "--pool")} total={total} />
      {typeof result === "string" && <p className="error">{result}</p>}
      {result && typeof result === "object" && result.error && <p className="error">{result.error.code}: {result.error.message}</p>}
      <div className="actions">
        <Link to={`/runs?job=${encodeURIComponent(job.id)}`}>View run</Link>
        {teacher?.behavior_digest && (
          <Link to={"/export?" + new URLSearchParams({ file: teacher.name, digest: teacher.behavior_digest })}>
            Export original steering file · {teacher.name}
          </Link>
        )}
      </div>
    </section>
  );
}

export function Distill() {
  const { submit } = useJobs();
  const { models, chatDevice } = useModelOptions();
  const workspace = useWorkspaceFiles(), { root, runsRoot } = useWorkspace();
  const [query] = useSearchParams(), inputs = useInputs();
  const [id, setId] = useStoredJob("distill");
  const [draft] = useState(() => crypto.randomUUID());
  const [fields, setFields] = useState<Partial<DistillForm>>({});
  type Teacher = { key: string; file: string; external: string; strength: string };
  const [chosen, setChosen] = useState<Teacher[]>();
  const linked = linkedStack(query, workspace.files);
  const incoming = ["file", "digest", "strength"].some((key) => query.has(key));
  const teachers = chosen ?? (linked ?? [{ file: incoming ? "" : workspace.initialFile, strength: "1" }]).map((e, i) => ({ ...e, key: String(i), external: "" }));
  const paths = teachers.map((t) => ({ path: t.file && root ? outPath(root, t.file) : t.external, strength: t.strength }));
  const stem = baseName(paths[0]?.path ?? "").replace(/\.tenet\.safetensors$/, "");
  const bindings = teachers.map((t) => boundModel(workspace.files.find((f) => f.name === t.file), models));
  const bound = bindings.every(Boolean) ? bindings[0] : undefined;
  const form: DistillForm = { pool: "", device: "auto", rank: "16", steps: "100", ...fields,
    out: fields.out ?? (runsRoot && stem ? runsRoot.replace(/\/$/, "") + "/distill/" + stem + "-" + draft : ""),
    stack: paths, model: bound ?? fields.model ?? "" };
  const mismatch = teachers.find((_, i) => bindings[i] && form.model && form.model !== bindings[i]);
  const set = (patch: Partial<DistillForm>) => setFields((old) => ({ ...old, ...patch }));
  const update = (i: number, patch: Partial<Teacher>) => setChosen((old) => (old ?? teachers).map((row, j) => i === j ? { ...row, ...patch } : row));
  const missingInputs = paths.some((t) => !t.path.trim()) || !form.pool.trim();
  const validation = missingInputs ? "Choose a steering file and training examples to continue" :
    mismatch ? `${mismatch.file} requires a different base model.` :
    paths.some((t) => !t.strength.trim()) ? "Enter a strength for each teacher file." : formProblems(form)[0];
  const argv = validation ? [] : [...distillArgv(form), "--json"];
  const trainProblem = validation ?? (models === null ? "Loading models…" :
    !Array.isArray(models) ? "Reload to list models." :
    workspace.status === "loading" ? "Loading teacher files…" : undefined);
  const canTrain = !trainProblem;
  return (
    <div className="page">
      <p className="muted">Optional and experimental.</p>
      {id && <LatestRun id={id} root={root} files={workspace.files} />}
      {workspace.status === "loading" && <p role="status">Loading teacher files…</p>}
      {workspace.isEmpty && <SteeringFileEmptyState refresh={workspace.reload} />}
      <TaskForm label="Train LoRA" onSubmit={async () => {
        if (canTrain) { const job = await submit(argv, "distill"); if (job) setId(job.id); }
      }}>
        {workspace.status === "error" && <p>{workspace.error} <button type="button" onClick={workspace.reload}>Retry</button></p>}
        {!chosen && incoming && !linked && workspace.status !== "loading" && <p>Choose the teacher stack again.</p>}
        <section className="section" aria-labelledby="distill-files">
          <h3 id="distill-files">Steering files to imitate</h3>
          {teachers.map((t, i) => <div className="distill-file-row" key={t.key}>
            <RequiredChoice message={paths[i]?.path.trim() ? "" : "Choose a teacher file."}>
              <FileSelect files={workspace.files} label={"Teacher file " + (i + 1)} value={t.file} onChange={(file) => update(i, { file })}
                external={{ path: t.external, onChangePath: (external) => update(i, { external }) }} />
            </RequiredChoice>
            <StrengthInput label={"Strength " + (i + 1)} value={t.strength} onChange={(strength) => update(i, { strength })} />
            {teachers.length > 1 && <button type="button" aria-label={`Remove file ${i + 1}`}
              onClick={() => setChosen(teachers.filter((_, j) => j !== i))}>Remove</button>}
          </div>)}
          <button type="button" onClick={() => setChosen([...teachers, { key: crypto.randomUUID(), file: "", external: "", strength: "1" }])}>Add file</button>
        </section>
        {bound ? <p>Model <code>{bound}</code></p> :
        <label className="form-row">Model
          <select required value={form.model} onChange={(e) => set({ model: e.target.value })}>
            <option value="">Choose…</option>
            {Array.isArray(models) && models.map((m) => <option key={m.name} value={m.name}>{m.name} ({m.repo}@{m.revision})</option>)}
          </select>
        </label>}
        <section className="section" aria-label="Training examples">
          <RequiredChoice message={form.pool.trim() ? "" : "Choose a training pool."}>
            <InputPicker label="Training examples (.jsonl)" kind="training-pool" value={form.pool} onChange={(pool) => set({ pool })} inputs={inputs.entries} onUploaded={inputs.onUploaded} />
          </RequiredChoice>
          <p className="muted"><a href={distillationGuide + "#distillation-experimental"}>Required dataset format</a>.
            Use one object per line with <code>prompt</code> and <code>kind</code>. Include both <code>benign</code> and <code>target</code> examples.</p>
          <div className="actions">
            {Object.entries(inputs.entries.find((e) => e.value === form.pool)?.counts ?? {}).map(([role, n]) => <Chip key={role}>{role} · {n}</Chip>)}
          </div>
          {inputs.error && <p>{inputs.error} <button type="button" onClick={inputs.reload}>Retry</button></p>}
        </section>
        <div className="distill-folder">
          <p>Output folder</p>
          {form.out.trim() ? <code>{form.out.trim()}</code> : <p className="muted">Choose a steering file or set a folder in Advanced.</p>}
        </div>
        <details>
          <summary>Advanced</summary>
          <div className="form">
            <label className="form-row">Output folder<input required value={form.out} onChange={(e) => set({ out: e.target.value })} /></label>
            <DeviceSelect value={form.device} onChange={(device) => set({ device })} chatDevice={chatDevice} />
            <label className="form-row">Rank<input type="number" min="1" required value={form.rank} onChange={(e) => set({ rank: e.target.value })} /></label>
            <label className="form-row">Steps<input type="number" min="1" required value={form.steps} onChange={(e) => set({ steps: e.target.value })} /></label>
          </div>
        </details>
        {trainProblem && <p className="muted" id="distill-train-problem">{trainProblem}</p>}
        <div className="actions"><button className="primary" type="submit" disabled={!canTrain}
          aria-describedby={trainProblem ? "distill-train-problem" : undefined}>Train LoRA</button>
        <CopyCommand argv={argv} /></div>
      </TaskForm>
    </div>
  );
}
