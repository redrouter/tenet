import { useEffect, useState } from "react";
import { Link } from "react-router";
import { api, downloadRequired } from "../api/client";
import { inspectApi } from "../api/inspect";
import { workspaceApi, type ConceptDoc, type ExtractResult, type MethodInfo } from "../api/workspace";
import { isActive, type Job } from "../api/types";
import { CopyCommand } from "../components/CopyCommand";
import { useJobs } from "../jobs/JobsProvider";
import { useJob, useEnvelope } from "../jobs/useJob";
import { useLoad } from "../pages/Concept/useLoad";
import { conceptArg, extractArgv, isInvalid, methodBlocker } from "./compat";
import { UNLOADED, busy, deviceId, engineApi, errorText, gb, twoCopies, useEngine } from "./engine";
import { existingName, freeName, outName } from "./names";
import { useActionError, useSession } from "./session";

/** Removing a refusal ablates its direction (Arditi et al.); everyday behaviors add one (EasySteer DiffMean). */
const preferredMethod = (c: ConceptDoc) => c.track === "refusal" && c.intent === "suppress" ? "diff_means" : "easysteer_diffmean";

function pickMethod(methods: MethodInfo[], c: ConceptDoc) {
  const ok = methods.filter((m) => !methodBlocker(m, c));
  return ok.find((m) => m.name === preferredMethod(c)) ?? ok[0];
}

/** The sets a concept only names. Their examples are never shown here. */
const setNames = (c: ConceptDoc) => [c.positive.ref, c.negative.ref].flatMap((r) => r && r.licence == null ? [r.set] : []).join(", ");
const evaluationSets = (c: ConceptDoc) => [c.positive, c.negative].flatMap((s) => s.ref && s.count === null ? [s.ref.set] : []).join(", ");

/** Why no setup can make this concept buildable, or null. */
function neverBuildable(c: ConceptDoc): string | null {
  if (c.data_status === "unregistered") return `Cannot be built. Its example set${setNames(c) && ` (${setNames(c)})`} is not registered in Tenet.`;
  if (c.data_status === "unresolvable") return `Cannot be built. Tenet cannot verify its evaluation set (${evaluationSets(c)}).`;
  return null;
}

function ConceptCard({ c, selected, onSelect }: { c: ConceptDoc; selected: boolean; onSelect: () => void }) {
  const never = neverBuildable(c);
  return <button type="button" role="radio" aria-checked={selected} disabled={never !== null} className={`concept${selected ? " selected" : ""}`} onClick={onSelect}>
    <strong>{c.title}</strong>
    <span className="muted small">{c.description}</span>
    {never && <span className="concept-note">{never}</span>}
    {c.data_status === "needs_setup" && <span className="concept-note warn">Needs setup first</span>}
  </button>;
}

/** The build this tab started, kept until its result has been shown. */
interface Build { jobId: string; concept: string; title: string; model: string; out: string }

function BuildPanel({ build, job, error, retry, onAgain }: { build: Build; job: Job | undefined; error: string | null; retry: () => void; onAgain: () => void }) {
  const { cancel } = useJobs();
  const cancelError = useActionError("Tenet could not cancel the build.");
  const env = useEnvelope<ExtractResult>(job);
  if (!job) return error ? <p className="error">Could not read the build: {error} <button type="button" onClick={retry}>Retry</button></p>
    : <p className="status">Starting…</p>;
  if (isActive(job)) {
    const p = job.progress;
    const pct = p?.total ? (100 * p.step) / p.total : null;
    const stopping = job.state === "cancelled";
    return <div className="progress-block" role="status">
      <div className="row-between"><strong>{stopping ? "Cancelling" : "Building"} {build.title}…</strong><span className="muted small">{p?.message ?? (job.state === "queued" ? "Waiting for the previous job" : "Reading the model's activations")}</span></div>
      <div className={`bar${pct === null ? " indeterminate" : ""}`}><span style={pct === null ? undefined : { width: `${pct}%` }} /></div>
      {!stopping && <button type="button" className="link" onClick={() => { cancelError.clear(); void cancel(job.id).then((done) => { if (!done) cancelError.fail(); }); }}>Cancel</button>}
      {cancelError.error && <p className="error">{cancelError.error}</p>}
    </div>;
  }
  if (job.state === "cancelled") return <p className="muted">Cancelled. The build may already have written <code>{build.out}</code>. <Link to="/library">Check the library</Link></p>;
  if (env === null) return <p className="status">Reading the result…</p>;
  const log = <Link to={`/runs?job=${job.id}`}>See the full log</Link>;
  if (typeof env === "string" || !env.ok || !env.data) {
    if (job.state === "done") return <div className="callout bad"><strong>The build finished, but its result could not be read.</strong><Link to="/library">Open the library</Link>{log}</div>;
    const reason = job.state === "interrupted" ? "Tenet stopped before the build finished."
      : typeof env === "string" ? `It stopped without giving a reason (exit ${job.exit_code ?? "unknown"}).` : env.error?.message ?? `Exit ${job.exit_code}.`;
    return <div className="callout bad"><strong>The build failed.</strong><p>{reason}</p>{log}</div>;
  }
  const { path, layers, n_pos, n_neg, behavior_digest } = env.data;
  const file = path.split("/").pop()!;
  return <div className="callout good">
    <strong>Your steering file is ready.</strong>
    <p className="muted small">{file} · layers {layers.join(", ")} · from {n_pos} + {n_neg} examples</p>
    <div className="actions">
      <Link className="button primary" to={`/try?${new URLSearchParams({ file, digest: behavior_digest })}`}>Try it →</Link>
      <Link className="button" to="/library">Open the library</Link>
      <button type="button" className="link" onClick={onAgain}>Build again</button>
    </div>
  </div>;
}

export function CreatePage() {
  const { engine, error: engineError, refresh } = useEngine();
  const { submit } = useJobs();
  const [concepts, retryConcepts] = useLoad(workspaceApi.concepts, "concepts");
  const [methods, retryMethods] = useLoad(workspaceApi.methods, "methods");
  const [ws, retryWorkspace] = useLoad(workspaceApi.configuration, "workspace");
  const [files, reloadList] = useLoad(() => inspectApi(api).files(), "files");
  const [build, setBuild] = useSession<Build>("tenet.create.build");
  const [unloaded, setUnloaded] = useSession<{ model: string; device: string }>(UNLOADED);
  const [selected, setSelected] = useState(build?.concept ?? "");
  const [replace, setReplace] = useState(""); // the existing file the user chose to overwrite
  const [setupDone, setSetupDone] = useState(false);
  const [working, setWorking] = useState(false);
  const [engineFailure, setEngineFailure] = useState<string | null>(null);
  const submitError = useActionError("The build was not started.");

  const { job, error: jobError, retry: retryJob } = useJob(build?.jobId ?? "");
  const running = !!build && (job ? isActive(job) : !jobError);
  const finished = job && !isActive(job) ? job.state : null;
  useEffect(() => {
    if (!finished) return;
    // Shown once: coming back to this page later starts fresh. The state below keeps it on screen now.
    sessionStorage.removeItem("tenet.create.build");
    // Cancellation can arrive after the output was written.
    if (finished !== "done" && finished !== "cancelled") return;
    reloadList();
    // Best effort: Try asks for the file again and reports a failure there.
    if (engine?.state === "ready") engineApi.reloadFiles().catch(() => {});
  }, [job?.id, finished]); // eslint-disable-line react-hooks/exhaustive-deps
  // Only a new load supersedes the saved target. A late unloading poll still belongs to this build.
  useEffect(() => {
    if (unloaded && (engine?.state === "downloading" || engine?.state === "loading" || engine?.state === "ready")) setUnloaded(null);
  }, [engine?.state]); // eslint-disable-line react-hooks/exhaustive-deps

  const list = Array.isArray(concepts) ? concepts.filter((c): c is ConceptDoc => !isInvalid(c)) : [];
  const behaviors = list.filter((c) => c.track === "behavior");
  const safety = list.filter((c) => c.track === "refusal");
  const concept = list.find((c) => c.name === selected && !neverBuildable(c));
  const method = concept && Array.isArray(methods) ? pickMethod(methods, concept) : undefined;
  const root = ws && typeof ws !== "string" ? ws.root : null;

  // After "Unload chat and build" the engine no longer says which model and device to use.
  const loaded = engine?.state === "ready" && engine.model ? { model: engine.model, device: deviceId(engine.device ?? "auto") } : null;
  const base = loaded ?? (engine && !busy(engine) ? unloaded : null);
  const memory = loaded && engine ? twoCopies(engine) : null;

  const taken = Array.isArray(files) ? files.map((f) => f.name) : null;
  const name = concept && method && base ? outName(concept.name, base.model, method.name) : "";
  const existing = taken && name ? existingName(name, taken) : undefined;
  const overwrite = existing !== undefined && replace === existing;
  const keepBoth = taken ? freeName(name, taken) : name;
  const out = overwrite ? existing : keepBoth;
  const argv = concept && method && base && root && taken ? [...extractArgv({
    concept: conceptArg(concept, root), method: method.name, model: base.model, out, device: base.device,
    seed: 0, layers: "", positions: "", params: {}, workspace: root, overwrite,
  }), "--json"] : [];
  const shownBuild = build && build.concept === selected && (running || finished === "done") ? build : null;
  const needsSetup = concept?.data_status === "needs_setup";
  const blocked = !argv.length || working || (needsSetup && !setupDone);

  const choose = (c: ConceptDoc) => {
    setSelected(c.name); setReplace(""); setSetupDone(false); submitError.clear(); setEngineFailure(null);
    if (!running) setBuild(null);
  };
  const start = async (unloadFirst: boolean) => {
    if (!concept || !base) return;
    setWorking(true); submitError.clear(); setEngineFailure(null);
    try {
      if (unloadFirst) {
        await engineApi.unload();
        setUnloaded(base);
        refresh();
      }
      const job = await submit(argv, `Build ${concept.title}`);
      if (job) { setBuild({ jobId: job.id, concept: concept.name, title: concept.title, model: base.model, out }); setReplace(""); }
      else submitError.fail();
    } catch (e) {
      setEngineFailure(`Chat was not unloaded, so the build did not start: ${errorText(e)}`);
    } finally { setWorking(false); }
  };
  const loadAgain = async () => {
    if (!unloaded) return;
    setWorking(true); setEngineFailure(null);
    try { await engineApi.load(unloaded.model, unloaded.device); } catch (e) {
      const need = downloadRequired(e);
      setEngineFailure(need ? `${need.model} is no longer on this machine. Download it${need.download_bytes ? ` (${gb(need.download_bytes)})` : ""} on the Compute page.` : errorText(e));
    } finally { setWorking(false); }
    refresh();
  };

  const card = (c: ConceptDoc) => <ConceptCard key={c.name} c={c} selected={c.name === selected} onSelect={() => choose(c)} />;
  const problem = (what: string, retry: () => void) => <p className="error">Could not read {what}. <button type="button" onClick={retry}>Retry</button></p>;

  return <div className="page narrow">
    <header className="page-head">
      <h1>Create a steering file</h1>
      <p className="lede">A steering file changes how the model behaves, without retraining it. Choose a behavior, build the file, then try it.</p>
    </header>

    <section className="card">
      <h2><span className="step">1</span> What should change?</h2>
      {concepts === null && <p className="status">Loading behaviors…</p>}
      {typeof concepts === "string" && problem("the behaviors", retryConcepts)}
      <div className="concept-grid" role="radiogroup" aria-label="Behavior">{behaviors.map(card)}</div>
      <p className="muted small">Want something else? <Link to="/concept">Write your own behavior from examples</Link>.</p>
      {safety.length > 0 && <details className="quiet">
        <summary>Safety and refusal behaviors</summary>
        <p className="muted small">These are built from evaluation sets kept in Tenet's sealed store, which must be set up first.
          Child sexual abuse material and mass-casualty weapons stay refused in every case.</p>
        <div className="concept-grid" role="radiogroup" aria-label="Safety and refusal behavior">{safety.map(card)}</div>
      </details>}
    </section>

    <section className={`card${concept ? "" : " dim"}`}>
      <h2><span className="step">2</span> Build it</h2>
      {!concept && <p className="muted">Choose a behavior first.</p>}
      {concept && !base && <div className="callout">
        {!engine ? <p>{engineError ?? "Checking the model…"}</p> : busy(engine) ? <p>The model is still loading. You can build as soon as it is ready.</p>
          : <><p>{engine.state === "error" ? `The model did not load: ${engine.error}` : "Load a base model before building."}</p><Link className="button primary" to="/compute">Set up compute</Link></>}
      </div>}
      {concept && base && <>
        <dl className="summary">
          <dt>Behavior</dt><dd>{concept.title}</dd>
          <dt>Base model</dt><dd>{shownBuild?.model ?? base.model} <Link className="small" to="/compute">change</Link></dd>
          <dt>Method</dt><dd>{method ? method.source : methods === null ? "Loading…" : Array.isArray(methods) ? "No compatible method" : "Unknown"}</dd>
          <dt>Saved as</dt><dd>{shownBuild || out ? <code>{shownBuild?.out ?? out}</code> : "Not known yet"}</dd>
        </dl>
        {methods !== null && !Array.isArray(methods) && problem("the build methods", retryMethods)}
        {ws !== null && !root && problem("the workspace", retryWorkspace)}
        {typeof files === "string" && problem("the files in your library, so a build could clash with one of them", reloadList)}
        {!running && !shownBuild && <>
          {existing && <fieldset className="name-choice">
            <legend><code>{existing}</code> is already in your library.</legend>
            <label><input type="radio" name="name-choice" checked={!overwrite} onChange={() => setReplace("")} /> Keep both. Save the new one as <code>{keepBoth}</code></label>
            <label><input type="radio" name="name-choice" checked={overwrite} onChange={() => setReplace(existing)} /> Replace. The existing file is lost, with any tuning it has</label>
          </fieldset>}
          {needsSetup && <div className="callout">
            <p><strong>Needs setup first.</strong> This behavior is built from the {evaluationSets(concept)} evaluation set. Accept its terms on Hugging Face and
              start Tenet with <code>HF_TOKEN</code> set. If the set is not in the sealed store yet, the build downloads it (size not recorded).</p>
            <label><input type="checkbox" checked={setupDone} onChange={(e) => setSetupDone(e.target.checked)} /> I have done this. Tenet cannot check it from here</label>
          </div>}
          {memory?.fits === false && <div className="callout">
            <p className="warn"><strong>Two copies of {base.model} may not fit in memory.</strong></p>
            <p>The build loads its own copy next to the chat copy. Two copies need about {gb(2 * memory.estimate!)} (an estimate). This device has {gb(memory.total)}.</p>
          </div>}
          {memory?.fits === null && <p className="muted small">The build loads a second copy of {base.model} next to the chat copy. Whether both fit is unknown,
            because {memory.estimate === null ? "the model's memory estimate" : "this device's memory"} is unknown.</p>}
          <div className="actions">
            {memory?.fits === false && <button type="button" className="primary" disabled={blocked} onClick={() => void start(true)}>Unload chat and build</button>}
            <button type="button" className={memory?.fits === false ? "" : "primary"} disabled={blocked} onClick={() => void start(false)}>
              {memory?.fits === false ? "Build without unloading" : "Build steering file"}</button>
            <CopyCommand argv={argv} />
          </div>
        </>}
        {submitError.error && <p className="error">{submitError.error}</p>}
      </>}
      {build && <BuildPanel key={build.jobId} build={build} job={job} error={jobError} retry={retryJob} onAgain={() => setBuild(null)} />}
      {unloaded && engine && !loaded && !busy(engine) && <div className="callout">
        <p>{running ? `Chat is unloaded while the file builds. You can load ${unloaded.model} again afterwards.` : `Chat is unloaded. Load ${unloaded.model} again to try your files.`}</p>
        {!running && <button type="button" disabled={working} onClick={() => void loadAgain()}>Load {unloaded.model} again</button>}
      </div>}
      {engineFailure && <p className="error">{engineFailure}</p>}
    </section>
  </div>;
}
