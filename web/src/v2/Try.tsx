import { useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router";
import { ApiError, api } from "../api/client";
import { inferenceApi, type Registered, type TenetReport } from "../api/inference";
import { CopyCommand } from "../components/CopyCommand";
import { inspectApi } from "../api/inspect";
import { useLoad } from "../pages/Concept/useLoad";
import { DEFAULT_SETTINGS, chatRequest, requestLines, type Variant } from "../pages/Workbench/grammar";
import { EXAMPLES } from "../pages/Workbench/parts";
import { busy, deviceId, engineApi, errorText, useEngine } from "./engine";

interface Reply { text: string; thinking: string; done: boolean; error: string | null; clamped: boolean }
interface Turn { base: string; prompt: string; file: string; strength: number; stock: Reply; steered: Reply }
const empty = (): Reply => ({ text: "", thinking: "", done: false, error: null, clamped: false });

function ReplyBox({ r, label }: { r: Reply; label: string }) {
  return <div className="reply">
    <div className="reply-label">{label}</div>
    {r.error ? <p className="error">{r.error}</p>
      : <p className="reply-text">{r.text || (r.done ? <span className="muted">(empty reply)</span> : <span className="muted">…</span>)}</p>}
    {r.clamped && <p className="muted small">Strength was limited to the file's safe range.</p>}
  </div>;
}

export function TryPage() {
  const { engine, error: engineError, refresh: refreshEngine } = useEngine();
  const [query] = useSearchParams();
  const [choice, setChoice] = useState<{ query: string; name: string } | null>(null);
  const [strength, setStrength] = useState(1);
  const [prompt, setPrompt] = useState("");
  const [turns, setTurns] = useState<Turn[]>([]);
  const [running, setRunning] = useState(false);
  const [failure, setFailure] = useState<string | null>(null);
  const abort = useRef<AbortController | null>(null);
  useEffect(() => () => abort.current?.abort(), []);

  const ready = engine?.state === "ready";
  const loadId = ready ? `${engine.model} ${engine.started}` : "";
  // A reload can replace the registry even when the model name stays the same.
  const [info, refresh] = useLoad(() => ready ? inferenceApi.info() : Promise.resolve(null), loadId);
  const served = ready && info && typeof info !== "string" && info.enabled && info.model === engine.model ? info : null;
  const files: Registered[] = served?.files ?? [];
  const wanted = query.get("file"), expected = query.get("digest");
  const hasLink = wanted !== null || expected !== null;
  const source = files.find((f) => f.kind === "file" && f.source === wanted);
  const mismatch = hasLink && (!wanted || (expected !== null && source?.files[0]?.behavior_digest !== expected));
  const selection = `${loadId} ${query}`;
  const chosen = files.find((f) => choice?.query === selection && f.name === choice.name);
  const entry = chosen ?? (!hasLink ? files[0] : mismatch ? undefined : source);
  const file = entry?.name ?? "";

  // Ask once per load when the status is out of date, or lacks a file that was built a moment ago.
  const asked = useRef("");
  const [checked, setChecked] = useState("");
  const missing = !!served && !!wanted && !source;
  const attempt = `${loadId} ${wanted ?? ""}`;
  useEffect(() => {
    const ask = `${attempt} ${served ? "file" : "status"}`;
    if (!ready || !info || typeof info === "string" || (served && !missing) || asked.current === ask) return;
    asked.current = ask;
    setFailure(null);
    if (!served) { refresh(); return; }
    engineApi.reloadFiles().then(refresh, (e: unknown) => setFailure(errorText(e))).finally(() => setChecked(attempt));
  }, [attempt, info]); // eslint-disable-line react-hooks/exhaustive-deps

  // Chat keeps the version of a file it read first, so a replaced file needs the model loaded again.
  const [library] = useLoad(() => ready ? inspectApi(api).files() : Promise.resolve([]), `library ${loadId}`);
  const current = entry ?? source;
  const digest = current?.kind === "file" ? current.files[0]?.behavior_digest : null;
  const saved = Array.isArray(library) ? library.find((f) => f.name === current?.source)?.behavior_digest : undefined;
  const outdated = !!digest && !!saved && digest !== saved && (!!entry || saved === expected);

  if (!engine) return engineError ? <div className="page narrow"><h1>Try</h1><p className="error">{engineError}</p></div> : <p className="status">Checking the model…</p>;
  if (engine.state !== "ready") {
    return <div className="page narrow"><h1>Try</h1>
      <div className="callout">{busy(engine) ? <p>The model is loading. Chat opens when it is ready.</p>
        : <><p>{engine.state === "error" ? `The model did not load: ${engine.error}` : "Load a base model to chat with it."}</p><Link className="button primary" to="/compute">Set up compute</Link></>}</div></div>;
  }
  const base = engine.model!;
  const expert = entry?.kind === "file" ? new URLSearchParams({ file: entry.source }) : null;
  if (expert && digest) expert.set("digest", digest);
  const skipped = served?.skipped.find((s) => s.source === wanted)?.reason;
  const loadAgain = async () => {
    setFailure(null);
    try { await engineApi.load(base, deviceId(engine.device ?? "auto")); } catch (e) { setFailure(errorText(e)); }
    refreshEngine();
  };

  const stock: Variant = { kind: "stock" };
  const steered: Variant = { kind: "steered", stack: [{ file, strength }] };
  const send = async (text: string) => {
    if (!text.trim() || !file || running || outdated) return;
    const turn: Turn = { base, prompt: text.trim(), file, strength, stock: empty(), steered: empty() };
    const index = turns.length;
    setTurns((t) => [...t, turn]);
    setPrompt("");
    setRunning(true);
    const ctl = new AbortController();
    abort.current = ctl;
    const update = (side: "stock" | "steered", f: (r: Reply) => Reply) =>
      setTurns((t) => t.map((x, i) => (i === index ? { ...x, [side]: f(x[side]) } : x)));
    const run = async (side: "stock" | "steered", variant: Variant) => {
      try {
        await inferenceApi.chat(chatRequest(base, variant, DEFAULT_SETTINGS, turn.prompt), (e) => {
          if (e.type === "delta") update(side, (r) => e.key === "content" ? { ...r, text: r.text + e.text } : { ...r, thinking: r.thinking + e.text });
          if (e.type === "report") update(side, (r) => ({ ...r, clamped: (e.report as TenetReport).clamps.length > 0 }));
        }, ctl.signal);
        update(side, (r) => ({ ...r, done: true }));
      } catch (err) {
        update(side, (r) => ({ ...r, done: true, error: ctl.signal.aborted ? "Stopped." : errorText(err) }));
        // The model was unloaded elsewhere: show that now instead of at the next poll.
        if (err instanceof ApiError && err.status === 503) refreshEngine();
      }
    };
    await run("stock", stock);
    await run("steered", steered);
    setRunning(false);
  };

  return <div className="page">
    <div className="try-head">
      <header className="page-head">
        <h1>Try</h1>
        <p className="lede">Same model, same prompt: on the left as it is, on the right with your steering file.</p>
      </header>
      {files.length > 0 && <div className="try-controls">
        <label>Steering file
          <select value={file} onChange={(e) => setChoice({ query: selection, name: e.target.value })}>
            {!file && <option value="">Choose a file</option>}
            {files.map((f) => <option key={f.name} value={f.name}>{f.name}</option>)}
          </select></label>
        <label>Strength <strong className="mono">×{strength.toFixed(2)}</strong>
          <input type="range" min={0} max={2} step={0.05} value={strength} onChange={(e) => setStrength(Number(e.target.value))} />
          <span className="muted small">1 is the file's default. Higher changes more and can break replies.</span></label>
      </div>}
    </div>

    {failure && <p className="error">{failure}</p>}
    {!served && (typeof info === "string" ? <p className="error">Could not read the files in chat. <button type="button" onClick={refresh}>Retry</button></p>
      : <p className="status">Reading your files…{info && <> <button type="button" className="link" onClick={refresh}>Check again</button></>}</p>)}
    {missing && !entry && (checked !== attempt ? <p className="status">Adding {wanted} to chat…</p>
      : <div className="callout"><p><strong>{wanted}</strong> does not work with <strong>{base}</strong>.{skipped && <> Chat refused it: <code>{skipped}</code>.</>}</p>
        <Link className="button" to="/library">Open the library</Link></div>)}
    {served && mismatch && !entry && !missing && !outdated && <p className="warn">The linked version is unavailable. Choose a file to continue.</p>}
    {outdated && <div className="callout"><p>Your library has a newer version of <strong>{current?.name}</strong> than chat does. Load the model again to use it.</p>
      <button type="button" className="primary" onClick={() => void loadAgain()}>Load {base} again</button></div>}
    {served && files.length === 0 && !wanted && <div className="callout"><p>No steering file works with <strong>{base}</strong> yet.</p>
      <Link className="button primary" to="/create">Create one</Link> <Link to="/workbench-expert">Compare system prompts instead</Link></div>}

    {entry && <>
      <div className="columns-head"><span>{base}</span><span>{base} + {file} ×{strength.toFixed(2)}</span></div>
      <div className="conversation">
        {turns.length === 0 && !outdated && <div className="examples">
          <p className="muted">Try a prompt:</p>
          {EXAMPLES.map((x) => <button key={x} type="button" className="example" onClick={() => void send(x)}>{x}</button>)}
        </div>}
        {turns.map((t, i) => <div className="turn" key={i}>
          <div className="prompt">{t.prompt}{(t.base !== base || t.file !== file || t.strength !== strength) && <span className="muted small"> · {t.base !== base && `${t.base} + `}{t.file} ×{t.strength.toFixed(2)}</span>}</div>
          <div className="pair"><ReplyBox r={t.stock} label="Without steering" /><ReplyBox r={t.steered} label="With steering" /></div>
        </div>)}
      </div>
      <form className="composer" onSubmit={(e) => { e.preventDefault(); void send(prompt); }}>
        <textarea rows={2} value={prompt} placeholder="Ask anything…" onChange={(e) => setPrompt(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); void send(prompt); } }} />
        {running ? <button type="button" onClick={() => abort.current?.abort()}>Stop</button>
          : <button type="submit" className="primary" disabled={!prompt.trim() || outdated}>Send</button>}
      </form>
      <CopyCommand lines={outdated ? [] : requestLines(base, [stock, steered], DEFAULT_SETTINGS, prompt.trim())} />
      <p className="muted small">Both sides answer without randomness, so any difference comes from the steering file. Replies stop after 256 tokens. <Link to={expert ? `/workbench-expert?${expert}` : "/workbench-expert"}>More comparison options</Link></p>
    </>}
  </div>;
}
