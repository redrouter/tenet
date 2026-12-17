import { useState } from "react";
import { Link } from "react-router";
import type { Device } from "../api/devices";
import { downloadRequired } from "../api/client";
import { autoDevice, busy, deviceId, deviceLabel, engineApi, engineDevice, errorText, gb, useEngine, type Engine, type EngineModel } from "./engine";

function Copy({ text }: { text: string }) {
  const [label, setLabel] = useState("Copy");
  const copy = async () => {
    // Browsers offer no clipboard on a plain-http address other than localhost.
    try { await navigator.clipboard.writeText(text); setLabel("Copied"); } catch { setLabel("Select the text to copy"); }
    setTimeout(() => setLabel("Copy"), 2500);
  };
  return <div className="cmd"><code>{text}</code>
    <button type="button" className="small-btn" onClick={() => void copy()}>{label}</button></div>;
}

function deviceSummary(d: Device | undefined) {
  if (!d) return "No device detected";
  const mem = d.total_bytes ? ` · ${gb(d.total_bytes, 0)} ${d.type === "cpu" ? "RAM" : "memory"}` : "";
  return `${deviceLabel(d)}${mem}`;
}

function Progress({ engine }: { engine: Engine }) {
  const p = engine.progress;
  const pct = p?.total_bytes && p.done_bytes != null ? Math.min(100, (100 * p.done_bytes) / p.total_bytes) : null;
  const what = engine.state === "downloading" ? "Downloading" : engine.state === "unloading" ? "Unloading" : "Loading into memory";
  return <div className="progress-block" role="status">
    <div className="row-between"><strong>{what} {engine.model}</strong>
      <span className="muted">{pct !== null ? `${gb(p!.done_bytes)} of ${gb(p!.total_bytes)}` : p?.message ?? "Working…"}</span></div>
    <div className={`bar${pct === null ? " indeterminate" : ""}`}><span style={pct === null ? undefined : { width: `${pct}%` }} /></div>
    {engine.state === "downloading" && <p className="muted small">The weights download once and are reused afterwards.</p>}
  </div>;
}

function ModelCard({ m, engine, device, onLoad }: { m: EngineModel; engine: Engine; device: string; onLoad: (name: string, confirm: boolean) => void }) {
  const loaded = engine.state === "ready" && engine.model === m.name;
  const target = device === "auto" ? autoDevice(engine) : engine.devices?.devices.find((d) => d.id === device);
  // Choosing another device has to do something for the model that is already loaded.
  const move = loaded && device !== "auto" && deviceId(device) !== deviceId(engine.device ?? "");
  // Catalog estimates use the auto device's dtype. CPU loads FP32, GPUs load BF16.
  const bytes = (d?: Device) => d?.type === "cpu" ? 4 : 2;
  const estimate = m.memory_estimate_bytes == null ? null : m.memory_estimate_bytes * bytes(target) / bytes(autoDevice(engine));
  const fits = device === "auto" ? m.fits : estimate == null || target?.total_bytes == null ? null : estimate <= target.total_bytes;
  const recommended = m.recommended && fits !== false;
  const working = busy(engine) && engine.model === m.name;
  const size = m.cached ? "Downloaded" : m.download_bytes ? `${gb(m.download_bytes)} download` : "Size unknown until online";
  const memory = estimate ? `needs about ${gb(estimate, 0)}` : null;
  return <div className={`model-card${loaded ? " selected" : ""}`}>
    <div className="row-between">
      <div><strong>{m.name}</strong>
        {recommended && <span className="badge good">Recommended here</span>}
        {m.reference && <span className="badge">Reference model</span>}
      </div>
      {loaded ? <span>{move && <button type="button" onClick={() => onLoad(m.name, false)}>Reload on {deviceLabel(target)}</button>}<span className="badge good">Loaded</span></span>
        : <button type="button" className={recommended ? "primary" : ""} disabled={busy(engine)}
            onClick={() => onLoad(m.name, !m.cached && m.download_bytes != null)}>
            {!m.cached && m.download_bytes != null ? `Download ${gb(m.download_bytes)} and load`
              : !m.cached ? "Download and load" : engine.state === "ready" ? "Switch to this model" : "Load"}</button>}
    </div>
    <p className="muted small">{m.repo} · {size}{memory && ` · ${memory}`}</p>
    {fits === false && <p className="warn small">Probably too large for {device === "auto" ? "this device" : deviceLabel(target)}. Use a cloud GPU for this one.</p>}
    {working && <Progress engine={engine} />}
  </div>;
}

export function ComputePage() {
  const { engine, error, refresh } = useEngine();
  const [where, setWhere] = useState<"here" | "cloud">("here");
  const [device, setDevice] = useState("auto");
  const [failure, setFailure] = useState<string | null>(null);
  const unavailable = error && <p className="error">{error} <button type="button" onClick={refresh}>Retry</button></p>;
  if (!engine) return error ? <div className="page narrow"><h1>Compute</h1>{unavailable}</div> : <p className="status">Checking this machine…</p>;
  const auto = autoDevice(engine);
  const devices = engine.devices?.devices ?? [];
  const load = async (name: string, confirm: boolean) => {
    setFailure(null);
    try { await engineApi.load(name, device, confirm); } catch (e) {
      const need = downloadRequired(e);
      if (need && window.confirm(`Download ${name} (${need.download_bytes ? gb(need.download_bytes) : "size unknown"}) before loading?`)) {
        try { await engineApi.load(name, device, true); } catch (e2) { setFailure(errorText(e2)); }
      } else if (!need) setFailure(errorText(e));
    }
    refresh();
  };
  const unload = async () => {
    setFailure(null);
    try { await engineApi.unload(); } catch (e) { setFailure(errorText(e)); }
    refresh();
  };
  const ready = engine.state === "ready";
  return <div className="page narrow">
    <header className="page-head">
      <h1>Compute</h1>
      <p className="lede">Tenet needs a GPU and one base model. Every steering file you create is made for that model.</p>
    </header>
    {unavailable}

    <section className="card">
      <h2><span className="step">1</span> Where Tenet runs</h2>
      <div className="choice-row" role="radiogroup" aria-label="Where Tenet runs">
        <button type="button" role="radio" aria-checked={where === "here"} className={`choice${where === "here" ? " selected" : ""}`} onClick={() => setWhere("here")}>
          <strong>This computer</strong>
          <span className="muted small">{deviceSummary(auto)}</span>
          {auto?.type === "cpu" && <span className="warn small">No GPU found. Small models only, and slowly.</span>}
        </button>
        <button type="button" role="radio" aria-checked={where === "cloud"} className={`choice${where === "cloud" ? " selected" : ""}`} onClick={() => setWhere("cloud")}>
          <strong>A cloud GPU</strong>
          <span className="muted small">Brev, RunPod, Lambda, or any machine with an NVIDIA GPU</span>
        </button>
      </div>
      {where === "here" && devices.length > 1 && <label className="inline small">Run on{" "}
        <select value={device} onChange={(e) => setDevice(e.target.value)}>
          <option value="auto">Automatic ({deviceLabel(auto)})</option>
          {devices.map((d) => <option key={d.id} value={d.id}>{deviceLabel(d)}{d.type === "cuda" && ` (${d.id})`}</option>)}
        </select></label>}
      {where === "cloud" && <div className="cloud">
        <p>Your browser always talks to the Tenet that is running. To use a cloud GPU, run Tenet on that machine
          and open it here through a secure tunnel. Your files and runs then live on the GPU machine.</p>
        <ol className="steps">
          <li><strong>Rent a GPU machine.</strong> Any provider works. Tenet targets a GPU with 24 GB of memory for chat and for building files.</li>
          <li><strong>On the GPU machine, start Tenet:</strong>
            <Copy text={'pip install "tenet-steer[app]" && tenet app --port 8000'} />
            <span className="muted small">Until the 0.1.0 package is published, install from a checkout of the repository instead.</span></li>
          <li><strong>On this computer, open a tunnel</strong> with the SSH address your provider shows:
            <Copy text="ssh -N -L 8001:127.0.0.1:8000 USER@GPU-HOST" />
            <span className="muted small">Brev, RunPod and Lambda each show an SSH command for your machine. Add <code>-N -L 8001:127.0.0.1:8000</code> to it.</span></li>
          <li><strong>Open the cloud Tenet:</strong> <a href="http://127.0.0.1:8001" target="_blank" rel="noreferrer">http://127.0.0.1:8001</a>.
            It looks exactly like this page, and this Compute page shows the cloud GPU.</li>
        </ol>
      </div>}
    </section>

    {where === "here" && <section className="card">
      <h2><span className="step">2</span> Base model</h2>
      {ready && <p className="ok">Loaded <strong>{engine.model}</strong> on {deviceLabel(engineDevice(engine))}.
        {" "}<Link to="/create">Create a steering file →</Link></p>}
      {engine.state === "error" && <p className="error">Loading failed: {engine.error}</p>}
      {failure && <p className="error">{failure}</p>}
      {busy(engine) && !engine.models.some((m) => m.name === engine.model) && <Progress engine={engine} />}
      <div className="stack">
        {engine.models.map((m) => <ModelCard key={m.name} m={m} engine={engine} device={device} onLoad={(n, c) => void load(n, c)} />)}
      </div>
      {ready && <button type="button" className="link" onClick={() => void unload()}>Unload the model to free memory</button>}
    </section>}
  </div>;
}
