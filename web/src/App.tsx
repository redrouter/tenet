import { Suspense, createElement, useEffect, useRef, useState } from "react";
import { HashRouter, Link, Navigate, NavLink, Route, Routes, useLocation, useSearchParams } from "react-router";
import { HealthContext, useHealth } from "./api/health";
import { inferenceApi } from "./api/inference";
import { InferenceStatusContext, useInferenceStatus } from "./api/inferenceStatus";
import { EmptyState } from "./components/EmptyState";
import { PageHeader } from "./components/PageHeader";
import { JobsProvider, useJobs } from "./jobs/JobsProvider";
import { PAGES, PURPOSES } from "./pages/routes";
import { useLoad } from "./pages/Concept/useLoad";
import { Activity, running } from "./v2/Activity";
import { ComputePage } from "./v2/Compute";
import { CreatePage } from "./v2/Create";
import { EngineContext, busy, engineApi, deviceLabel, engineDevice, useEngine, useEngineState } from "./v2/engine";
import { LibraryPage } from "./v2/Library";
import { TryPage } from "./v2/Try";
import "./v2/v2.css";

/** Expert pages: every capability stays reachable, outside the main path. */
export const ADVANCED = ["Concept", "Extract", "Inspect", "Tune", "Evaluate", "Export", "Distill", "Runs", "Leaderboard", "Settings"] as const;
const ADVANCED_LABEL: Record<string, string> = {
  Concept: "Concept editor", Extract: "Extract (all options)", Inspect: "Inspect layers", Tune: "Tune strength",
  Evaluate: "Evaluate", Export: "Export and import", Distill: "Distill to LoRA", Runs: "Run history",
  Leaderboard: "Leaderboard", Settings: "Settings",
};
export const pathOf = (title: string) => `/${title.toLowerCase()}`;

export function App() {
  return <HashRouter><JobsProvider><Shell /></JobsProvider></HashRouter>;
}

function ComputePill() {
  const { engine, error } = useEngine();
  let dot = "off", text = "Set up compute";
  if (error) { dot = "bad"; text = "Engine unavailable"; }
  else if (engine?.state === "ready") { dot = "ok"; text = `${engine.model} · ${deviceLabel(engineDevice(engine))}`; }
  else if (engine?.state === "downloading") {
    const p = engine.progress;
    const pct = p?.total_bytes && p.done_bytes != null ? ` ${Math.floor((100 * p.done_bytes) / p.total_bytes)}%` : "";
    dot = "busy"; text = `Downloading ${engine.model}${pct}`;
  } else if (engine?.state === "loading") { dot = "busy"; text = `Loading ${engine.model}…`; }
  else if (engine?.state === "unloading") { dot = "busy"; text = `Unloading ${engine.model}…`; }
  else if (engine?.state === "error") { dot = "bad"; text = "Model failed to load"; }
  return <NavLink to="/compute" className="pill" title="Where Tenet runs and which model is loaded">
    <span className={`dot dot-${dot}`} aria-hidden="true" />{text}
  </NavLink>;
}

function AdvancedMenu() {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const location = useLocation();
  useEffect(() => setOpen(false), [location.pathname]);
  useEffect(() => {
    if (!open) return;
    const close = (e: MouseEvent) => { if (!ref.current?.contains(e.target as Node)) setOpen(false); };
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") { setOpen(false); ref.current?.querySelector("button")?.focus(); } };
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => { document.removeEventListener("mousedown", close); document.removeEventListener("keydown", esc); };
  }, [open]);
  const active = ADVANCED.some((p) => location.pathname.startsWith(pathOf(p)));
  return <div className="menu" ref={ref} onBlur={(e) => { if (e.relatedTarget && !e.currentTarget.contains(e.relatedTarget)) setOpen(false); }}>
    <button type="button" className={`tab${active ? " active" : ""}`} aria-expanded={open} onClick={() => setOpen(!open)}>Advanced ▾</button>
    {open && <nav aria-label="Advanced" className="menu-panel">
      <p className="muted small">Expert tools. The main path above covers the usual work.</p>
      {ADVANCED.map((p) => <Link key={p} to={pathOf(p)} onClick={() => setOpen(false)}>{ADVANCED_LABEL[p]}</Link>)}
    </nav>}
  </div>;
}

function ActivityButton({ onClick }: { onClick: () => void }) {
  const { state } = useJobs();
  const live = Object.values(state.byId).filter(running).length;
  return <button type="button" className="tab" onClick={onClick}>
    Activity{live > 0 && <span className="count">{live}</span>}
  </button>;
}

function TopBar({ openActivity }: { openActivity: () => void }) {
  return <header className="topbar">
    <Link to="/" className="brand">Tenet</Link>
    <nav aria-label="Main" className="topnav">
      <NavLink className="tab" to="/create">Create</NavLink>
      <NavLink className="tab" to="/try">Try</NavLink>
      <NavLink className="tab" to="/library">Library</NavLink>
    </nav>
    <div className="topbar-right">
      <ActivityButton onClick={openActivity} />
      <AdvancedMenu />
      <ComputePill />
    </div>
  </header>;
}

/** First visit: set up compute; otherwise go where the work is. */
function Home() {
  const { engine, error } = useEngine();
  if (!engine && error) return <Navigate to="/compute" replace />;
  if (!engine) return <p className="status">Checking Tenet…</p>;
  if (engine.state !== "ready" && !busy(engine)) return <Navigate to="/compute" replace />;
  return <Navigate to="/create" replace />;
}

/** Old links into the Workbench open Try with the same file. */
function WorkbenchRedirect() {
  const [query] = useSearchParams();
  return <Navigate to={`/try?${query.toString()}`} replace />;
}

/** Files built since the model was loaded must be in the list before the page reads its link. */
function CompareInDetail() {
  const { refresh } = useInferenceStatus();
  const [ready, setReady] = useState(false);
  useEffect(() => {
    void engineApi.reloadFiles().catch(() => {}).then(() => { refresh(); setReady(true); });
  }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return ready ? createElement(PAGES.Workbench!) : <p className="status">Loading…</p>;
}

function Shell() {
  const { health, refresh: refreshHealth } = useHealth();
  const [info, refreshInference] = useLoad(inferenceApi.info, "inference");
  const { refresh: refreshJobs } = useJobs();
  const engine = useEngineState();
  const [activity, setActivity] = useState(false);
  const opener = useRef<HTMLElement | null>(null);
  useEffect(() => { if (!activity) opener.current?.focus(); }, [activity]);
  // Check /api/inference again when the engine's state or model changes, not on the first report.
  const engineKey = engine.engine ? `${engine.engine.state} ${engine.engine.model ?? ""}` : null;
  const lastEngineKey = useRef<string | null>(null);
  useEffect(() => {
    if (engineKey === null) return;
    if (lastEngineKey.current !== null && lastEngineKey.current !== engineKey) refreshInference();
    lastEngineKey.current = engineKey;
  }, [engineKey]); // eslint-disable-line react-hooks/exhaustive-deps
  const refresh = () => { refreshHealth(); refreshInference(); engine.refresh(); void refreshJobs(); };
  // While the connection is checked again, keep the open page and what the user typed there.
  const lastHealth = useRef(health);
  if (health) lastHealth.current = health;
  const connected = (health ?? lastHealth.current)?.kind === "connected";
  // The engine is read every few seconds, so it notices first that the server stopped or came back.
  useEffect(() => {
    if (engine.error ? health?.kind === "connected" : health?.kind === "failed") refreshHealth();
    if (!engine.error && typeof info === "string") refreshInference();
  }, [engine.error]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <EngineContext.Provider value={engine}>
      <HealthContext.Provider value={{ health, refresh }}>
        <InferenceStatusContext.Provider value={{ info, refresh: refreshInference }}>
          <div className="app">
            <div className="topbar-wrap" inert={activity}>
              <TopBar openActivity={() => { opener.current = document.activeElement as HTMLElement; setActivity(true); }} />
            </div>
            <main className="main" inert={activity}>
              {health?.kind === "failed" && (health.status === 401
                ? <div className="empty-state">
                    <p role="alert">{health.hadToken ? "The server rejected this token" : "This server requires an API token"}</p>
                    <Link className="button primary" to="/settings#api-token">Enter API token</Link>
                  </div>
                : <div role="alert"><EmptyState message="Can't reach the Tenet server" action={{ label: "Retry connection", onClick: refresh }} /></div>)}
              {health === null && !connected && <p className="status" role="status">Connecting…</p>}
              <Suspense fallback={<p className="status">Loading…</p>}>
                <Routes>
                  <Route path="/" element={connected ? <Home /> : null} />
                  <Route path="/compute" element={connected ? <ComputePage /> : null} />
                  <Route path="/create" element={connected ? <CreatePage /> : null} />
                  <Route path="/try" element={connected ? <TryPage /> : null} />
                  <Route path="/library" element={connected ? <LibraryPage /> : null} />
                  <Route path="/workbench" element={<WorkbenchRedirect />} />
                  <Route path="/workbench-expert" element={<div className="advanced">
                    <div className="advanced-head">
                      <p className="crumb"><Link to="/try">Try</Link> › Compare in detail</p>
                      <PageHeader title="Compare in detail" purpose="Several files, a system-prompt baseline, decoding settings and a prompt grid." />
                    </div>
                    {connected ? <CompareInDetail /> : null}
                  </div>} />
                  {ADVANCED.map((p) => (
                    <Route key={p} path={pathOf(p)} element={<div className="advanced">
                      <div className="advanced-head">
                        <p className="crumb"><Link to="/">Tenet</Link> › Advanced</p>
                        <PageHeader title={ADVANCED_LABEL[p] ?? p} purpose={PURPOSES[p]} />
                      </div>
                      {p === "Settings" || connected ? createElement(PAGES[p]!) : null}
                    </div>} />
                  ))}
                  <Route path="*" element={<p className="empty">No page at this address. <Link to="/">Start</Link></p>} />
                </Routes>
              </Suspense>
            </main>
            {activity && <Activity onClose={() => setActivity(false)} />}
          </div>
        </InferenceStatusContext.Provider>
      </HealthContext.Provider>
    </EngineContext.Provider>
  );
}
