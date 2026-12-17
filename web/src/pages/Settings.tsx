import { useContext, useEffect, useRef, useState } from "react";
import { Link, useLocation } from "react-router";
import { TOKEN_KEY, readToken } from "../api/client";
import { formatDeviceMemory, getDevices, type Device } from "../api/devices";
import { HealthContext } from "../api/health";
import { useInferenceStatus } from "../api/inferenceStatus";
import { workspaceApi } from "../api/workspace";
import { CopyCommand } from "../components/CopyCommand";
import { StatusBadge } from "../components/StatusBadge";
import { TaskForm } from "../components/TaskForm";
import { useLoad } from "./Concept/useLoad";
import { serveArgv } from "./Workbench/grammar";

const THEME_KEY = "tenet.theme";
function readTheme() {
  const theme = localStorage.getItem(THEME_KEY);
  return theme === "light" || theme === "dark" ? theme : "system";
}

export function applySavedTheme() {
  document.documentElement.dataset.theme = readTheme();
}

function deviceLabel(id: string) {
  const [type, ordinal] = id.split(":");
  switch (type) {
    case "cpu": return "CPU";
    case "mps": return "Apple GPU";
    case "cuda": return ordinal === undefined ? "NVIDIA GPU" : `NVIDIA GPU ${ordinal}`;
    default: return "Unknown device";
  }
}

export function Settings() {
  const { health, refresh } = useContext(HealthContext);
  const connection = health?.kind === "connected" ? health.health : null;
  const { info, refresh: refreshInference } = useInferenceStatus();
  const [workspace, refreshWorkspace] = useLoad(() => connection ? workspaceApi.configuration() : Promise.resolve(undefined), `workspace-${!!connection}`);
  const [inventory, refreshDevices] = useLoad(() => connection ? getDevices() : Promise.resolve(undefined), `devices-${!!connection}`);
  const [theme, setTheme] = useState(readTheme);
  const [token, setToken] = useState(readToken() ?? "");
  const [saved, setSaved] = useState(false);
  const tokenField = useRef<HTMLInputElement>(null);
  const { hash, key } = useLocation();
  useEffect(() => {
    if (hash === "#api-token") tokenField.current?.focus();
  }, [hash, key]);

  const save = () => {
    if (token.trim()) localStorage.setItem(TOKEN_KEY, token.trim());
    else localStorage.removeItem(TOKEN_KEY);
    setSaved(true);
    refresh();
  };

  const tokenFeedback = saved && (health === null ? "Checking connection…"
    : health.kind === "connected" ? "Connected"
    : health.status === 401 ? (health.hadToken ? "Token rejected" : "API token required")
    : "Connection check failed");
  const rejected = saved && health?.kind === "failed" && health.status === 401;
  const server = info && typeof info !== "string" ? info : null;
  const servingId = server?.enabled ? server.device : null;
  // Inference reports PyTorch's device ID. Inventory and the CLI spell the Apple GPU "mps".
  const servingDevice = servingId?.replace(/^mps:0$/, "mps");
  const config = workspace && typeof workspace !== "string" ? workspace : null;
  const devices = inventory && typeof inventory !== "string" ? inventory.devices : [];
  const autoDevice = inventory && typeof inventory !== "string" ? inventory.auto
    : inventory === undefined ? connection?.device : undefined;
  const autoDeviceName = devices.find((device) => device.id === autoDevice)?.name;
  const extraDevices = new Set([servingDevice, inventory === undefined ? autoDevice : undefined]);
  const deviceRow = (id: string, device?: Device) => {
    const { memory, inUse } = device ? formatDeviceMemory(device) : { memory: "", inUse: "" };
    return <tr key={id}>
      <th scope="row">{deviceLabel(id)}</th>
      <td>{device?.name}</td>
      <td className="mono">{memory || "Unmeasured"}</td>
      <td className="mono">{inUse || "Unmeasured"}</td>
      <td>{id === servingDevice && <StatusBadge label="Chat model in use" tone="success" />}</td>
    </tr>;
  };

  return <div className="page">
    <section className="section">
      <h2>Connection</h2>
      <TaskForm label="Connection" onSubmit={save} busy={saved && health === null}>
        <div className="form-row"><label htmlFor="api-token">API token</label>
        <div className="field-action">
          <input id="api-token" ref={tokenField} type="password" autoComplete="off" value={token}
            aria-describedby={tokenFeedback ? "api-token-feedback" : undefined} aria-invalid={rejected || undefined}
            onChange={(e) => { setToken(e.target.value); setSaved(false); }} />
          <button className="primary" type="submit" disabled={saved && health === null}>Save token</button>
        </div></div>
        {saved && <p id="api-token-feedback" className={health?.kind === "failed" ? "error" : "status"} role="status">{tokenFeedback}</p>}
      </TaskForm>
    </section>

    <section className="section">
      <h2>Model and devices</h2>
      {connection && <>
        {info === null && <p>Checking chat model…</p>}
        {typeof info === "string" && <p>Chat model unavailable. <button onClick={refreshInference}>Retry</button></p>}
        {server?.enabled && <p><Link to="/try">Open Try</Link></p>}
        {server && !server.enabled && <p>No chat model loaded. <Link to="/compute">Load a model</Link></p>}
        {autoDevice && <dl className="kv"><div><dt>Automatic device for new jobs</dt><dd>{deviceLabel(autoDevice)}
          {autoDeviceName && ` (${autoDeviceName})`}
        </dd></div></dl>}
        {(devices.length > 0 || servingDevice || autoDevice) && <div className="table-wrap">
          <table className="table" aria-label="Device inventory">
            <thead><tr><th>Device</th><th>Name</th><th>Memory</th><th>Memory in use</th><th>Chat status</th></tr></thead>
            <tbody>
              {devices.map((device) => deviceRow(device.id, device))}
              {[...extraDevices].map((id) => id && !devices.some((device) => device.id === id) && deviceRow(id))}
            </tbody>
          </table>
        </div>}
        {inventory === null && <p>Loading devices…</p>}
        {inventory && typeof inventory !== "string" && !devices.length && <p>No devices reported.</p>}
        {typeof inventory === "string" && <p>Device inventory unavailable. <button onClick={refreshDevices}>Retry</button></p>}
      </>}
    </section>

    <section className="section">
      <h2>Appearance</h2>
      <label className="form-row">Theme
        <select value={theme} onChange={(e) => {
          localStorage.setItem(THEME_KEY, e.target.value);
          applySavedTheme();
          setTheme(readTheme());
        }}>
          <option value="system">System</option><option value="light">Light</option><option value="dark">Dark</option>
        </select>
      </label>
    </section>

    {connection && <details><summary>Server details</summary>
      <dl className="kv">
        <div><dt>Version</dt><dd><code>{connection.version}</code></dd></div>
        {server?.revision && <div><dt>Revision</dt><dd><code>{server.revision}</code></dd></div>}
        {servingId && <div><dt>Chat device ID</dt><dd><code>{servingId}</code></dd></div>}
        {server?.enabled && <div><dt>Chat template</dt><dd>Model default</dd></div>}
        {config && <div><dt>Workspace</dt><dd><code>{config.root}</code></dd></div>}
        {config?.runs_root && <div><dt>Runs</dt><dd><code>{config.runs_root}</code></dd></div>}
        {server?.files_dir && <div><dt>Files</dt><dd><code>{server.files_dir}</code></dd></div>}
      </dl>
      {workspace === null && <p>Loading workspace…</p>}
      {typeof workspace === "string" && <button onClick={refreshWorkspace}>Retry workspace</button>}
      {server?.files.map((entry) => <p key={entry.name}>{entry.name} · {entry.kind}</p>)}
      {server?.skipped.map((entry) => <p key={entry.source}>{entry.source} · {entry.reason}</p>)}
      {server?.model && servingDevice && server.files_dir && <>
        <h3>Serve API</h3><CopyCommand argv={serveArgv(server.model, server.files_dir, servingDevice)} />
        {config && <><h3>App launch</h3><CopyCommand argv={["app", "--model", server.model, "--device", servingDevice, "--workspace", config.root,
          ...(config.runs_root ? ["--runs", config.runs_root] : []), ...(server.files_dir !== config.root.replace(/\/+$/, "") + "/files" ? ["--files", server.files_dir] : [])]} /></>}
      </>}
    </details>}
  </div>;
}
