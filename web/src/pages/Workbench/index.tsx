import { Link, useSearchParams } from "react-router";
import { useReducer, useState } from "react";
import type { InferenceInfo } from "../../api/inference";
import { useInferenceStatus } from "../../api/inferenceStatus";
import { PageTabs } from "../../components/PageTabs";
import { useWorkspaceFiles } from "../useWorkspace";
import { Chat, useChat } from "./Chat";
import { columnsReducer, initialColumns } from "./columns";
import { DEFAULT_SETTINGS } from "./grammar";
import { PromptGrid, usePromptGrid } from "./PromptGrid";
import { compatible } from "./parts";

function Served({ info, base, file, digest }: { info: InferenceInfo; base: string; file: string | null; digest: string | null }) {
  const workspace = useWorkspaceFiles();
  const [tab, setTab] = useState("Chat");
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const registry = info.files.filter((e) => compatible(e, []));
  const linked = file !== null || digest !== null;
  const selected = linked ? registry.find((e) => e.kind === "file" && e.source === file &&
    (digest === null || e.files[0]?.behavior_digest === digest)) : registry.find((e) => e.kind === "file") ?? registry[0];
  const [columns, dispatch] = useReducer(columnsReducer, selected?.name, initialColumns);
  const [stale, setStale] = useState(linked && !selected);
  // Keep drafts, results, and abort controllers alive while the tab panels unmount.
  const chat = useChat(base, columns, settings, stale);
  const grid = usePromptGrid(base, info.revision, settings, chat.variants, stale);
  return (<>
    {stale && <div className="actions"><p>File is not registered for this model.</p><Link to="/settings">Server details</Link>
      <label>Replacement variant <select value="" onChange={(e) => {
        if (!e.target.value) return;
        const entry = registry[Number(e.target.value)];
        if (entry) dispatch({ type: "add", variant: { kind: "steered", stack: [{ file: entry.name, strength: 1 }] } });
        setStale(false);
      }}><option value="">Choose a variant</option><option value="-1">Baselines only</option>
        {registry.map((e, i) => <option value={i} key={e.name}>{e.name}</option>)}</select></label></div>}
    {workspace.status === "error" && <p>Workspace files unavailable. <button onClick={workspace.reload}>Retry</button></p>}
    {!registry.length && <Link to="/create">Create a steering file</Link>}
    <PageTabs label="Workbench" items={[{ id: "Chat", label: "Chat" }, { id: "grid", label: "Prompt grid" }]} value={tab} onChange={setTab}>
      {tab === "Chat" ? <Chat chat={chat} info={info} settings={settings} setSettings={setSettings} state={columns} dispatch={dispatch}
        workspace={workspace} blocked={stale} gridBusy={grid.running} openGrid={() => setTab("grid")} />
        : <PromptGrid grid={grid} base={base} variants={chat.variants} chatBusy={chat.busy} editComparison={() => setTab("Chat")}
          registry={info.files} workspace={workspace} />}
    </PageTabs>
  </>);
}

function Offline() {
  return <section className="section">
    <p>No model is loaded. Choose and load one on the Compute page, then come back here.</p>
    <div className="actions"><Link className="button primary" to="/compute">Open Compute</Link></div>
  </section>;
}

/** Side-by-side chat and the prompt grid on the model served at /v1 of this app. */
export default function Workbench() {
  const [query] = useSearchParams();
  const { info, refresh: retry } = useInferenceStatus();
  if (info === null) return <p className="status">Checking chat model…</p>;
  if (typeof info === "string") return <p className="error">Chat server unavailable. <button onClick={retry}>Retry</button> <Link to="/settings">Settings</Link></p>;
  return (
    <div className="page">
      <p>A steering file changes replies using the same base model.</p>
      {info.enabled && info.model ? <Served key={query.toString()} info={info} base={info.model} file={query.get("file")} digest={query.get("digest")} /> : <Offline />}
    </div>
  );
}
