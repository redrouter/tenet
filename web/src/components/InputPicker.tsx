import { useRef, useState } from "react";
import { readToken } from "../api/client";
import { uploadPath, workspaceApi, type InputEntry, type InputKind } from "../api/workspace";
import { CopyCommand, shellQuote } from "./CopyCommand";

type Props = { label: string; kind: InputKind; value: string; onChange(value: string): void;
  inputs: InputEntry[]; onUploaded(entry: InputEntry): void; disabled?: boolean };

export function InputPicker(props: Props) {
  return <Picker key={props.kind} {...props} />;
}

function Picker({ label, kind, value, onChange, inputs, onUploaded, disabled }: Props) {
  const entries = inputs.filter((entry) => entry.kind === kind && (kind !== "training-pool" || entry.source === "workspace"));
  const [mode, setMode] = useState("");
  const [file, setFile] = useState<File>();
  const [saved, setSaved] = useState<InputEntry>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const lock = useRef(false);
  const mounted = useRef<HTMLDivElement>(null);
  if (saved && !entries.some((e) => e.value === saved.value)) entries.push(saved);
  const choice = mode || (value && !entries.some((e) => e.value === value) ? "@path" : value);
  async function upload(next: File) {
    if (lock.current) return;
    lock.current = true;
    setFile(next); setBusy(true); setError("");
    try {
      const entry = await workspaceApi.uploadInput(kind, next);
      if (!mounted.current) return;
      if (!entry) throw new Error("This server does not support input uploads.");
      setSaved(entry); onUploaded(entry); onChange(entry.value); setMode("");
    } catch (err) { if (mounted.current) setError(err instanceof Error ? err.message : String(err)); }
    finally { lock.current = false; if (mounted.current) setBusy(false); }
  }
  const auth = readToken() ? ' -H "Authorization: Bearer $TENET_TOKEN"' : "";
  const command = file && `curl${auth} --data-binary ${shellQuote("@" + file.name)} ${shellQuote(location.origin + uploadPath(kind, file.name))}`;
  return <div ref={mounted}>
    <label>{label}<select value={choice} disabled={disabled || busy} onChange={(e) => {
      const next = e.target.value;
      const special = next === "@upload" || next === "@path";
      setMode(special ? next : ""); setFile(undefined); setError(""); onChange(special ? "" : next);
    }}>
      <option value="">Choose an input</option>
      {(["workspace", "bundled"] as const).map((source) => {
        const group = entries.filter((entry) => entry.source === source);
        return group.length > 0 && <optgroup key={source} label={source === "workspace" ? "Workspace" : "Bundled"}>
          {group.map((entry) => <option key={entry.value} value={entry.value}>{entry.name}</option>)}</optgroup>;
      })}
      <option value="@upload">{kind === "prompt-list" ? "Upload prompts…" : "Upload pool…"}</option>
      <option value="@path">Other server path…</option>
    </select></label>
    {choice === "@path" && <label>{label} server path<input value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)} /></label>}
    {choice === "@upload" && <label>{label} file<input type="file" disabled={disabled || busy}
      accept={kind === "prompt-list" ? ".json" : ".jsonl"} onChange={(e) => {
        const next = e.target.files?.[0]; e.target.value = ""; if (next) void upload(next);
      }} /></label>}
    {busy && <p role="status">Uploading…</p>}
    {error && <p role="alert" className="error">{error} <button type="button" disabled={disabled || busy} onClick={() => file && void upload(file)}>Retry</button></p>}
    {command && <CopyCommand lines={[{ text: command }]} />}
  </div>;
}
