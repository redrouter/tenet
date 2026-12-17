import { useState } from "react";
import type { WorkspaceFile } from "../api/inspect";

export function FileSelect({ label, value, files, onChange, external, disabled }: {
  label: string; value: string; files: WorkspaceFile[]; onChange(name: string): void;
  external?: { path: string; onChangePath(path: string): void }; disabled?: boolean;
}) {
  const [other, setOther] = useState(false);
  const valid = files.filter((f) => f.valid !== false);
  const custom = external && !value && (other || !!external.path);
  return <>
    <label className="form-row">{label}
      <select disabled={disabled} value={custom ? "@other" : valid.some((f) => f.name === value) ? value : ""} onChange={(e) => {
        const next = e.target.value;
        setOther(next === "@other");
        if (next !== "@other") external?.onChangePath("");
        onChange(next === "@other" ? "" : next);
      }}>
        <option value="">Choose a file</option>
        {valid.map((f) => <option key={f.name} value={f.name}>{f.name}</option>)}
        {external && <option value="@other">Other server file…</option>}
      </select>
    </label>
    {custom && <label>{label} server path<input disabled={disabled} value={external.path} onChange={(e) => external.onChangePath(e.target.value)} /></label>}
  </>;
}
