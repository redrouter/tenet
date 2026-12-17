import { useContext, useState } from "react";
import { Link } from "react-router";
import type { InferenceInfo } from "../api/inference";
import { InferenceStatusContext } from "../api/inferenceStatus";
import { EmptyState } from "./EmptyState";
import { isRegisteredFile, RegisteredFileAction } from "./RegisteredFileAction";

export function SteeringFileEmptyState({ refresh, inference }: { refresh(): void; inference?: InferenceInfo | string | null }) {
  const info = useContext(InferenceStatusContext)?.info ?? inference;
  const [alias, setAlias] = useState("");
  const files = info && typeof info !== "string" && info.enabled ? info.files?.filter(isRegisteredFile) ?? [] : [];
  const entry = files.find(file => file.name === alias) ?? files[0];
  if (!entry) return <EmptyState message="Create a steering file to get started" action={{ label: "Create steering file", to: "/create" }} />;
  return <div className="empty-state">
    {files.length > 1 ? <label className="form-row">Registered variant
      <select value={entry.name} onChange={e => setAlias(e.target.value)}>
        {files.map(file => <option key={file.name}>{file.name}</option>)}
      </select>
    </label> : <p>Registered variant <code>{entry.name}</code></p>}
    <RegisteredFileAction key={entry.name} entry={entry} files={[]} refresh={refresh} primary />
    <Link to="/create">Create steering file</Link>
  </div>;
}
