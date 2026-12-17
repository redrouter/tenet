import { Link, useSearchParams } from "react-router";
import { api } from "../api/client";
import type { WorkspaceFile } from "../api/inspect";
import { useLoad } from "../pages/Concept/useLoad";
import { matchFile, stackQuery } from "../pages/useWorkspace";
import { Chip } from "./Chip";

const steps = [
  ["concept", "Choose behavior"],
  ["extract", "Create file"],
  ["inspect", "Inspect"],
  ["tune", "Tune"],
] as const;

const handoffKeys = new Set(["concept", "model", "revision", "file", "digest", "inspection", "strength"]);

export function buildStepPath(route: typeof steps[number][0], query: URLSearchParams, concept?: string) {
  const handoff = new URLSearchParams([...query].filter(([key]) => handoffKeys.has(key)));
  if (concept !== undefined) handoff.set("concept", concept);
  return `/${route}${handoff.size ? "?" + handoff : ""}`;
}

export function BuildSteps({ current, files, selectedFile, concept }: {
  current: typeof steps[number][0];
  files?: WorkspaceFile[];
  selectedFile?: WorkspaceFile | null | undefined;
  concept?: string | undefined;
}) {
  const [query] = useSearchParams();
  const name = query.get("file");
  const lookup = !!name && selectedFile === undefined && files === undefined;
  const [response] = useLoad(() => lookup ? api.get<{ files: WorkspaceFile[] }>("/api/files") : Promise.resolve(null),
    lookup ? "build-files" : "no-build-files");
  const available = files ?? (typeof response !== "string" ? response?.files : undefined) ?? [];
  const file = selectedFile === undefined ? (name ? matchFile(available, name, query.get("digest")) : undefined) : selectedFile;
  const digest = file?.behavior_digest;
  const handoff = new URLSearchParams(query);
  if (!file || file.name !== name || !digest || digest !== query.get("digest")) {
    handoff.delete("inspection");
    handoff.delete("strength");
  }
  if (file) handoff.set("file", file.name);
  else handoff.delete("file");
  if (digest) handoff.set("digest", digest);
  else handoff.delete("digest");

  return <nav className="build-steps" aria-label="Build steps">
    <ol>
      {steps.map(([route, label]) => <li key={route}>
        <Link to={buildStepPath(route, handoff, route === "extract" ? concept : undefined)} aria-current={route === current ? "step" : undefined}>
          {label}{route === current && <> <span className="build-current">Current step</span></>}
        </Link>
      </li>)}
    </ol>
    {file && digest && <div className="actions">
      <Chip>{file.name}</Chip>
      <Link to={`/evaluate?${stackQuery([{ file: file.name, digest }])}`}>Evaluate this file</Link>
    </div>}
  </nav>;
}
