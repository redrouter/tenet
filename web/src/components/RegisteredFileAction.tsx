import { useState } from "react";
import { Link, Navigate } from "react-router";
import { ApiError, readToken } from "../api/client";
import type { Registered } from "../api/inference";
import type { WorkspaceFile } from "../api/inspect";
import { registeredImportPath, workspaceApi } from "../api/workspace";
import { matchFile, stackQuery } from "../pages/useWorkspace";
import { CopyCommand, shellQuote } from "./CopyCommand";
import { StatusBadge } from "./StatusBadge";

export function isRegisteredFile(entry: Registered) {
  return entry.kind === "file" && entry.files.length === 1;
}

const changedSinceComparison = {
  message: "The served file changed since this comparison. Run the comparison again.",
  retry: false,
};

function importError(error: unknown, filename: string, evaluating: boolean) {
  const fallback = { message: "Could not add the served file to your workspace.", retry: true };
  if (!(error instanceof ApiError)) return fallback;
  if (error.status === 404) return { message: "Chat is off or this variant is no longer registered.", retry: true };
  if (error.status === 413) return { message: "The registered variant name is too long to import.", retry: false };
  if (error.status === 503) return { message: "The workspace is unavailable.", retry: true };
  let detail: { code?: string; message?: string } | undefined;
  try { detail = JSON.parse(error.body)?.detail; } catch { /* The server may return a non-JSON error. */ }
  if (error.status === 409 && detail?.code === "workspace_name_conflict") {
    if (evaluating) return changedSinceComparison;
    return { message: `A different file named ${filename} is already in your workspace. Rename or remove it, then try again.`, retry: true };
  }
  if (error.status === 409 && detail?.code === "registered_file_changed") {
    if (evaluating) return changedSinceComparison;
    return { message: "The served file changed since it was loaded. Load the model again on the Compute page.", retry: true };
  }
  if (error.status === 422) {
    const reason = detail?.code === "profile_not_importable" ? "Choose a single steering file." :
      detail?.code === "name_not_importable" ? "The served file's name is not a valid workspace filename." : fallback.message;
    return { message: typeof detail?.message === "string" ? detail.message : reason, retry: false };
  }
  return fallback;
}

function evaluateUrl(file: string, digest: string, strength: number) {
  return `/evaluate?${stackQuery([{ file, digest, strength: String(strength) }])}`;
}

export function RegisteredFileAction({ entry, files, refresh, evaluation, disabled = false, primary = false }: {
  entry: Registered; files: WorkspaceFile[]; refresh(): void; evaluation?: { digest: string | null; strength: number };
  disabled?: boolean; primary?: boolean;
}) {
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<ReturnType<typeof importError>>();
  const [destination, setDestination] = useState<string>();
  if (!isRegisteredFile(entry)) return null;
  if (destination) return <Navigate to={destination} />;
  const digest = evaluation ? evaluation.digest : entry.files[0]?.behavior_digest;
  const existing = digest && matchFile(files, entry.source, digest);
  if (evaluation && (error === changedSinceComparison || !digest || (!existing && matchFile(files, entry.source, null)))) {
    return <p className="error" role="alert">{changedSinceComparison.message}</p>;
  }
  if (existing) {
    return evaluation && digest ? <Link to={evaluateUrl(existing.name, digest, evaluation.strength)}>Evaluate this variant</Link> :
      <span role="status"><StatusBadge label="In workspace" tone="success" /></span>;
  }
  const label = evaluation ? "Evaluate this variant" : "Add to workspace";
  const auth = readToken() ? ' -H "Authorization: Bearer $TENET_TOKEN"' : "";
  const url = shellQuote(location.origin + registeredImportPath);
  const body = shellQuote(JSON.stringify({ name: entry.name }));
  return <>
    <div className="actions">
      <button type="button" className={primary ? "primary" : undefined} disabled={pending || disabled || error?.retry === false}
        onClick={async () => {
          setError(undefined);
          setPending(true);
          try {
            const { file } = await workspaceApi.importRegistered(entry.name);
            refresh();
            if (evaluation) {
              if (digest && file.behavior_digest === digest) setDestination(evaluateUrl(file.name, digest, evaluation.strength));
              else setError(changedSinceComparison);
            }
          } catch (err) {
            setError(importError(err, entry.source, !!evaluation));
          } finally {
            setPending(false);
          }
        }}>{pending ? "Adding to workspace…" : label}</button>
      {error?.retry !== false && <CopyCommand buttonLabel="Copy import command"
        lines={[{ text: `curl -X POST ${url} -H 'Content-Type: application/json'${auth} --data ${body}` }]} />}
    </div>
    {error && <p className="error" role="alert">{error.message}</p>}
  </>;
}
