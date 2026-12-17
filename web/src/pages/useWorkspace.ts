import { inferenceApi } from "../api/inference";
import { useState } from "react";
import { api } from "../api/client";
import type { WorkspaceFile } from "../api/inspect";
import { useSearchParams } from "react-router";
import { workspaceApi, type ConceptEntry, isInvalid, type Manifest, type ModelSpec } from "../api/workspace";
import { useLoad } from "./Concept/useLoad";

export function useWorkspace() {
  const [config] = useLoad(workspaceApi.configuration, "workspace");
  const [override, setOverride] = useState<string>();
  const root = override ?? (config && typeof config !== "string" ? config.root : "");
  return { root, runsRoot: config && typeof config !== "string" ? config.runs_root : undefined, setRoot: setOverride, error: !root && (typeof config === "string" || config === undefined) };
}

export function workspaceFilePath(root: string, file: string) {
  const name = file.replace(/^files\//, "");
  if (!root || !name || /[\/\\]/.test(name) || name === "." || name === "..") throw new Error("Choose a workspace file.");
  return root.replace(/\/+$/, "") + "/files/" + name;
}

export function matchFile(files: WorkspaceFile[], name: string, digest: string | null) {
  return files.find((f) => f.valid !== false && f.name === name &&
    (digest === null || (!!digest && f.behavior_digest === digest)));
}

export function stackQuery(stack: readonly { file: string; digest: string; strength?: string }[]) {
  const query = new URLSearchParams();
  for (const { file, digest, strength } of stack) {
    query.append("file", file.split(/[\\/]/).pop() ?? ""); query.append("digest", digest);
    if (strength !== undefined) query.append("strength", strength);
  }
  return query;
}

export function linkedStack(query: URLSearchParams, files: WorkspaceFile[]) {
  const names = query.getAll("file"), digests = query.getAll("digest"), strengths = query.getAll("strength");
  if (!names.length || digests.length !== names.length || strengths.length !== names.length) return null;
  const stack = [];
  for (const [i, file] of names.entries()) {
    const digest = digests[i]!, strength = strengths[i]!;
    if (!matchFile(files, file, digest) || !strength.trim() || !Number.isFinite(Number(strength))) return null;
    stack.push({ file, digest, strength });
  }
  return stack;
}

export function workspaceSelection(response: { files: WorkspaceFile[] } | string | null, name: string | null, digest: string | null) {
  const files = response && typeof response !== "string" ? response.files.filter((f) => f.valid !== false) : [];
  const first = name !== null ? matchFile(files, name, digest) : digest === null ? files[0] : undefined;
  const status = response === null ? "loading" : typeof response === "string" ? "error" :
    (name !== null || digest !== null) && !first ? "stale" : files.length ? "ready" : "empty";
  const error = status === "error" ? "Reload to read workspace files." :
    status === "stale" ? "Choose a file from this workspace." : null;
  return { files, initialFile: first?.name ?? "", error, status };
}

export function useWorkspaceFiles() {
  const [query] = useSearchParams();
  const [response, reload] = useLoad(() => api.get<{ files: WorkspaceFile[] }>("/api/files"), "files");
  const [choice, setChoice] = useState<{ key: string; name: string; digest: string | null }>();
  const key = query.toString(), requested = query.get("file");
  const current = choice?.key === key ? choice : undefined;
  const selection = workspaceSelection(response, current ? current.name : requested, current ? current.digest : query.get("digest"));
  function selectFile(name: string) {
    const file = matchFile(selection.files, name, null);
    if (file) setChoice({ key, name, digest: file.behavior_digest ?? null });
  }
  const isEmpty = response !== null && typeof response !== "string" && selection.files.length === 0;
  const listedFiles = response && typeof response !== "string" ? response.files : [];
  return { ...selection, listedFiles, isEmpty, requested, reload, selectFile, clearFileSelection: () => setChoice(undefined) };
}

export function preferredModel(file: WorkspaceFile | undefined, models: ModelSpec[] | string | null, served?: string) {
  if (file) return boundModel(file, models);
  if (Array.isArray(models)) return models.find((m) => m.name === served)?.name ?? models[0]?.name;
}

export function boundConcept(manifest: Manifest, concepts: ConceptEntry[]) {
  const params = manifest.provenance?.method?.params, ref = params?.concept;
  return concepts.find((c) => !isInvalid(c) && c.name === ref?.name && c.track === params?.track &&
    (!ref.definition || c.definition_digest === ref.definition))?.name;
}

export function boundModel(file: WorkspaceFile | undefined, models: ModelSpec[] | string | null) {
  const source = file?.binding?.source;
  if (source?.hf_repo && source.revision && Array.isArray(models))
    return models.find((m) => m.repo === source.hf_repo && m.revision === source.revision)?.name;
}

export function useModelOptions() {
  const [models] = useLoad(workspaceApi.models, "models");
  const [info] = useLoad(inferenceApi.info, "inference");
  const servedModel = info && typeof info !== "string" && info.enabled && Array.isArray(models)
    ? models.find((model) => model.name === info.model && (!info.revision || model.revision === info.revision))?.name : undefined;
  const chatDevice = info && typeof info !== "string" && info.enabled && info.model ? info.device : null;
  return { models, servedModel, chatDevice };
}
