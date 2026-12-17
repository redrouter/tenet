import type { Registered } from "../../api/inference";
import { RegisteredFileAction } from "../../components/RegisteredFileAction";
import type { useWorkspaceFiles } from "../useWorkspace";
import type { Variant } from "./grammar";

export type VariantWorkspace = Pick<ReturnType<typeof useWorkspaceFiles>, "files" | "status" | "reload">;

export function VariantWorkspaceAction({ variant, registry, workspace, appliedDigest }: {
  variant: Variant; registry: Registered[]; workspace: VariantWorkspace; appliedDigest?: string | null;
}) {
  if (variant.kind !== "steered" || variant.stack.length !== 1) return null;
  const selection = variant.stack[0]!;
  const entry = registry.find(file => file.name === selection.file);
  if (!entry) return null;
  const evaluation = appliedDigest === undefined ? undefined : { digest: appliedDigest, strength: selection.strength };
  return <RegisteredFileAction key={JSON.stringify([entry.name, evaluation])} entry={entry}
    files={workspace.files} refresh={workspace.reload} {...(evaluation && { evaluation })}
    disabled={workspace.status === "loading"} />;
}
