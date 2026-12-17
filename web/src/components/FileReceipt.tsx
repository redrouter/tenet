import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link } from "react-router";
import { workspaceApi, type FileDetail } from "../api/workspace";
import { useLoad } from "../pages/Concept/useLoad";
import { stackQuery } from "../pages/useWorkspace";
import { CopyValue } from "./CopyValue";

export type VerifiedOutput = { name: string; behavior_digest: string };

export interface FileReceiptProps {
  path: string;
  digest: string;
  next: "inspect" | "evaluate";
  onVerified?: ((file: VerifiedOutput | null) => void) | undefined;
  runDetails?: (detail: FileDetail | undefined) => ReactNode;
}

const changedMessage = "This file changed after it was saved.";
const checkFailedMessage = "Run finished. The saved file could not be verified.";

/** The download route validates the artifact. Check the returned blob's Tenet metadata
 * as well, in case the path was replaced between the manifest and download requests. */
async function hasBehaviorDigest(blob: Blob, digest: string) {
  try {
    const prefix = await blob.slice(0, 8).arrayBuffer();
    const length = new DataView(prefix).getBigUint64(0, true);
    if (length > BigInt(blob.size - 8)) return false;
    const header = JSON.parse(await blob.slice(8, 8 + Number(length)).text());
    const metadata = header?.__metadata__;
    return metadata?.behavior_digest === digest && JSON.parse(metadata.tenet)?.digests?.behavior_digest === digest;
  } catch {
    return false;
  }
}

function DownloadFile({ name, digest, onInvalid }: { name: string; digest: string; onInvalid(message: string): void }) {
  const [pending, setPending] = useState(false);
  const [failed, setFailed] = useState(false);
  const active = useRef<AbortController>(null);
  useEffect(() => () => active.current?.abort(), []);
  async function download() {
    const controller = new AbortController();
    const { signal } = controller;
    active.current = controller;
    setPending(true);
    setFailed(false);
    try {
      const detail = await workspaceApi.file(name, { cache: "no-store", signal }).catch(() => null);
      if (signal.aborted) return;
      if (!detail) return onInvalid(checkFailedMessage);
      if (detail.manifest?.digests?.behavior_digest !== digest) return onInvalid(changedMessage);
      const blob = await workspaceApi.downloadFile(name, signal);
      const matches = await hasBehaviorDigest(blob, digest);
      if (signal.aborted) return;
      if (!matches) return onInvalid(changedMessage);
      const url = URL.createObjectURL(blob);
      Object.assign(document.createElement("a"), { href: url, download: name }).click();
      setTimeout(() => URL.revokeObjectURL(url), 0);
    } catch {
      if (!signal.aborted) setFailed(true);
    } finally {
      if (!signal.aborted) setPending(false);
    }
  }
  return <>
    <button type="button" disabled={pending} onClick={download}>{pending ? "Downloading…" : "Download steering file"}</button>
    {failed && <span role="alert">Download failed. Try again.</span>}
  </>;
}

export function FileReceipt(props: FileReceiptProps) {
  return <Receipt key={JSON.stringify([props.path, props.digest])} {...props} />;
}

function Receipt({ path, digest, next, onVerified, runDetails }: FileReceiptProps) {
  const name = path.split(/[\\/]/).pop() ?? "";
  const [detail, retry] = useLoad(() => workspaceApi.file(name, { cache: "no-store" }), name);
  const [checkError, setCheckError] = useState<string>();
  const verified = !checkError && !!digest && !!detail && typeof detail !== "string" && detail.manifest?.digests?.behavior_digest === digest;
  useEffect(() => {
    onVerified?.(verified ? { name, behavior_digest: digest } : null);
    if (verified) return () => onVerified?.(null);
  }, [verified, name, digest, onVerified]);
  const query = stackQuery([{ file: name, digest }]);

  return <>
    {verified ? <>
      <h2>Steering file saved</h2>
      <p>{name}</p>
      <CopyValue name="File path" value={path} />
      <div className="actions">
        <Link className="button primary" to={`/${next}?${query}`}>{next === "inspect" ? "Inspect this file" : "Evaluate this file"}</Link>
        <Link to={`/try?${query}`}>Try it</Link>
        <DownloadFile name={name} digest={digest} onInvalid={setCheckError} />
      </div>
    </> : detail === null ? <p role="status">Checking the saved file…</p> :
      <div className="actions">
        <p className="error" role="alert">{checkError ?? checkFailedMessage}</p>
        <button type="button" onClick={() => { setCheckError(undefined); retry(); }}>Retry file check</button>
      </div>}
    <details>
      <summary>Run details</summary>
      <p>Behavior digest <code>{digest}</code></p>
      {runDetails?.(verified ? detail : undefined)}
    </details>
  </>;
}
