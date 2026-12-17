import type { ReactNode } from "react";
import { Link } from "react-router";
import { ApiError } from "../../api/client";
import type { Job } from "../../api/types";
import { workspaceApi } from "../../api/workspace";
import { JobStatus } from "../../components/JobStatus";
import { CopyCommand } from "../../components/CopyCommand";
import { FileReceipt, type FileReceiptProps } from "../../components/FileReceipt";
import { useEnvelope, useJob } from "../../jobs/useJob";
import { useLoad } from "../Concept/useLoad";
export { FileSelect } from "../../components/FileSelect";

export function JobDetails({ job }: { job: Job }) {
  return <>
    <JobStatus job={job} />
    <CopyCommand argv={job.argv} />
    <Link to={`/runs?${new URLSearchParams({ job: job.id })}`}>View run</Link>
  </>;
}

export function CommandJob<T>({ id, children, savedFile }: {
  id: string;
  children?: (data: T, ok: boolean) => ReactNode;
  savedFile?: (data: T, job: Job) => FileReceiptProps | undefined;
}) {
  const { job, error, retry } = useJob(id);
  const env = useEnvelope<T>(job);
  if (!job) return error ? <p className="error">{error} <button type="button" onClick={retry}>Retry</button></p> :
    <p className="status">Loading…</p>;
  const result = env && typeof env !== "string" ? env : null;
  const failure = result?.error ? <p className="error">{result.error.code}: {result.error.message}</p> :
    result && !result.ok ? <p className="error">The command failed.</p> : null;
  const receipt = result && result.data !== null ? savedFile?.(result.data, job) : undefined;
  if (receipt) {
    return <section className="section" aria-label="Submitted job">
      {failure}
      <FileReceipt key={JSON.stringify([id, job.attempt])} {...receipt}
        runDetails={(detail) => <><JobDetails job={job} />{receipt.runDetails?.(detail)}</>} />
    </section>;
  }
  return (
    <section className="section" aria-label="Submitted job">
      <JobDetails job={job} />
      {typeof env === "string" && <p className="error">{env}</p>}
      {failure}
      {result && result.data !== null && children?.(result.data, result.ok)}
    </section>
  );
}

/** A workspace file's manifest, for any page that reads the stored calibration or layer scales. */
export function useManifest<M extends object>(name: string, digest?: string) {
  const [detail] = useLoad(
    async () => {
      if (!name) return null;
      const detail = await workspaceApi.file(name).catch((error: unknown) => {
        if (error instanceof ApiError && error.status === 404) return null;
        throw error;
      });
      if (!detail) return { missing: true } as const;
      const { manifest } = detail;
      if (digest && manifest.digests?.behavior_digest !== digest) return { changed: true } as const;
      return { manifest: manifest as M };
    },
    `manifest:${name}:${digest ?? ""}`,
  );
  return detail;
}
