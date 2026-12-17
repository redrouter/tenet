import { useState, type ReactNode } from "react";
import type { ExportReport } from "../../api/commands";
import { copyText, type CopyStatus } from "../../components/CopyCommand";
import { StatusBadge } from "../../components/StatusBadge";
import { formatInfo } from "./formats";
import { EXACTNESS_LABEL, parityMeasured, sidecarName, sidecarText } from "./exportPlan";

export function CopyServerPath({ path }: { path: string }) {
  const [status, setStatus] = useState<CopyStatus>("idle");
  return <div className="copy-value">
    <button type="button" onClick={async () => setStatus(await copyText(path, navigator.clipboard))}>Copy server path</button>
    <span role="status">{status === "copied" ? "Copied" : status === "failed" ? "Open Server path to copy it." : ""}</span>
    <details open={status === "failed" || undefined}><summary>Server path</summary><code>{path}</code></details>
  </div>;
}

export const outputName = (path: string) => path.split(/[\\/]/).filter(Boolean).at(-1) ?? path;

export function UnmeasuredRuntime() {
  return <p><StatusBadge label="Unmeasured" tone="neutral" /> Runtime match has not been measured</p>;
}

function FeatureList({ features }: { features: string[] }) {
  return <ul>{features.map((feature, index) => <li key={index}><code>{feature}</code></li>)}</ul>;
}

function downloadReport(report: ExportReport, source: string) {
  const url = URL.createObjectURL(new Blob([sidecarText(report)], { type: "application/json" }));
  const link = Object.assign(document.createElement("a"), { href: url, download: sidecarName(report, source) });
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function ExportReceipt({ report, source, saved, retryAction, failure, children }: {
  report: ExportReport; source: string; saved: boolean; retryAction?: ReactNode; failure?: ReactNode; children?: ReactNode;
}) {
  const path = saved && report.exactness !== "refused" ? report.output : null;
  const title = !path ? "Conversion blocked" : report.exactness === "approximate" ? "Approximate export" : "File saved";
  const format = formatInfo(report.target);
  const { status, ...metrics } = report.parity;
  const conditions = retryAction ? report.conditions.slice(0, -1) : report.conditions;

  return <section className="section" aria-label="Export result">
    <h2>{title}</h2>
    {path ? <p><code>{outputName(path)}</code> · {format.label}</p> : <p>{format.label}</p>}
    <div className="actions">
      {path && <CopyServerPath key={path} path={path} />}
      <button type="button" onClick={() => downloadReport(report, source)}>Download conversion report</button>
    </div>
    {failure}
    {path && format.instructions && <p>{format.instructions}</p>}
    {path && report.exactness === "exact_if" && <p><StatusBadge label="Exact under these conditions" tone="neutral" /></p>}
    {conditions.length > 0 && <ul>{conditions.map((condition, index) => <li key={index}>{condition}</li>)}</ul>}
    {report.dropped_features.length > 0 && <div>
      <p>{retryAction ? "Features this retry would remove" : path ? "Features removed" : "Features the target could not carry"}</p>
      <FeatureList features={report.dropped_features} />
      {retryAction}
    </div>}
    {parityMeasured(report) ? <p>Runtime match measured
      {Object.entries(metrics).map(([name, value]) => <span key={name}> · {name.replaceAll("_", " ")} <code>{value == null ? "not recorded" : String(value)}</code></span>)}
    </p> : <UnmeasuredRuntime />}
    {children}
    <details>
      <summary>Conversion details</summary>
      <p>Target <code>{report.target}</code> · Exactness <code>{EXACTNESS_LABEL[report.exactness]}</code> · Parity <code>{status}</code></p>
      <pre className="log">{sidecarText(report)}</pre>
    </details>
  </section>;
}
