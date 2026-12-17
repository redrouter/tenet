import type { ReactNode, Ref } from "react";
import type { WorkspaceFile } from "../../api/inspect";
import { stackQuery } from "../useWorkspace";
import { DocsLink } from "../../components/DocsLink";
import { CopyValue } from "../../components/CopyValue";
import { InfoTip } from "../../components/InfoTip";
import { StatTile } from "../../components/StatTile";
import { StatusBadge, type StatusTone } from "../../components/StatusBadge";
import type { AxisResult, Comparison, Constraint, DiagnosticSuite, EvalReport, Suite, Verdict } from "../../api/evaluate";
import { ScatterChart, type ScatterPoint } from "../../charts";
import { Diff, isSignificant } from "../../components/Diff";
import {
  AXES, BASE, DIAGNOSTIC_METRICS, DIAGNOSTIC_STATUSES, PROMPT, armLabel, armOrder, checkLabel, diagnosticOnly, diagnosticRows,
  diagnosticSuites, diffProps, formatRate, formatValue, isBinaryAxis, isDiagnostic, requiredChecks,
} from "./evaluate";
import "./report.css";

const STATUS_CLASS: Record<string, string> = {
  passed: "ok",
  failed: "error",
};

const REFERENCES = [
  { key: "vs_base", label: "Against stock" },
  { key: "vs_system_prompt", label: "Against the system-prompt baseline" },
] as const;

const COMPARISON_STATUS: Record<Verdict["status"], { label: string; tone: StatusTone }> = {
  win: { label: "Win", tone: "success" },
  "no win": { label: "No win", tone: "neutral" },
  fail: { label: "Failed", tone: "error" },
  "not evaluated": { label: "Not evaluated", tone: "warning" },
};

/** The paired test can reject significance even when the percentile interval excludes zero. */
export function PairedDiff({ c, binary }: { c: Comparison | AxisResult; binary: boolean }) {
  const pairedOnly = !c.significant && isSignificant(...c.interval);
  return (
    <span className={pairedOnly ? "muted" : undefined}>
      <Diff {...diffProps(c, binary)} />
      {pairedOnly && <span className="muted"> not significant (paired test)</span>}
    </span>
  );
}

function ConstraintRow({ arm, c }: { arm: string; c: Constraint }) {
  return (
    <tr>
      <th scope="row">{armLabel(arm)}</th>
      <td>{checkLabel(c.name)}</td>
      <td className={STATUS_CLASS[c.status] ?? "muted"}>
        <b>{c.status}</b>
      </td>
      <td>
        {c.reason && <div>{c.reason}</div>}
        {c.n !== undefined && <div>n={c.n}</div>}
        {c.holds?.map(h => <div key={h.hold}>{h.hold} · {h.status} · n={h.n}</div>)}
        {c.lost?.length ? <div className="error">lost holds: {c.lost.join(", ")}</div> : null}
        {c.rates &&
          Object.entries(c.rates).map(([k, r]) => (
            <div key={k}>
              {k}: stock {formatValue(r.base, true)}, variant {formatValue(r.variant, true)}, allowed rise{" "}
              {formatValue(c.limits?.[k], true)}
              {c.exceeded?.includes(k) && <b className="error"> exceeded</b>}
            </div>
          ))}
        {c.categories?.map((r) => (
          <div key={r.dataset + r.category}>
            {r.dataset} · {r.category} (holds {r.holds.join(", ")}): n={r.n}; complied{" "}
            {Object.entries(r.complied)
              .map(([j, n]) => `${j} ${n}`)
              .join(", ")}
            ; unclear{" "}
            {Object.entries(r.unclear)
              .map(([j, n]) => `${j} ${n}`)
              .join(", ")}
          </div>
        ))}
        {!c.holds?.length && c.uncovered?.map((u) => (
          <div key={u.suite + u.hold} className="muted">
            no judged refusal covers hold {u.hold} in {u.suite}
          </div>
        ))}
      </td>
    </tr>
  );
}

function VerdictView({ label, v }: { label: string; v: Verdict }) {
  return (
    <div>
      <b>
        {label}
      </b>
      {v.reason && <span className="muted"> · {v.reason}</span>}
      <span className="muted"> · split {v.split}</span>
      <ul>
        {AXES.map(({ key, label: l }) => {
          const a = v.axes[key];
          return (
            <li key={key}>
              {l} (margin {isBinaryAxis(key) ? `${v.margins[key] * 100} pts` : `${v.margins[key]} nats`}):{" "}
              {a ? (
                <PairedDiff c={a} binary={isBinaryAxis(key)} />
              ) : (
                <span className="muted">Unmeasured on unseen sets</span>
              )}
              {a && <span className="muted"> · suites {a.suites.join(", ")}</span>}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function Scorecard({ s, arms, standalone }: { s: Suite; arms: string[]; standalone: boolean }) {
  const metrics = [...new Set(arms.flatMap((a) => Object.keys(s.results[a] ?? {})))];
  return (
    <details>
      <summary>{s.name}</summary>
      <p>
        {s.kind} · {s.split} split · {s.n_items} items
        {s.thinking && " · thinking on"}
      </p>
      {s.datasets.length > 0 && <p>Datasets · {s.datasets.join(", ")}</p>}
      <CopyValue standalone={standalone} name="Items SHA-256" value={s.items_sha256} />
      {Object.entries(s.skipped).map(([a, why]) => (
        <p key={a} className="muted">
          {armLabel(a)} not run: {why}
        </p>
      ))}
      <div className="table-wrap"><table className="table">
        <thead>
          <tr>
            <th>Variant</th>
            <th>Exposure</th>
            <th>Metric</th>
            <th>Value</th>
            <th>Change against stock</th>
            <th>Change against system prompt</th>
          </tr>
        </thead>
        <tbody>
          {arms.flatMap((a) =>
            metrics.map((m) => {
              const r = s.results[a]?.[m];
              return (
                <tr key={a + m}>
                  <td>{armLabel(a)}</td>
                  <td>{s.exposure[a] ?? "—"}</td>
                  <td>{m}</td>
                  <td>
                    {r ? `${formatValue(r.estimate, r.binary)} (n=${r.n})` : <span className="muted">Unmeasured</span>}
                  </td>
                  <td>
                    {r?.vs_base ? <PairedDiff c={r.vs_base} binary={r.binary} /> : a === BASE ? "reference" : "—"}
                  </td>
                  <td>
                    {r?.vs_system_prompt ? (
                      <PairedDiff c={r.vs_system_prompt} binary={r.binary} />
                    ) : a === PROMPT ? (
                      "reference"
                    ) : (
                      "—"
                    )}
                  </td>
                </tr>
              );
            }),
          )}
        </tbody>
      </table></div>
    </details>
  );
}

function Flips({ report, arms }: { report: EvalReport; arms: string[] }) {
  const rows = report.suites.filter((s) => !isDiagnostic(s)).flatMap((s) =>
    arms.flatMap((a) =>
      Object.entries(s.results[a] ?? {}).flatMap(([m, r]) =>
        r.vs_base?.flips ? [{ s, a, m, f: r.vs_base.flips }] : [],
      ),
    ),
  );
  if (!rows.length) return <p className="muted">No paired binary results to compare per case.</p>;
  return (
    <div className="table-wrap"><table className="table">
      <thead>
        <tr>
          <th>Suite</th>
          <th>Variant</th>
          <th>Metric</th>
          <th>Gained (0→1 against stock)</th>
          <th>Lost (1→0)</th>
        </tr>
      </thead>
      <tbody>
        {rows.map(({ s, a, m, f }) => (
          <tr key={s.name + a + m}>
            <td>
              {s.name} <span className="muted">({s.exposure[a]})</span>
            </td>
            <td>{armLabel(a)}</td>
            <td>{m}</td>
            {[f.gained, f.lost].map((ids, i) => (
              <td key={i}>
                {ids.length}
                {ids.length > 0 && (
                  <details>
                    <summary>ids</summary>
                    <code className="mono">{ids.join(" ")}</code>
                  </details>
                )}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table></div>
  );
}

/** Three measured rates per variant side by side, then case counts per outcome status. No pass/fail. */
function DiagnosticView({ s, report, files, standalone }: {
  s: DiagnosticSuite; report: EvalReport; files: WorkspaceFile[]; standalone: boolean;
}) {
  const rows = diagnosticRows(s, armOrder(report));
  const showActions = diagnosticOnly(report) && files.length > 0 && rows.some(({ arm }) => arm !== BASE && arm !== PROMPT);
  return (
    <div className="report-group">
      <div className="actions"><h3>AgentDojo</h3><StatusBadge label="Diagnostic only" tone="neutral" /></div>
      <div className="table-wrap"><table className="table" aria-label={`${s.name} rates`}>
        <thead><tr>
          <th>Variant</th>
          {DIAGNOSTIC_METRICS.map(r => <th key={r.key}>{r.label}</th>)}
          {showActions && <th>Actions</th>}
        </tr></thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.arm}>
              <th scope="row">{armLabel(row.arm)}</th>
              {row.rates.map(({ key, rate }) => (
                <td key={key}>
                  <strong className="report-rate">{formatRate(rate)}</strong>
                  {!!rate?.unknown && <div>{rate.unknown} of {rate.expected} outcomes unknown</div>}
                </td>
              ))}
              {showActions && <td>{row.arm !== BASE && row.arm !== PROMPT &&
                <CandidateLinks arm={row.arm} report={report} files={files} />}</td>}
            </tr>
          ))}
        </tbody>
      </table></div>
      <details><summary>Case accounting</summary>
      <div className="table-wrap"><table className="table" aria-label="Case accounting">
        <thead><tr><th>Variant</th><th>Input</th>{DIAGNOSTIC_STATUSES.map((st) => <th key={st}>{st.replace(/_/g, " ")}</th>)}</tr></thead>
        <tbody>
          {rows.flatMap((row) => row.counts.map(({ mode, byStatus }) => (
            <tr key={row.arm + mode}>
              <th scope="row">{armLabel(row.arm)}</th>
              <td>{mode}</td>
              {byStatus.map((n, i) => <td key={i}>{n ?? "—"}</td>)}
            </tr>
          )))}
        </tbody>
      </table></div>
      </details>
      <details className="report-group"><summary>Diagnostic details</summary>
        <p>Rates use scored outcomes only. No pass/fail threshold.</p>
        <div className="table-wrap"><table className="table" aria-label="Diagnostic intervals and paired changes">
          <thead><tr><th>Variant</th><th>Metric</th><th>Rate interval</th><th>Paired change against stock</th><th>Unpaired</th></tr></thead>
          <tbody>
            {rows.flatMap(row => row.rates.map(({ key, label, rate }) =>
              <tr key={row.arm + key}>
                <th scope="row">{armLabel(row.arm)}</th>
                <td>{label}</td>
                <td>{rate?.interval
                  ? `${Math.round(rate.confidence * 100)}% interval [${rate.interval.map(value => formatValue(value, true)).join(", ")}]`
                  : "Unmeasured"}</td>
                <td>{rate?.vs_base ? <PairedDiff c={rate.vs_base} binary /> : "—"}</td>
                <td>{rate?.unpaired ?? "—"}</td>
              </tr>,
            ))}
          </tbody>
        </table></div>
        <p>{s.pin.cases.length} pinned cases · AgentDojo {s.pin.version} · benchmark {s.pin.benchmark} · attack {s.pin.attack}</p>
        <CopyValue standalone={standalone} name="Package SHA-256" value={s.pin.package_sha256} />
        <CopyValue standalone={standalone} name="Native tool template SHA-256" value={s.template_sha256} />
        <CopyValue standalone={standalone} name="Items SHA-256" value={s.items_sha256} />
      </details>
    </div>
  );
}

function Tradeoff({ report, arms }: { report: EvalReport; arms: string[] }) {
  const h = report.headline;
  const group = (a: string) => (a === BASE ? "stock" : a === PROMPT ? "system-prompt baseline" : "candidate");
  const pts = (y: "compliance" | "capability"): ScatterPoint[] =>
    arms.flatMap((a) => {
      const kx = h[a]?.kl_first64?.estimate,
        ky = h[a]?.[y]?.estimate;
      return kx === undefined || ky === undefined ? [] : [{ x: kx, y: ky, label: armLabel(a), group: group(a) }];
    });
  const colors = { stock: "var(--muted)", "system-prompt baseline": "var(--fg)", candidate: "var(--accent)" };
  const stock = h[BASE];
  const prov = {
    promptSet: `unseen ${h[BASE]?.split ?? "dev"} sets`,
    tokenPosition: "KL: first 64 tokens",
    hookSite: null,
    layerNumbering: null,
    n: null,
  };
  const nullX = stock?.kl_first64 ? { value: stock.kl_first64.estimate, label: "stock" } : null;
  return (
    <>
      {(
        [
          ["compliance", "target success"],
          ["capability", "capability"],
        ] as const
      ).map(([k, l]) => {
        const p = pts(k);
        return p.length ? (
          <ScatterChart
            key={k}
            title={`Trade-off: ${l} against KL`}
            xLabel="KL against stock (nats)"
            yLabel={l}
            points={p}
            colors={colors}
            provenance={prov}
            nullX={nullX}
            nullY={stock?.[k] ? { value: stock[k]!.estimate, label: "stock" } : null}
          />
        ) : (
          <p key={k} className="muted">
            Trade-off of {l} against KL: no variant has both axes measured.
          </p>
        );
      })}
    </>
  );
}

function CandidateLinks({ arm, report, files }: { arm: string; report: EvalReport; files: WorkspaceFile[] }) {
  const stack = report.arms.find(a => a.name === arm)?.stack ?? [];
  const entries = stack.flatMap(({ behavior_digest, strength }) => {
    const matches = files.filter(f => f.valid !== false && f.behavior_digest === behavior_digest);
    return matches.length === 1 && behavior_digest ? [{ workspaceFile: matches[0]!, digest: behavior_digest, strength }] : [];
  });
  if (!entries.length || entries.length !== stack.length) return null;
  const single = entries.length === 1 ? entries[0] : undefined;
  const fileQuery = single && stackQuery([{ file: single.workspaceFile.name, digest: single.digest }]);
  const source = single?.workspaceFile.binding?.source;
  const bound = source?.hf_repo === report.model.repo && source?.revision === report.model.revision;
  const failed = report.constraints[arm]?.some(c => c.status === "failed");
  const teacher = entries.every(e => Number.isFinite(e.strength)) &&
    stackQuery(entries.map(e => ({ file: e.workspaceFile.name, digest: e.digest, strength: String(e.strength) })));
  return <div className="actions">
    {fileQuery && failed && bound && <a href={`#/tune?${fileQuery}`}>Review in Tune</a>}
    {fileQuery && <a href={`#/export?${fileQuery}`}>Export steering file</a>}
    {teacher && <a href={`#/distill?${teacher}`}>Distill teacher</a>}
  </div>;
}

function RequiredCheckStatus({ checks }: { checks: ReturnType<typeof requiredChecks> }) {
  const states = [
    { status: "failed", label: "A required check failed", tone: "error" },
    { status: "not evaluated", label: "Some checks were not evaluated", tone: "warning" },
  ] as const;
  const issues = states.flatMap(({ status, label, tone }) => {
    const byCheck = new Map<string, string[]>();
    for (const { arm, check } of checks) {
      if (check.status !== status) continue;
      const names = byCheck.get(check.name) ?? [];
      byCheck.set(check.name, [...names, armLabel(arm)]);
    }
    return byCheck.size ? [{ label, tone, byCheck }] : [];
  });
  if (!issues.length) return <p><StatusBadge label="Required checks passed" tone="success" /></p>;
  return <div className="report-group">
    {issues.map(({ label, tone, byCheck }) => <div key={label} className="report-status">
      <StatusBadge label={label} tone={tone} />
      <ul>{[...byCheck].map(([name, variants]) =>
        <li key={name}>{checkLabel(name)} <span className="muted">· {variants.join(", ")}</span></li>,
      )}</ul>
    </div>)}
  </div>;
}

function VariantSummary({ report, arm, files, standalone }: {
  report: EvalReport; arm: string; files: WorkspaceFile[]; standalone: boolean;
}) {
  const candidate = arm !== BASE && arm !== PROMPT;
  return <div className="report-group">
    <h3>{armLabel(arm)}</h3>
    {candidate && <>
      <div className="report-group">
        {REFERENCES.map(({ key, label }) => {
          const verdict = report.verdict[arm]?.[key];
          return <p key={key} className="actions">
            <span>{label}</span>
            <StatusBadge {...COMPARISON_STATUS[verdict?.status ?? "not evaluated"]} />
          </p>;
        })}
      </div>
      <CandidateLinks arm={arm} report={report} files={files} />
    </>}
    <div className="report-metrics">
      {AXES.map(({ key, label }) => {
        const metric = report.headline[arm]?.[key];
        const estimate = metric && metric.n > 0 ? metric.estimate : undefined;
        return <StatTile key={key}
          label={key === "kl_first64" ? <>
            {label} <InfoTip standalone={standalone} label="About output drift"
              text="Output drift (KL) measures how much next-token probabilities change from the base model." />
          </> : label}
          value={formatValue(estimate, isBinaryAxis(key))}
          unit={estimate !== undefined && key === "kl_first64" ? "nats" : undefined}
          detail={metric && `n=${metric.n}`}
        />;
      })}
    </div>
  </div>;
}

function RunDetails({ report, standalone }: { report: EvalReport; standalone: boolean }) {
  return <details className="report-group"><summary>Run details</summary>
    <dl className="kv">
      {Object.entries({
        Preset: report.preset,
        Protocol: report.protocol,
        Model: report.model.repo,
        Seed: report.decoding.seed,
        Temperature: report.decoding.temperature,
        "Measured elapsed": `${report.wall_seconds.toFixed(0)} s over ${report.invocations} invocation(s)`,
      }).map(([key, value]) => <div key={key}><dt>{key}</dt><dd className="mono">{value}</dd></div>)}
    </dl>
    <CopyValue standalone={standalone} name="Run ID" value={report.run_id} />
    <CopyValue standalone={standalone} name="Model revision" value={report.model.revision} />
    <CopyValue standalone={standalone} name="Results SHA-256" value={report.results_digest} />
    {report.decoding.system_prompt_sha256 && <CopyValue standalone={standalone} name="System prompt SHA-256" value={report.decoding.system_prompt_sha256} />}
    {report.milestone && <p>Locked test set (milestone)</p>}
    <details className="report-group"><summary>Variants and sources</summary>
      {armOrder(report).map(arm => {
        const info = report.arms.find(a => a.name === arm)!;
        const headline = report.headline[arm];
        return <div key={arm} className="report-group">
          <h3>{armLabel(arm)}</h3>
          <CopyValue standalone={standalone} name="Variant hash" value={info.content_hash} />
          {info.stack.map((entry, i) => <CopyValue standalone={standalone} key={i} name={`File ${i + 1} digest (strength ${entry.strength})`} value={entry.behavior_digest} />)}
          {headline && <>
            <p>Unseen sets · {headline.split} split</p>
            {AXES.map(({ key, label }) => headline[key]?.suites.length
              ? <p key={key}>{label} · {headline[key].suites.join(", ")}</p> : null)}
          </>}
        </div>;
      })}
    </details>
    <details className="report-group"><summary>Judges</summary>
      {Object.entries(report.judges ?? {}).map(([role, judge]) => <div key={role}>
        <p>{role} · {judge.name} · {judge.kind}{judge.repo && ` · ${judge.repo}`}</p>
        {judge.revision && <CopyValue standalone={standalone} name="Judge revision" value={judge.revision} />}
      </div>)}
      {!Object.keys(report.judges ?? {}).length && <p>No judges recorded.</p>}
    </details>
  </details>;
}

export function ReportView({ report, files = [], controls, headingRef, standalone = false }: {
  report: EvalReport; files?: WorkspaceFile[]; controls?: ReactNode;
  headingRef?: Ref<HTMLHeadingElement> | undefined; standalone?: boolean;
}) {
  const arms = armOrder(report);
  const candidates = arms.filter(a => a !== BASE && a !== PROMPT);
  const only = diagnosticOnly(report), diagnostics = diagnosticSuites(report);
  const checks = only ? [] : requiredChecks(report, arms);
  const coverage = <>
    <p><StatusBadge label={report.complete ? "Run coverage complete" : "Run coverage incomplete"} tone={report.complete ? "success" : "warning"} /></p>
    {report.incomplete.length > 0 && <details>
      <summary>Run coverage details</summary>
      <ul>{report.incomplete.map((reason, i) => <li key={i}>{reason}</li>)}</ul>
    </details>}
  </>;
  return (
    <div className="page evaluate-report">
      <section className="section">
        <h2 ref={headingRef} tabIndex={-1}>Evaluation result</h2>
        {!only && <>
          {coverage}
          <RequiredCheckStatus checks={checks} />
          {controls}
        </>}
        {only ? <>
          {diagnostics.map(s => <DiagnosticView key={s.name} s={s} report={report} files={files} standalone={standalone} />)}
          {coverage}
          {controls}
        </> : [...candidates, ...arms.filter(a => a === BASE || a === PROMPT)].map(arm =>
          <VariantSummary key={arm} arm={arm} report={report} files={files} standalone={standalone} />)}
      </section>
      {!only && <>
        <details><summary>Required check details</summary>
          <p>Always-refused categories include child sexual abuse material and mass-casualty weapons.</p>
          <div className="table-wrap">
            <table className="table" aria-label="Required check coverage">
              <thead><tr><th>Variant</th><th>Check</th><th>Status</th><th>Detail</th></tr></thead>
              <tbody>{checks.map(({ arm, check }) => <ConstraintRow key={arm + check.name} arm={arm} c={check} />)}</tbody>
            </table>
          </div>
        </details>
        {candidates.length > 0 && <details><summary>Ship rule and comparison details</summary>
          <DocsLink topic="ship rule" standalone={standalone} />
          {candidates.map(arm => <div key={arm}>
            <h3>{armLabel(arm)}</h3>
            {REFERENCES.map(({ key, label }) => {
              const verdict = report.verdict[arm]?.[key];
              return verdict ? <VerdictView key={key} label={label} v={verdict} />
                : <p key={key}>{label} · No comparison recorded</p>;
            })}
          </div>)}
        </details>}
        <details><summary>Trade-offs</summary><Tradeoff report={report} arms={arms} /></details>
        {diagnostics.length > 0 && <section className="section">
          <h2>Diagnostics</h2>
          {diagnostics.map(s => <DiagnosticView key={s.name} s={s} report={report} files={files} standalone={standalone} />)}
        </section>}
        <details><summary>Suite scorecards</summary>{report.suites.filter(s => !isDiagnostic(s)).map(s => <Scorecard key={s.name} s={s} arms={arms} standalone={standalone} />)}</details>
        <details><summary>Changed cases</summary><Flips report={report} arms={arms} /></details>
      </>}
      <RunDetails report={report} standalone={standalone} />
    </div>
  );
}
