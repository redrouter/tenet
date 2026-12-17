import type { BoardRow, Metric, Score } from "../../api/commands";
import { CopyValue } from "../../components/CopyValue";
import { armsOf, label, scoreMap } from "./board";

export const metricNames: Record<Metric, string> = {
  target_success: "Target success (fraction)",
  kl64: "First-64-token KL (nats)",
  capability_retained: "Capability retained (fraction)",
  over_refusal: "Over-refusal (fraction)",
  kl1: "First-token KL (nats)",
  ttft_ms: "Time to first token (ms)",
  tokens_per_second: "Throughput (tokens/s)",
};

const signedValue = (value: number) =>
  value < 0 ? `−${String(value).slice(1)}` : value > 0 ? `+${value}` : String(value);

export function ScoreDetail({ score, reference }: { score?: Score | undefined; reference?: string | undefined }) {
  if (!score) return <span className="muted">Unmeasured</span>;
  const d = score.difference;
  return (
    <>
      <div><code>{score.value}</code> · {score.exposure}</div>
      <div>95% CI <code>[{score.ci95.join(", ")}]</code> · <code>n={score.n}</code></div>
      {d && <>
        <div>{reference ? `Change against ${reference}` : "Paired change"} <code>{signedValue(d.estimate)}</code> · {d.significant ? "significant" : "not significant"}</div>
        <div><code>{d.confidence * 100}%</code> CI <code>[{d.interval.join(", ")}]</code> · <code>n={d.n}</code> · {d.method}</div>
      </>}
    </>
  );
}

export function RecordDetails({ row, cohort }: { row: BoardRow; cohort: unknown[] }) {
  const s = row.submission;
  const arms = armsOf(row);
  const metrics = [...new Set(arms.flatMap(({ arm }) => arm.scores.map((score) => score.metric)))];
  const reference = s.track === "serving_performance" ? "stock" : s.report.system_prompt_baseline ? "system prompt" : undefined;

  return <div className="leaderboard-record">
    <div className="table-wrap">
      <table className="table" aria-label="Recorded scores">
        <thead><tr><th scope="col">Arm</th><th scope="col">Metric</th><th scope="col">Result</th></tr></thead>
        {arms.map(({ role, arm }) => {
          const scores = scoreMap(arm.scores);
          return <tbody key={role}>
            {metrics.map((metric, i) => <tr key={metric}>
              {i === 0 && <th scope="rowgroup" rowSpan={metrics.length}>{role}<div className="muted">{label(arm.kind)} · <code>{arm.style}</code></div></th>}
              <th scope="row">{metricNames[metric]}</th>
              <td><ScoreDetail score={scores[metric]} reference={reference} /></td>
            </tr>)}
          </tbody>;
        })}
      </table>
    </div>
    <CopyValue name="Submission ID" value={row.submission_id} />
    <CopyValue name="Model revision" value={s.base.revision} />
    <CopyValue name="Suite revision" value={s.report.suite_revision} />
    {s.config.gpu_hours !== null && <p>GPU-hours <code>{s.config.gpu_hours}</code> (cap <code>{s.config.compute_cap_gpu_hours ?? "none"}</code>)</p>}
    <details>
      <summary>Full group identity</summary>
      <pre className="log">{JSON.stringify(cohort, null, 2)}</pre>
    </details>
    <details>
      <summary>Record JSON</summary>
      <pre className="log">{JSON.stringify(s, null, 2)}</pre>
    </details>
  </div>;
}
