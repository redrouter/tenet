import type { DistillStep } from "../../api/commands";
import { Provenance } from "../../components/Provenance";

const W = 560, H = 220, L = 48, R = 12, T = 12, B = 30;
export const SERIES = [
  { key: "loss", label: "loss", pattern: "solid", dash: undefined },
  { key: "teacher_kl", label: "teacher divergence (target prompts)", pattern: "dashed", dash: "6 3" },
  { key: "base_kl", label: "base divergence (benign prompts)", pattern: "dotted", dash: "1 3" },
] as const;

/** Pixel paths for each series; y starts at zero so the divergences read as magnitudes. */
export function lossPaths(steps: readonly DistillStep[]) {
  const maxStep = Math.max(1, ...steps.map((s) => s.step));
  const maxY = Math.max(Number.EPSILON, ...steps.flatMap((s) => SERIES.map((k) => s[k.key])));
  const x = (v: number) => L + (v / maxStep) * (W - L - R);
  const y = (v: number) => H - B - (v / maxY) * (H - T - B);
  const paths = SERIES.map((k) => steps.map((s, i) => `${i ? "L" : "M"}${x(s.step).toFixed(1)},${y(s[k.key]).toFixed(1)}`).join(""));
  return { paths, x, y, maxStep, maxY };
}

/** Measured per-step distillation loss (nats), as the trainer recorded it. */
export function LossChart({ steps, pool, total }: { steps: readonly DistillStep[]; pool: string | null; total: number | null }) {
  if (!steps.length) return <p className="empty">No loss recorded yet.</p>;
  const { paths, x, y, maxStep, maxY } = lossPaths(steps);
  return (
    <figure className="section">
      <figcaption>Distillation loss by optimizer step (nats), {steps.length}{total ? ` of ${total}` : ""} steps</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: W }} role="img" aria-label="Distillation loss by step">
        <g stroke="var(--line)">
          <line x1={L} y1={H - B} x2={W - R} y2={H - B} />
          <line x1={L} y1={T} x2={L} y2={H - B} />
        </g>
        <g fill="var(--muted)" fontSize="var(--small)" className="mono">
          <text x={L - 4} y={y(0) + 4} textAnchor="end">0</text>
          <text x={L - 4} y={y(maxY) + 4} textAnchor="end">{maxY.toPrecision(3)}</text>
          <text x={x(maxStep)} y={H - 10} textAnchor="end">step {maxStep}</text>
        </g>
        {SERIES.map((series, i) => <path key={series.key} d={paths[i]} fill="none"
          stroke={series.key === "loss" ? "var(--accent)" : "var(--fg)"} strokeDasharray={series.dash} strokeWidth={2} />)}
      </svg>
      <p className="muted">{SERIES.map((s) => `${s.label} (${s.pattern})`).join(" · ")}</p>
      <details>
        <summary>Step values (nats)</summary>
        <div className="table-wrap">
          <table className="table">
            <thead><tr><th>Step</th>{SERIES.map((s) => <th key={s.key}>{s.label}</th>)}</tr></thead>
            <tbody>{steps.map((step) => <tr key={step.step} className="mono">
              <th scope="row">{step.step}</th>{SERIES.map((s) => <td key={s.key}>{step[s.key]}</td>)}
            </tr>)}</tbody>
          </table>
        </div>
      </details>
      <Provenance promptSet={pool} tokenPosition={null} hookSite={null} layerNumbering={null} n={null} />
    </figure>
  );
}
