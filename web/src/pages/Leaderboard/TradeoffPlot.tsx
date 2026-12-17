import { Frame } from "../../charts/Frame";
import type { Axes, Point } from "./board";

const W = 560, H = 260, L = 52, R = 12, T = 12, B = 34;
export const num = (v: number) => (Math.abs(v) >= 1000 ? v.toFixed(0) : v.toPrecision(3));

/** Linear scales over the measured range, always including zero so offsets are not exaggerated. */
export function scales(points: readonly Point[]) {
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const [x0, x1] = [Math.min(0, ...xs), Math.max(Number.EPSILON, ...xs)];
  const [y0, y1] = [Math.min(0, ...ys), Math.max(Number.EPSILON, ...ys)];
  return {
    x: (v: number) => L + ((v - x0) / (x1 - x0 || 1)) * (W - L - R),
    y: (v: number) => H - B - ((v - y0) / (y1 - y0 || 1)) * (H - T - B),
    x0, x1, y0, y1,
  };
}

/** One exact comparison group: candidates (filled) against their null baselines (hollow). */
export function TradeoffPlot({ points, axes, promptSet, n }: { points: readonly Point[]; axes: Axes; promptSet: string | null; n: number | null }) {
  if (!points.length) return <p className="empty">No record in this group has both axes measured.</p>;
  const { x, y, x0, x1, y0, y1 } = scales(points);
  return (
    <Frame
      title={`${axes.y} against ${axes.x}`}
      description="Filled squares are ranked candidates. Outlined squares are unranked candidates. Dashed outlines mark prompt or stock baselines."
      provenance={{ promptSet, tokenPosition: null, hookSite: null, layerNumbering: null, n }}
      table={{
        columns: ["Submission ID", "Role", "Style", "Rank", axes.x, axes.y],
        rows: points.map((p) => [p.id, p.role, p.style, p.role === "baseline" ? "reference" : p.ranked ? "ranked" : "unranked", p.x, p.y]),
      }}
    >
      <svg className="plot" width={W} height={H} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${axes.y} against ${axes.x}`}>
        <line className="axis" x1={L} y1={y(y0)} x2={W - R} y2={y(y0)} />
        <line className="axis" x1={x(x0)} y1={T} x2={x(x0)} y2={H - B} />
        {y0 < 0 && <line className="axis zero" x1={L} y1={y(0)} x2={W - R} y2={y(0)} />}
        <text className="tick" x={L - 4} y={y(y0) + 4} textAnchor="end">{num(y0)}</text>
        <text className="tick" x={L - 4} y={y(y1) + 4} textAnchor="end">{num(y1)}</text>
        <text className="tick" x={x(x0)} y={H - 18}>{num(x0)}</text>
        <text className="tick" x={x(x1)} y={H - 18} textAnchor="end">{num(x1)}</text>
        <text className="tick" x={W - R} y={H - 4} textAnchor="end">{axes.x}</text>
        {points.map((p, i) => {
          const candidate = p.role === "candidate";
          return (
            <rect key={`${p.id}-${p.role}-${i}`} x={x(p.x) - 4} y={y(p.y) - 4} width={8} height={8}
              stroke={candidate ? "var(--accent)" : "var(--fg)"} strokeDasharray={candidate ? undefined : "2 1"}
              fill={candidate && p.ranked ? "var(--accent)" : "none"} />
          );
        })}
      </svg>
    </Frame>
  );
}
