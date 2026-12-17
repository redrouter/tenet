import { type ChartProvenance, Frame, MARGIN } from "./Frame";
import { extent, fmt, linear, niceDomain, plotColor, ticks } from "./scale";

export interface Point { x: number; y: number | null }
export interface BandPoint { x: number; lo: number; hi: number }

export interface LineSeries {
  id: string;
  label: string;
  /** A CSS colour; null-baseline series are drawn in the neutral colour regardless. */
  color: string;
  points: Point[];
  /** A shaded band, e.g. a null baseline's 2.5-97.5 percentile range. */
  band?: BandPoint[];
  /** A null baseline: dashed, neutral and labelled in the table. */
  isNull?: boolean;
}

export interface LineChartProps {
  title: string;
  xLabel: string;
  yLabel: string;
  series: LineSeries[];
  provenance: ChartProvenance;
  /** Horizontal reference lines such as chance (AUROC 0.5). */
  refLines?: { y: number; label: string }[];
  yDomain?: [number, number];
  height?: number;
  note?: string | null | undefined;
}

/** Split a series into runs of consecutive measured points so missing values leave gaps. */
export function segments(points: Point[]): [number, number][][] {
  const out: [number, number][][] = [];
  let cur: [number, number][] = [];
  for (const p of points) {
    if (p.y === null || !Number.isFinite(p.y)) {
      if (cur.length) out.push(cur);
      cur = [];
    } else cur.push([p.x, p.y]);
  }
  if (cur.length) out.push(cur);
  return out;
}

/** Every x value across the series, sorted and unique. */
export const xValues = (series: LineSeries[]) =>
  [...new Set(series.flatMap((s) => [...s.points.map((p) => p.x), ...(s.band ?? []).map((b) => b.x)]))].sort((a, b) => a - b);

export function LineChart({ title, xLabel, yLabel, series, provenance, refLines = [], yDomain, height = 220, note }: LineChartProps) {
  const xs = xValues(series);
  const yExt = extent([
    ...series.flatMap((s) => [...s.points.map((p) => p.y), ...(s.band ?? []).flatMap((b) => [b.lo, b.hi])]),
    ...refLines.map((r) => r.y),
  ]);
  const yd = yDomain ?? niceDomain(yExt);
  const xd: [number, number] = xs.length ? [xs[0]!, xs.at(-1)!] : [0, 1];
  const legend = series.map((s, i) => ({
    label: s.label,
    color: s.isNull ? "var(--muted)" : plotColor(s.color),
    pattern: s.isNull ? `2 2 ${3 + i * 2} 2` : [undefined, "6 3", "2 2", "6 2 2 2"][i % 4],
  }));
  const columns = series.map((s) => ({
    label: s.label,
    values: new Map(s.points.map((p) => [p.x, p.y])),
    bands: s.band && new Map(s.band.map((b) => [b.x, `${b.lo} to ${b.hi}`])),
  }));
  return (
    <Frame
      title={title}
      description={`${yLabel} by ${xLabel}.`}
      provenance={provenance}
      legend={legend}
      note={<>
        {refLines.map((r) => <p key={r.label}>{r.label} · {yLabel} <code>{r.y}</code></p>)}
        {note && <p className="muted">{note}</p>}
      </>}
      table={{
        columns: [xLabel, ...columns.flatMap((c) => [c.label, ...(c.bands ? [`${c.label} band`] : [])])],
        rows: xs.map((x) => [x, ...columns.flatMap((c) => [c.values.get(x) ?? null, ...(c.bands ? [c.bands.get(x) ?? null] : [])])]),
      }}
    >
      {(width) => {
        const x = linear(xd, [MARGIN.left, width - MARGIN.right]);
        const y = linear(yd, [height - MARGIN.bottom, MARGIN.top]);
        const path = (pts: [number, number][]) => pts.map(([a, b], i) => `${i ? "L" : "M"}${x(a).toFixed(1)},${y(b).toFixed(1)}`).join("");
        return (
          <svg className="plot" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={title}>
            <g className="axis">
              {ticks(yd[0], yd[1], 4).map((t) => (
                <g key={t}>
                  <line className="grid" x1={MARGIN.left} x2={width - MARGIN.right} y1={y(t)} y2={y(t)} />
                  <text x={MARGIN.left - 6} y={y(t) + 4} textAnchor="end">{fmt(t)}</text>
                </g>
              ))}
              {ticks(xd[0], xd[1], Math.max(2, Math.floor(width / 70))).filter((t) => !xs.every(Number.isInteger) || Number.isInteger(t)).map((t) => (
                <text key={t} x={x(t)} y={height - MARGIN.bottom + 14} textAnchor="middle">{t}</text>
              ))}
              <text className="label" x={(MARGIN.left + width - MARGIN.right) / 2} y={height - 4} textAnchor="middle">{xLabel}</text>
              <text className="label" transform={`translate(11 ${(height - MARGIN.bottom + MARGIN.top) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
            </g>
            {yd[0] < 0 && yd[1] > 0 && <line className="zero" x1={MARGIN.left} x2={width - MARGIN.right} y1={y(0)} y2={y(0)} />}
            {refLines.map((r) => (
              <g key={r.label}>
                <line className="null-line" x1={MARGIN.left} x2={width - MARGIN.right} y1={y(r.y)} y2={y(r.y)} />
                <text className="label" x={width - MARGIN.right} y={y(r.y) - 3} textAnchor="end">{r.label}</text>
              </g>
            ))}
            {series.map((s, j) => s.band && s.band.length > 0 && (
              <path key={`${s.id}-band`} className={s.isNull ? "null-band" : "band"} fill={legend[j]!.color}
                d={`${path(s.band.map((b) => [b.x, b.hi]))}L${[...s.band].reverse().map((b) => `${x(b.x).toFixed(1)},${y(b.lo).toFixed(1)}`).join("L")}Z`} />
            ))}
            {series.map((s, j) => segments(s.points).map((seg, i) => (
              <g key={`${s.id}-${i}`}>
                {seg.length > 1 && <path d={path(seg)} fill="none" stroke={legend[j]!.color} strokeDasharray={legend[j]!.pattern} />}
                {(!s.isNull || seg.length === 1) && seg.map(([a, b]) => <rect key={a} x={x(a) - 2} y={y(b) - 2} width={4} height={4} fill={legend[j]!.color} />)}
              </g>
            )))}
          </svg>
        );
      }}
    </Frame>
  );
}
