import { type ChartProvenance, Frame, MARGIN } from "./Frame";
import { extent, fmt, linear, niceDomain, plotColor, ticks } from "./scale";

export interface ScatterPoint { x: number; y: number; label: string; group: string }

export interface ScatterChartProps {
  title: string;
  xLabel: string;
  yLabel: string;
  points: ScatterPoint[];
  provenance: ChartProvenance;
  /** Colour per group; groups keep their colour when others are filtered out. */
  colors: Record<string, string>;
  /** Null baselines drawn as dashed lines, e.g. the unsteered model's value on each axis. */
  nullX?: { value: number; label: string } | null;
  nullY?: { value: number; label: string } | null;
  height?: number;
  note?: string | null | undefined;
}

/** Points on two measured axes, e.g. effect against drift for a trade-off plot. */
export function ScatterChart({ title, xLabel, yLabel, points, provenance, colors, nullX = null, nullY = null, height = 260, note }: ScatterChartProps) {
  const xd = niceDomain(extent([...points.map((p) => p.x), nullX?.value]));
  const yd = niceDomain(extent([...points.map((p) => p.y), nullY?.value]));
  const groups = [...new Set(points.map((p) => p.group))];
  return (
    <Frame
      title={title}
      description={`${points.length} points, ${yLabel} against ${xLabel}.`}
      provenance={provenance}
      legend={groups.map((g) => ({ label: g, color: plotColor(colors[g]) }))}
      note={<>
        {nullX && <p>{nullX.label} · {xLabel} <code>{nullX.value}</code></p>}
        {nullY && <p>{nullY.label} · {yLabel} <code>{nullY.value}</code></p>}
        {note && <p className="muted">{note}</p>}
      </>}
      table={{ columns: ["Point", "Group", xLabel, yLabel], rows: points.map((p) => [p.label, p.group, p.x, p.y]) }}
    >
      {(width) => {
        const x = linear(xd, [MARGIN.left, width - MARGIN.right]);
        const y = linear(yd, [height - MARGIN.bottom, MARGIN.top]);
        return (
          <svg className="plot" width={width} height={height} viewBox={`0 0 ${width} ${height}`} role="img" aria-label={title}>
            <g className="axis">
              {ticks(yd[0], yd[1], 4).map((t) => (
                <g key={t}>
                  <line className="grid" x1={MARGIN.left} x2={width - MARGIN.right} y1={y(t)} y2={y(t)} />
                  <text x={MARGIN.left - 6} y={y(t) + 4} textAnchor="end">{fmt(t)}</text>
                </g>
              ))}
              {ticks(xd[0], xd[1], 5).map((t) => <text key={t} x={x(t)} y={height - MARGIN.bottom + 14} textAnchor="middle">{fmt(t)}</text>)}
              <text className="label" x={(MARGIN.left + width - MARGIN.right) / 2} y={height - 4} textAnchor="middle">{xLabel}</text>
              <text className="label" transform={`translate(11 ${(height - MARGIN.bottom + MARGIN.top) / 2}) rotate(-90)`} textAnchor="middle">{yLabel}</text>
            </g>
            {nullX && <line className="null-line" x1={x(nullX.value)} x2={x(nullX.value)} y1={MARGIN.top} y2={height - MARGIN.bottom} />}
            {nullY && <line className="null-line" x1={MARGIN.left} x2={width - MARGIN.right} y1={y(nullY.value)} y2={y(nullY.value)} />}
            {points.map((p, i) => (
              <rect key={i} x={x(p.x) - 3} y={y(p.y) - 3} width={6} height={6} fill={plotColor(colors[p.group])} />
            ))}
          </svg>
        );
      }}
    </Frame>
  );
}
