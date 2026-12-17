import { type ChartProvenance, Frame } from "./Frame";
import { linear, plotColor } from "./scale";

export interface Bar { label: string; value: number }

export interface BarPairsProps {
  title: string;
  /** Tokens pushed up (positive values) and pushed down (negative values). */
  promoted: Bar[];
  suppressed: Bar[];
  unit: string;
  provenance: ChartProvenance;
  color?: string;
  /** Null baseline: the largest promoted and most negative suppressed value for a random direction. */
  nullPromoted?: number | null;
  nullSuppressed?: number | null;
  note?: string | null | undefined;
}

const ROW = 18, LABEL = 96, GAP = 16;

/** Shows a token (or any label) as quoted text with whitespace made visible. */
export const showToken = (t: string) => JSON.stringify(t).slice(1, -1).replace(/ /g, "␣");

/** Two ranked bar columns side by side: promoted on the right, suppressed on the left, on one shared scale. */
export function BarPairs({ title, promoted, suppressed, unit, provenance, color, nullPromoted = null, nullSuppressed = null, note }: BarPairsProps) {
  const all = [...suppressed.map((b) => ({ ...b, side: "suppressed" })), ...promoted.map((b) => ({ ...b, side: "promoted" }))];
  const limit = Math.max(1e-12, ...all.map((b) => Math.abs(b.value)), Math.abs(nullPromoted ?? 0), Math.abs(nullSuppressed ?? 0));
  const rows = Math.max(promoted.length, suppressed.length);
  return (
    <Frame
      title={title}
      description={`${suppressed.length} suppressed and ${promoted.length} promoted tokens in ${unit}.`}
      provenance={provenance}
      note={<>
        {(nullPromoted !== null || nullSuppressed !== null) && <p>
          Random-direction null ({unit}) · suppressed <code>{nullSuppressed ?? "unmeasured"}</code>
          {" · promoted "}<code>{nullPromoted ?? "unmeasured"}</code>
        </p>}
        {note && <p className="muted">{note}</p>}
      </>}
      table={{ columns: ["Side", "Token", unit], rows: all.map((b) => [b.side, showToken(b.label), b.value]) }}
    >
      {(width) => {
        const plotWidth = Math.max(width, 2 * (LABEL + 60) + GAP);
        const half = (plotWidth - GAP) / 2 - LABEL;
        const height = rows * ROW + 20;
        const len = linear([0, limit], [0, half]);
        const col = (bars: Bar[], side: "promoted" | "suppressed", x0: number, nullValue: number | null) => (
          <g>
            <text className="label" x={x0 + LABEL + (side === "suppressed" ? half : 0)} y={10} textAnchor={side === "suppressed" ? "end" : "start"}>{side}</text>
            {bars.map((b, i) => {
              const w = Math.max(1, len(Math.abs(b.value)));
              const y = 16 + i * ROW;
              const bx = side === "promoted" ? x0 + LABEL : x0 + LABEL + half - w;
              return (
                <g key={`${side}-${i}`}>
                  <text className="label" x={x0 + LABEL - 4} y={y + 12} textAnchor="end">{showToken(b.label).slice(0, 14)}</text>
                  <rect x={bx} y={y + 2} width={w} height={ROW - 6} fill={plotColor(color)} />
                </g>
              );
            })}
            {nullValue !== null && (
              <line className="null-line" x1={side === "promoted" ? x0 + LABEL + len(Math.abs(nullValue)) : x0 + LABEL + half - len(Math.abs(nullValue))}
                x2={side === "promoted" ? x0 + LABEL + len(Math.abs(nullValue)) : x0 + LABEL + half - len(Math.abs(nullValue))} y1={14} y2={height} />
            )}
          </g>
        );
        return (
          <svg className="plot" width={plotWidth} height={height} viewBox={`0 0 ${plotWidth} ${height}`} role="img" aria-label={title}>
            {col(suppressed, "suppressed", 0, nullSuppressed)}
            {col(promoted, "promoted", LABEL + half + GAP, nullPromoted)}
          </svg>
        );
      }}
    </Frame>
  );
}
