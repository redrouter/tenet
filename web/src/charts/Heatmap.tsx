import { type ChartProvenance, Frame } from "./Frame";
import { divergingFill } from "./scale";

export interface HeatmapProps {
  title: string;
  rowLabel: string;
  colLabel: string;
  rows: (string | number)[];
  cols: (string | number)[];
  /** values[r][c]; null cells are unmeasured and outlined with dashes. */
  values: (number | null)[][];
  provenance: ChartProvenance;
  /** Colour saturates at ±limit (default 1, for cosines). */
  limit?: number;
  /** Extra table text for a cell, such as its null-baseline band. */
  cellNote?: (r: number, c: number) => string | null;
  note?: string | null | undefined;
}

const LEFT = 56, TOP = 6, BOTTOM = 30;

export function Heatmap({ title, rowLabel, colLabel, rows, cols, values, provenance, limit = 1, cellNote, note }: HeatmapProps) {
  const cell = (r: number, c: number) => values[r]?.[c] ?? null;
  const labelEvery = (px: number) => Math.max(1, Math.ceil(14 / Math.max(px, 1)));
  return (
    <Frame
      title={title}
      description={`${rows.length} rows (${rowLabel}) by ${cols.length} columns (${colLabel}). Accent marks positive values and gray marks negative values, saturating at ±${limit}. Dashed cells are unmeasured.`}
      provenance={provenance}
      note={note}
      table={{
        columns: [`Row (${rowLabel})`, `Column (${colLabel})`, "Value", ...(cellNote ? ["Note"] : [])],
        rows: rows.flatMap((r, i) => cols.map((c, j) => [r, c, cell(i, j), ...(cellNote ? [cellNote(i, j) ?? "—"] : [])])),
      }}
    >
      {(width) => {
        const size = Math.max(4, Math.min(28, (width - LEFT - 8) / Math.max(1, cols.length)));
        const height = TOP + size * rows.length + BOTTOM;
        const every = labelEvery(size);
        return (
          <svg className="plot" width={LEFT + size * cols.length + 8} height={height} viewBox={`0 0 ${LEFT + size * cols.length + 8} ${height}`} role="img" aria-label={title}>
            {rows.map((_r, i) => cols.map((_c, j) => (
              <rect key={`${i}-${j}`} className={cell(i, j) === null ? "unmeasured" : undefined} x={LEFT + j * size} y={TOP + i * size} width={size} height={size}
                style={{ fill: divergingFill(cell(i, j), limit) }} />
            )))}
            <g className="axis">
              {rows.map((r, i) => i % every === 0 && <text key={i} x={LEFT - 4} y={TOP + (i + 0.5) * size + 4} textAnchor="end">{r}</text>)}
              {cols.map((c, j) => j % every === 0 && <text key={j} x={LEFT + (j + 0.5) * size} y={TOP + rows.length * size + 12} textAnchor="middle">{c}</text>)}
              <text className="label" transform={`translate(11 ${TOP + rows.length * size / 2}) rotate(-90)`} textAnchor="middle">{rowLabel}</text>
              <text className="label" x={LEFT + (cols.length * size) / 2} y={height - 3} textAnchor="middle">{colLabel}</text>
            </g>
          </svg>
        );
      }}
    </Frame>
  );
}
