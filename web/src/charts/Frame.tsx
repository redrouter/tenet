import { useEffect, useRef, useState, type ReactNode } from "react";
import { Provenance, type ProvenanceProps } from "../components/Provenance";
import "./charts.css";

export const DEFAULT_WIDTH = 560;
export const MARGIN = { top: 12, right: 16, bottom: 34, left: 52 };

/** The width of the element the chart sits in, following resizes. Static renders use DEFAULT_WIDTH. */
export function useWidth<T extends HTMLElement>(): [React.RefObject<T | null>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(DEFAULT_WIDTH);
  useEffect(() => {
    const el = ref.current;
    if (!el || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(([entry]) => entry && setWidth(Math.max(240, Math.floor(entry.contentRect.width))));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

/** One footer, or one per overlaid run (labelled run 1, run 2, ...). */
export type ChartProvenance = ProvenanceProps | ProvenanceProps[];

export interface TableView { columns: string[]; rows: (string | number | null)[][] }

function DataTable({ columns, rows }: TableView) {
  const table = (
    <div className="table-wrap">
      <table className="table">
        <thead><tr>{columns.map((c, i) => <th scope="col" key={i}>{c}</th>)}</tr></thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={i}>{row.map((v, j) => <td key={j} className="mono">{v ?? "unmeasured"}</td>)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
  return rows.length > 10 ? <details><summary>Data ({rows.length} rows)</summary>{table}</details> : table;
}

export interface FrameProps {
  title: string;
  description: string;
  provenance: ChartProvenance;
  legend?: { label: string; color: string; pattern?: string | undefined }[];
  note?: ReactNode;
  table: TableView;
  children?: ReactNode | ((width: number) => ReactNode);
}

export function Frame({ title, description, provenance, legend, note, table, children }: FrameProps) {
  const [ref, width] = useWidth<HTMLElement>();
  return (
    <figure className="chart" ref={ref} aria-label={title}>
      <figcaption>
        <strong>{title}</strong>
        {legend && legend.length > 0 && (
          <div className="actions">
            {legend.map((l, i) => (
              <span key={i}>
                <svg width="24" height="8" aria-hidden="true">
                  <line x1="0" y1="4" x2="24" y2="4" stroke={l.color} strokeDasharray={l.pattern} />
                </svg>{" "}
                {l.label}
              </span>
            ))}
          </div>
        )}
      </figcaption>
      <p className="muted">{description}</p>
      {typeof children === "function" ? children(width) : children}
      {typeof note === "string" ? <p className="muted">{note}</p> : note}
      <DataTable {...table} />
      {Array.isArray(provenance) ? provenance.map((p, i) => (
        <div key={i}><p>Run {i + 1}</p><Provenance {...p} /></div>
      )) : <Provenance {...provenance} />}
    </figure>
  );
}
