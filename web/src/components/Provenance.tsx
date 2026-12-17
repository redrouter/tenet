export interface ProvenanceProps {
  promptSet: string | null;
  tokenPosition: string | null;
  hookSite: string | null;
  /** How layers are numbered, e.g. "0-based, after the block". */
  layerNumbering: string | null;
  n: number | null;
}

/** Chart footer: where every number on the chart came from. Missing fields say so. */
export function Provenance({ promptSet, tokenPosition, hookSite, layerNumbering, n }: ProvenanceProps) {
  const items = { "prompt set": promptSet, "token position": tokenPosition, "hook site": hookSite, layers: layerNumbering, n };
  return (
    <dl className="kv">
      {Object.entries(items).map(([k, v]) => (
        <div key={k}>
          <dt>{k}</dt>
          <dd className="mono">{v === null || v === "" ? "not recorded" : v}</dd>
        </div>
      ))}
    </dl>
  );
}
