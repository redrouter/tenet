import { DocsLink } from "../../components/DocsLink";
import type { FileDetail } from "../../api/workspace";
import { Provenance } from "../../components/Provenance";
import { provenanceOf, summarizeOps } from "./extract";

export function FileDetailView({ detail }: { detail: FileDetail }) {
  const m = detail.manifest;
  const p = m.provenance;
  return (
    <div>
      {m.description && <p>{m.description}</p>}
      <dl className="kv">
        <div><dt>Base</dt><dd><code>{m.binding.source.hf_repo}@{m.binding.source.revision}</code></dd></div>
        {Object.entries(m.digests ?? {}).filter(([key]) => key !== "behavior_digest").map(([key, value]) =>
          <div key={key}><dt>{key}</dt><dd><code>{value}</code></dd></div>)}
        {p?.method && <div><dt>Method</dt><dd>{p.method.name}</dd></div>}
        {p?.seed !== undefined && <div><dt>Seed</dt><dd className="mono">{p.seed}</dd></div>}
        {p?.created && <div><dt>Created</dt><dd className="mono">{p.created}</dd></div>}
      </dl>
      <div className="table-wrap">
        <table className="table">
          <thead><tr>{["Operation", "Kind", "Site", "Layers", "Rank", "Default strength", "Range", "Unit"].map((h) => <th key={h}>{h}{h === "Operation" && <> <DocsLink topic="operation" /></>}</th>)}</tr></thead>
          <tbody>
            {summarizeOps(m).map((o) => (
              <tr key={o.id}>
                <td className="mono">{o.id}</td><td>{o.kind}</td><td>{o.site}</td><td className="mono">{o.layers}</td>
                <td className="mono">{o.rank ?? "—"}</td><td className="mono">{o.strength}</td><td className="mono">{o.range}</td><td>{o.unit}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {p?.datasets && (
        <ul className="muted">
          {p.datasets.map((d) => <li key={d.role}>{d.role}: {d.name ?? "unnamed"} · n={d.n ?? "not recorded"} · licence {d.license ?? "not recorded"}</li>)}
        </ul>
      )}
      <Provenance {...provenanceOf(m)} />
      {p?.reproduce && <p className="muted">Reproduce: <code>{p.reproduce.command}</code></p>}
    </div>
  );
}
