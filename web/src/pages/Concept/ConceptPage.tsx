import { DocsLink } from "../../components/DocsLink";
import { Link, useSearchParams } from "react-router";
import { TaskForm } from "../../components/TaskForm";
import { useRef, useState } from "react";
import { workspaceApi, type ConceptDoc, type ConceptSide, type ImportParams, type ImportReport, type Side } from "../../api/workspace";
import { CopyCommand } from "../../components/CopyCommand";
import { BuildSteps, buildStepPath } from "../../components/BuildSteps";
import { Chip } from "../../components/Chip";
import { InfoTip } from "../../components/InfoTip";
import { COUNT_NOTE, countStatus, describeFailure, effect, groupConcepts, importArgv, importKindFor, languageName, visibleItems } from "./concepts";
import { message, useLoad } from "./useLoad";

const SIDES = ["positive", "negative"] as const;

function SideCount({ side, count }: { side: Side; count: number | null }) {
  const status = countStatus(count);
  const number = <code className={status === "below-minimum" ? "error" : undefined}>{side === "positive" ? "+" : "−"} {count ?? "?"}</code>;
  return <>{number} {count === 1 ? "example" : "examples"}{COUNT_NOTE[status] && <span className={status === "below-minimum" ? "error" : "muted"}> ({COUNT_NOTE[status]})</span>}</>;
}

export function SideView({ concept, name, side }: { concept: ConceptDoc; name: Side; side: ConceptSide }) {
  const items = visibleItems(concept, side);
  return (
    <section className="section">
      <h3><SideCount side={name} count={side.count} /></h3>
      {side.ref ? (
        <>
          <dl className="kv">
            <div><dt>Referenced set</dt><dd><code>{side.ref.set}</code></dd></div>
            {side.ref.category && <div><dt>Category</dt><dd>{side.ref.category}</dd></div>}
            {!!side.ref.exclude_holds.length && <div><dt>Excluded holds</dt><dd>{side.ref.exclude_holds.join(", ")}</dd></div>}
            <div><dt>Set licence</dt><dd>{side.ref.licence ? <span className="chip">{side.ref.licence}</span> : "unregistered / unknown"}</dd></div>
          </dl>
        </>
      ) : items ? (
        <ol>{items.map((i) => <li key={i.id}><code>{i.id}</code><pre className="log">{i.text}</pre></li>)}</ol>
      ) : <p className="muted">Item text is not shown for this concept.</p>}
    </section>
  );
}

export function ConceptDetail({ name, root = "" }: { name: string; root?: string }) {
  const [query] = useSearchParams();
  const [doc, retry] = useLoad(() => workspaceApi.concept(name), name);
  if (doc === null) return <p role="status">Loading behavior…</p>;
  if (typeof doc === "string") return <p className="error">Could not open this behavior. <button onClick={retry}>Retry</button></p>;
  const [target, comparison] = doc.intent === "suppress" ? ["negative", "positive"] as const : SIDES;
  return (
    <section className="section concept-detail" aria-labelledby="selected-behavior">
      <h3 id="selected-behavior">{doc.title}</h3>
      <p>{effect(doc)}</p>
      <div className="actions">
        <Chip>Target examples · {doc.counts[target] ?? "Unresolved"}</Chip>
        <Chip>Comparison examples · {doc.counts[comparison] ?? "Unresolved"}</Chip>
        <Chip>Example language · {languageName(doc.language)}</Chip>
      </div>
      {!!doc.keep_refused.length && <p>Keeps refused · {doc.keep_refused.join(", ")}</p>}
      {doc.warnings.map((w) => <p key={w.code + (w.side ?? "")} className="muted">{w.message}</p>)}
      <div><Link className="button primary" to={buildStepPath("extract", query, doc.name)}>Use this behavior</Link></div>
      <details><summary>Definition</summary>
      {doc.description && <p>{doc.description}</p>}
      <dl className="kv">
        <div><dt>Name</dt><dd><code>{doc.name}</code></dd></div>
        {doc.definition_digest && <div><dt>Definition digest</dt><dd><code>{doc.definition_digest}</code></dd></div>}
        <div><dt>Track / intent</dt><dd>{doc.track} / {doc.intent}</dd></div>
        <div><dt>Language</dt><dd>{languageName(doc.language)}</dd></div>
        <div><dt>Licence</dt><dd><span className="chip">{doc.licence}</span></dd></div>
        <div><dt>Origin</dt><dd>{doc.origin}</dd></div>
        <div><dt>Pairing</dt><dd>{doc.paired ? "Paired" : "Unpaired"}</dd></div>
        {doc.source && <div><dt>Source</dt><dd>{doc.source}</dd></div>}
        {SIDES.map((s) => doc[s].ref && <div key={s}><dt>{s} set licence</dt><dd>{doc[s].ref.licence ?? "Unknown"}</dd></div>)}
      </dl>
      <div className="actions">
        <CopyCommand argv={root ? ["concept", "show", doc.name, "--workspace", root] : []} />
      </div>
      </details><details><summary>Examples</summary>{SIDES.map((s) => <SideView key={s} concept={doc} name={s} side={doc[s]} />)}</details>
    </section>
  );
}

export function ImportReportView({ report: r }: { report: ImportReport }) {
  if (!r.valid) {
    return (
      <div role="alert">
        <p className="error">
          <strong>Not imported.</strong> <code>{r.code}</code> {describeFailure(r)}{r.side && <> Side: {r.side}.</>}{r.row !== null && <> Row {r.row}.</>}
        </p>
        {SIDES.filter((s) => r.counts[s] != null).map((s) => <p key={s} className="status">{s}: {r.counts[s]} counted before the error</p>)}
      </div>
    );
  }
  return (
    <div role="status">
      <p className="status">Imported {r.concept.name}.</p>
      {SIDES.map((s) => <div key={s}><SideCount side={s} count={r.concept.counts[s]} /></div>)}
      {r.concept.warnings.map((w) => <p key={w.code + (w.side ?? "")} className="muted">{w.message}</p>)}
    </div>
  );
}

function ImportForm({ root, onImported }: { root: string; onImported: (name: string) => void }) {
  const [file, setFile] = useState<File | null>(null);
  const [p, setP] = useState<ImportParams>({ name: "", title: "", kind: "pairs", language: "en", licence: "user-provided" });
  const [report, setReport] = useState<ImportReport | string | null>(null);
  const [busy, setBusy] = useState(false);
  const edited = useRef(new Set<string>());
  const set = (k: keyof ImportParams) => (e: { target: { value: string } }) => { edited.current.add(k); setP({ ...p, [k]: e.target.value }); };
  const kindError = file ? importKindFor(file.name, p.kind) : null;
  const submit = async () => {
    if (!file || kindError || !root) return;
    setBusy(true);
    const r = await workspaceApi.importConcept(file.name, file, p).catch(message);
    setReport(r);
    setBusy(false);
    if (typeof r !== "string" && r.valid) onImported(r.concept.name);
  };
  return (
    <>
      <TaskForm label="Import concept" onSubmit={submit} busy={busy}>
        <label className="form-row">
          Kind
          <select value={p.kind} onChange={set("kind")}>
            <option value="pairs">Contrastive pairs</option>
            <option value="transcripts">Marked transcripts</option>
          </select>
        </label>
        <label className="form-row">File <input type="file" required={!file} accept={p.kind === "pairs" ? ".csv,.jsonl,.ndjson" : ".jsonl,.ndjson"} onChange={(e) => {
          const selected = e.target.files?.[0] ?? null, title = selected?.name.replace(/\.[^.]+$/, "") ?? "";
          setFile(selected); setReport(null);
          setP({ ...p, ...(!edited.current.has("title") && { title }), ...(!edited.current.has("name") && {
            name: title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 64) }) });
        }} /></label>
        {kindError && <p className="error">{kindError}</p>}
        <label className="form-row">Title <input required value={p.title} onChange={set("title")} /></label>
        <label className="form-row">Name <input required pattern="[a-z0-9][a-z0-9\-]{0,63}" value={p.name} onChange={set("name")} /></label>
        <details><summary>Advanced</summary>
        <label className="form-row">Language code <input required value={p.language} onChange={set("language")} /></label>
        <label className="form-row">Licence <input required value={p.licence} onChange={set("licence")} /></label>
        </details>
        <div className="actions"><button className="primary" type="submit" disabled={!root || !!kindError || busy}>{busy ? "Importing…" : "Import concept"}</button>
          <CopyCommand argv={root && file && !kindError && /^[a-z0-9][a-z0-9-]{0,63}$/.test(p.name) && p.title && p.language && p.licence
            ? [...importArgv(file.name, p), "--workspace", root] : []} /></div>
      </TaskForm>
      {typeof report === "string" ? <p className="error">{report}</p> : report && <ImportReportView report={report} />}
    </>
  );
}

/** Step 1: choose or import a concept to extract. */
export function ConceptPage() {
  const [query] = useSearchParams();
  const [entries, reload] = useLoad(() => workspaceApi.concepts(), "concepts");
  const [selected, setSelected] = useState<string | null>(null);
  const g = Array.isArray(entries) ? groupConcepts(entries) : null;
  const linked = query.get("concept");
  const [sourceChoice, setSource] = useState<string>();
  const source = sourceChoice ?? (g?.workspace.some((c) => c.name === linked) ? "Workspace" : "Built-in behaviors");
  const [search, setSearch] = useState("");
  const term = search.trim().toLowerCase();
  const groups = !g ? [] : source === "Workspace" ? [["", g.workspace] as const] :
    [["Behavior", g.behavior], ["Refusal", g.refusal]] as const;
  const matches = groups.map(([label, items]) => ({
    label, items: items.filter((c) => [c.title, c.name, effect(c)].some((value) => value.toLowerCase().includes(term))),
  })).filter(({ items }) => items.length > 0);
  const first = matches[0]?.items[0];
  const requested = selected ?? linked;
  const active = matches.some(({ items }) => items.some((c) => c.name === requested)) ? requested : first?.name;
  const [workspace, retryWorkspace] = useLoad(workspaceApi.configuration, "workspace");
  const root = workspace && typeof workspace !== "string" ? workspace.root : "";
  const importer = useRef<HTMLDetailsElement>(null);
  return <div className="page">
    <BuildSteps current="concept" concept={active ?? undefined} />
    <section className="section">
      <h2>Choose a behavior</h2>
      <fieldset className="radio-set">
        <legend>Concept <InfoTip label="About Concept" text="Examples of the behavior you want and examples to compare it with." /></legend>
        {["Built-in behaviors", "Workspace"].map((v) => <label key={v}>
          <input type="radio" name="source" checked={source === v} onChange={() => { setSource(v); setSelected(null); }} /> {v}
        </label>)}
      </fieldset>
      <details ref={importer}><summary>Import examples</summary><DocsLink topic="concepts" />
        <ImportForm root={root} onImported={(name) => {
          setSource("Workspace"); setSearch(""); setSelected(name); reload();
          if (importer.current) importer.current.open = false;
        }} />
      </details>
      {(typeof workspace === "string" || workspace === undefined) && <p>Workspace unavailable. <button onClick={retryWorkspace}>Retry</button></p>}
      {entries === null && <p role="status">Loading behaviors…</p>}
      {typeof entries === "string" && <p className="error">Could not list behaviors. <button onClick={reload}>Retry</button></p>}
      {g && <>
        <div className="concept-picker">
          <div className="concept-list">
            <label className="form-row">Search behaviors<input type="search" value={search} onChange={(event) => setSearch(event.target.value)} /></label>
            {matches.map(({ label, items }) => <div key={label}>
              {label && <h3>{label}</h3>}
              <ul aria-label={label ? `${label} presets` : "Workspace behaviors"}>
                {items.map((c) => <li key={c.name}>
                  <button type="button" aria-pressed={c.name === active} onClick={() => setSelected(c.name)}>{c.title}</button>
                </li>)}
              </ul>
            </div>)}
            {!matches.length && <p role="status">{term ? "No matching behaviors." : "No behaviors in this source."}</p>}
            {source === "Workspace" && g.invalid.filter((c) => c.name.includes(term)).map((c) =>
              <p key={c.name}>{c.name} · {c.error_code === "concept_draft" ? "Awaiting review" : "Invalid concept"} ({c.error_code})</p>)}
          </div>
          {active && <ConceptDetail key={active} name={active} root={root} />}
        </div>
      </>}
    </section>
    <CopyCommand argv={root ? ["concept", "list", "--workspace", root] : []} />
  </div>;
}
