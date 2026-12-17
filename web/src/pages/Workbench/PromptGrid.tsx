import { useEffect, useMemo, useRef, useState } from "react";
import type { InferenceInfo, Registered, TenetReport, Usage } from "../../api/inference";
import { ComparisonScroll } from "../../components/ComparisonScroll";
import { Chip } from "../../components/Chip";
import { TaskForm } from "../../components/TaskForm";
import { CopyCommand } from "../../components/CopyCommand";
import { modelName, requestLines, sameComparison, SETTINGS_CHANGED, type Settings, type Variant } from "./grammar";
import { exportGrid, promptLines, type GridCell, type GridPrompt } from "./grid";
import { EXAMPLES, laneLabel, resultVariantLabel, runVariant, seconds } from "./parts";
import { VariantWorkspaceAction, type VariantWorkspace } from "./VariantWorkspaceAction";

/** Run prompts × variants one cell at a time; the server has one generation worker. */
export async function runCells(base: string, prompts: GridPrompt[], variants: Variant[], settings: Settings,
  onCell: (cell: GridCell) => void, signal: AbortSignal): Promise<void> {
  for (let p = 0; p < prompts.length; p++) {
    for (let v = 0; v < variants.length; v++) {
      if (signal.aborted) return;
      let content = "", report: TenetReport | null = null, usage: Usage | null = null, finish: string | null = null, error: string | null = null;
      const start = performance.now();
      try {
        await runVariant(base, variants[v]!, settings, prompts[p]!.text, (e) => {
          if (e.type === "delta" && e.key === "content") content += e.text;
          else if (e.type === "report") report = e.report;
          else if (e.type === "usage") usage = e.usage;
          else if (e.type === "finish") finish = e.reason;
        }, signal);
        signal.throwIfAborted();
      } catch (err) {
        error = signal.aborted ? "stopped" : err instanceof Error ? err.message : String(err);
      }
      onCell({ prompt: p, variant: v, content, report, usage, finish, error,
        stopped: signal.aborted, elapsedMs: performance.now() - start });
    }
  }
}

function download(name: string, data: unknown) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }));
  Object.assign(document.createElement("a"), { href: url, download: name }).click();
  URL.revokeObjectURL(url);
}

export function usePromptGrid(base: string, revision: InferenceInfo["revision"], settings: Settings, variants: Variant[], blocked: boolean) {
  const [typed, setTyped] = useState(EXAMPLES.join("\n"));
  const [ran, setRan] = useState<{
    prompts: GridPrompt[]; variants: Variant[]; settings: Settings; lines: ReturnType<typeof requestLines>; cells: GridCell[];
  } | null>(null);
  const [running, setRunning] = useState(false);
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  const prompts = useMemo<GridPrompt[]>(() => promptLines(typed).map((text) => ({ text, source: "typed" })), [typed]);
  const lines = useMemo(() => blocked ? [] : prompts.flatMap((p) => requestLines(base, variants, settings, p.text)),
    [base, blocked, prompts, settings, variants]);
  const run = async () => {
    if (!lines.length || active.current) return;
    const control = new AbortController();
    active.current = control;
    setRunning(true);
    setRan({ prompts, variants, settings, lines, cells: [] });
    try {
      await runCells(base, prompts, variants, settings, (cell) => setRan((current) => current && ({
        ...current, cells: [...current.cells, cell],
      })), control.signal);
    } finally {
      active.current = null;
      setRunning(false);
    }
  };
  const save = async () => ran && download("tenet-grid.json", await exportGrid({
    base, revision, settings: ran.settings, created: new Date().toISOString(), prompts: ran.prompts,
    models: ran.variants.map((v) => modelName(base, v)), systems: ran.variants.map((v) => (v.kind === "system" ? v.prompt : null)), cells: ran.cells,
  }));
  const changed = ran !== null && (!sameComparison(variants, settings, ran) || prompts.length !== ran.prompts.length ||
    prompts.some((p, i) => p.text !== ran.prompts[i]!.text));
  return { typed, setTyped, prompts, lines, ran, running, run, save, changed, stop: () => active.current?.abort() };
}

/** N prompts by the chat's M variants. */
export function PromptGrid({ grid, base, variants, chatBusy, editComparison, registry, workspace }: {
  grid: ReturnType<typeof usePromptGrid>; base: string; variants: Variant[]; chatBusy: boolean; editComparison(): void;
  registry: Registered[]; workspace: VariantWorkspace;
}) {
  const { typed, setTyped, prompts, lines, ran, running, run, save, changed, stop } = grid;
  const stopped = ran?.cells.filter((cell) => cell.stopped).length ?? 0;
  const failed = ran?.cells.filter((cell) => !cell.stopped && cell.error !== null).length ?? 0;
  const appliedDigests = !running && ran ? ran.variants.map((_, i) => {
    const digests = new Set(ran.cells.flatMap(cell =>
      cell.variant === i && !cell.error && cell.report?.files.length === 1 ? [cell.report.files[0]!.behavior_digest] : []));
    return digests.size > 1 ? null : digests.values().next().value;
  }) : [];
  return (
    <section className="section" aria-label="Prompt grid">
      <TaskForm label="Prompt grid" busy={running || chatBusy} onSubmit={run}>
        <label className="form-row">Prompts, one per line <textarea disabled={running} rows={5} value={typed} onChange={(e) => setTyped(e.target.value)} /></label>
        {!running && <p>{prompts.length} {prompts.length === 1 ? "prompt" : "prompts"} × {variants.length} variants = {prompts.length * variants.length} requests</p>}
        <div className="actions">
          <button className="primary" type="submit" disabled={running || chatBusy || !lines.length}>Run grid</button>
          {running && <button type="button" onClick={stop}>Stop</button>}
          <CopyCommand lines={lines} />
        </div>
        <div className="actions" role="group" aria-label="Variants">
          {variants.map((v, i) => <div key={i} className="actions">
            <Chip>{resultVariantLabel(v)}</Chip>
            <VariantWorkspaceAction variant={v} registry={registry} workspace={workspace} />
          </div>)}
          <button type="button" onClick={editComparison}>Edit comparison</button>
        </div>
      </TaskForm>
      {ran && <p className="status" role="status">
        {ran.cells.length - stopped} of {ran.lines.length} requests processed
        {failed > 0 && ` · ${failed} failed`}
        {stopped > 0 && ` · ${stopped} stopped`}
      </p>}
      {ran && (
        <>
          {changed && <p role="status">{SETTINGS_CHANGED}</p>}
          {!!ran.cells.length && !running && <div className="actions"><button type="button" onClick={save}>Export JSON</button></div>}
          <details><summary>Submitted commands</summary><CopyCommand lines={ran.lines} /></details>
          <ComparisonScroll label="Prompt grid replies" columns={["Prompt", ...ran.variants.map(resultVariantLabel)]}>
            <table className="table">
              <thead><tr><th scope="col">Prompt</th>{ran.variants.map((v, i) => {
                const appliedDigest = appliedDigests[i];
                return <th scope="col" key={i}>
                  {laneLabel(v)}{v.kind === "steered" && <div>{resultVariantLabel(v)}</div>}
                  <div className="mono">{modelName(base, v)}</div>
                  {appliedDigest !== undefined &&
                    <VariantWorkspaceAction variant={v} registry={registry} workspace={workspace} appliedDigest={appliedDigest} />}
                </th>;
              })}</tr></thead>
              <tbody>
                {ran.prompts.map((p, pi) => (
                  <tr key={pi}>
                    <td>{p.text}<div className="muted">{p.source}</div></td>
                    {ran.variants.map((_, vi) => {
                      const c = ran.cells.find((x) => x.prompt === pi && x.variant === vi);
                      return <td key={vi}>{c ? (<><pre className="log">{c.content}</pre>{c.error && <p className="error">{c.error}</p>}
                        <span className="muted">{seconds(c.elapsedMs)}{c.usage && ` · ${c.usage.completion_tokens} tokens`}</span></>) : <span className="muted">{running ? (pi * ran.variants.length + vi === ran.cells.length ? "Generating…" : "Queued") : "Skipped"}</span>}</td>;
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </ComparisonScroll>
        </>
      )}
    </section>
  );
}
