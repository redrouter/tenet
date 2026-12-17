import { useEffect, useMemo, useRef, useState, type Dispatch, type ReactNode } from "react";
import { Link } from "react-router";
import { TaskForm } from "../../components/TaskForm";
import { CopyCommand } from "../../components/CopyCommand";
import type { InferenceInfo } from "../../api/inference";
import { Chip } from "../../components/Chip";
import { InfoTip } from "../../components/InfoTip";
import { ComparisonScroll } from "../../components/ComparisonScroll";
import { AppliedStack, compatible, EXAMPLES, SettingsBar, VariantEditor, laneLabel, resultVariantLabel, selectionLabel, runVariant, seconds } from "./parts";
import { columnsReducer, MAX_COLUMNS, MIN_COLUMNS, isLastBaseline, type Column, type ColumnsAction, type ColumnsState } from "./columns";
import { diffNote, tokenDiff } from "./diff";
import { requestLines, sameComparison, SETTINGS_CHANGED, type Settings } from "./grammar";
import { VariantWorkspaceAction, type VariantWorkspace } from "./VariantWorkspaceAction";
import "./workbench.css";

function Response({ column, reference, busy }: { busy: boolean; column: Column; reference: Column | null }) {
  const o = column.output;
  const pieces = reference && o.status === "done" && reference.output.status === "done" ? tokenDiff(reference.output.content, o.content) : null;
  return (
    <>
      {o.reasoning && <details><summary>Thinking ({o.reasoning.length} characters)</summary><pre className="log">{o.reasoning}</pre></details>}
      {o.content && <pre className="reply">
        {pieces ? pieces.map((p, i) => (p.changed ? <ins key={i}>{p.text}</ins> : <span key={i}>{p.text}</span>)) : o.content}
      </pre>}
      {o.error && <p className="error">{o.error}</p>}
      <p className="status">
        {o.status === "running" ? "Generating…" : o.status === "idle" ? (busy ? "Queued" : "Skipped") : `${seconds(o.elapsedMs)} elapsed`}
        {o.usage && ` · ${o.usage.completion_tokens} tokens`}{o.finish && ` · finish: ${o.finish}`}
        {pieces && ` · ${diffNote(reference!.output.content, o.content, pieces, resultVariantLabel(reference!.variant))}`}
      </p>
      {o.report && <AppliedStack report={o.report} />}
    </>
  );
}

export function useChat(base: string, state: ColumnsState, settings: Settings, blocked: boolean) {
  const [prompt, setPrompt] = useState(EXAMPLES[0]!);
  const [editing, setEditing] = useState<number>();
  const [busy, setBusy] = useState(false);
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  const variants = useMemo(() => state.columns.map((c) => c.variant), [state]);
  const lines = blocked ? [] : requestLines(base, variants, settings, prompt);
  const [result, setResult] = useState<{ prompt: string; lines: typeof lines; settings: Settings; comparison: ColumnsState }>();
  const update = (action: ColumnsAction) => setResult((current) => current && ({
    ...current, comparison: columnsReducer(current.comparison, action),
  }));
  const send = async () => {
    if (!lines.length || active.current) return;
    const control = new AbortController();
    active.current = control;
    setResult({ prompt, lines, settings, comparison: state });
    setBusy(true);
    try {
      // One column at a time because the server has one generation worker.
      for (const column of state.columns) {
        if (control.signal.aborted) break;
        update({ type: "start", id: column.id });
        const start = performance.now();
        try {
          await runVariant(base, column.variant, settings, prompt, (event) => update({ type: "event", id: column.id, event }), control.signal);
          control.signal.throwIfAborted();
          update({ type: "done", id: column.id, elapsedMs: performance.now() - start });
        } catch (err) {
          update({ type: "error", id: column.id, message: control.signal.aborted ? "stopped" : err instanceof Error ? err.message : String(err), elapsedMs: performance.now() - start });
        }
      }
    } finally {
      active.current = null;
      setBusy(false);
    }
  };
  const changed = result !== undefined && (prompt !== result.prompt || !sameComparison(variants, settings, {
    settings: result.settings, variants: result.comparison.columns.map((c) => c.variant),
  }));
  return { prompt, setPrompt, editing, setEditing, busy, result, variants, lines, send, changed, stop: () => active.current?.abort() };
}

function LaneTable({ label, columns, revealIndex, action, children }: {
  label: string; columns: Column[]; revealIndex?: number | undefined; action?: (variant: Column["variant"]) => ReactNode; children?: ReactNode;
}) {
  const names = columns.map(({ variant }) => variant.kind === "steered"
    ? `${laneLabel(variant)} · ${resultVariantLabel(variant)}` : laneLabel(variant));
  return <ComparisonScroll label={label} columns={names} revealIndex={revealIndex}>
    <table className="table comparison" aria-label={label} style={{ minWidth: `${columns.length * 16}rem` }}>
      <thead><tr>{columns.map(({ id, variant }, i) => (
        <th key={id} scope="col" aria-label={names[i] + (i === 0 ? " · Reference" : "")}>
          {laneLabel(variant)}
          {variant.kind === "stock" && <InfoTip label="About base model" text="Same model with no steering files." />}
          {variant.kind === "system" && <InfoTip label="About system prompt" text="Same model with an instruction." />}
          {i === 0 && <span className="muted"> · Reference</span>}
          {variant.kind === "steered" && <div className="muted">{resultVariantLabel(variant)}</div>}
          {action?.(variant)}
        </th>
      ))}</tr></thead>
      {children}
    </table>
  </ComparisonScroll>;
}

export function Chat({ chat, info, settings, setSettings, state, dispatch, workspace, blocked, gridBusy, openGrid }: {
  chat: ReturnType<typeof useChat>; info: InferenceInfo; settings: Settings; setSettings: (s: Settings) => void;
  workspace: VariantWorkspace; blocked: boolean; gridBusy: boolean; openGrid(): void; state: ColumnsState; dispatch: Dispatch<ColumnsAction>;
}) {
  const { files } = workspace;
  const { prompt, setPrompt, editing, setEditing, busy, result, variants, lines, send, changed, stop } = chat;
  const [added, setAdded] = useState<number>();
  const chips = useRef(new Map<number, HTMLButtonElement>());
  const next = info.files.find((e) => compatible(e, []) && !variants.some((v) => v.kind === "steered" && v.stack.some((s) => s.file === e.name)));
  const activeIndex = state.columns.findIndex((c) => c.id === editing);
  const active = state.columns[activeIndex];
  const addedIndex = state.columns.findIndex((c) => c.id === added);
  const submittedColumns = result?.comparison.columns;
  const reference = submittedColumns?.[0];
  const locked = busy || gridBusy || blocked;
  return <section className="section workbench-chat" aria-label="Chat comparison">
    <TaskForm label="Chat prompt" busy={busy || gridBusy} onSubmit={send}>
      <label className="form-row">Prompt<textarea required rows={2} value={prompt} onChange={(e) => setPrompt(e.target.value)} /></label>
      <div className="actions">
        <button className="primary" type="submit" disabled={locked || !lines.length}>Compare replies</button>
        {busy && <button type="button" onClick={stop}>Stop</button>}
      </div>
      <div className="actions workbench-variants" role="group" aria-label="Variants">
        {state.columns.map((c) => <button key={c.id} type="button" disabled={locked}
          ref={(button) => {
            if (button) chips.current.set(c.id, button);
            else chips.current.delete(c.id);
          }}
          aria-pressed={active === c} onClick={() => setEditing(active === c ? undefined : c.id)}>
          {c.variant.kind === "steered"
            ? c.variant.stack.map((s) => <Chip key={s.file}>{selectionLabel(s)}</Chip>)
            : <Chip>{laneLabel(c.variant)}</Chip>}
        </button>)}
        <button type="button" disabled={locked || state.columns.length >= MAX_COLUMNS} onClick={() => {
          setAdded(state.next);
          setEditing(state.next);
          dispatch({ type: "add", variant: next ? { kind: "steered", stack: [{ file: next.name, strength: 1 }] } : { kind: "stock" } });
        }}>Add variant</button>
      </div>
      {active && <section className="workbench-editor" aria-labelledby="workbench-edit-heading">
        <h2 id="workbench-edit-heading">{active.variant.kind === "steered" ? "Edit steering" : `Edit ${laneLabel(active.variant).toLowerCase()}`}</h2>
        <VariantEditor key={active.id} disabled={locked} baseline={isLastBaseline(state, active.id)} files={files} info={info} variant={active.variant}
          onChange={(variant) => dispatch({ type: "variant", id: active.id, variant })}>
          {state.columns.length > MIN_COLUMNS && !isLastBaseline(state, active.id) && <button type="button" disabled={locked}
            onClick={() => {
              const neighbor = state.columns[activeIndex + 1] ?? state.columns[activeIndex - 1];
              setEditing(undefined);
              dispatch({ type: "remove", id: active.id });
              if (neighbor) chips.current.get(neighbor.id)?.focus();
            }}>Remove variant</button>}
        </VariantEditor>
      </section>}
      <div className="actions">
        <details><summary>Examples</summary><div className="actions">{EXAMPLES.map((e) => <button key={e} type="button" onClick={() => setPrompt(e)}>{e}</button>)}</div></details>
        <details><summary>Advanced</summary><SettingsBar disabled={busy || gridBusy} settings={settings} onChange={setSettings} /></details>
        <CopyCommand lines={lines} />
      </div>
    </TaskForm>
    <h2>Next comparison</h2>
    <LaneTable label="Next comparison" columns={state.columns} revealIndex={addedIndex >= 0 ? addedIndex : undefined}
      action={variant => <VariantWorkspaceAction variant={variant} registry={info.files} workspace={workspace} />} />
    {result && submittedColumns && reference && <>
      <h2>Last comparison</h2>
      <p>{result.prompt}</p>
      {changed && <p role="status">{SETTINGS_CHANGED}</p>}
      <LaneTable label="Last comparison" columns={submittedColumns}>
        <tbody><tr>{submittedColumns.map((c, i) => {
          const applied = c.output.report?.files;
          const file = applied?.length === 1 && files.find((f) => f.behavior_digest && f.behavior_digest === applied[0]?.behavior_digest);
          return <td key={c.id}>
            <Response column={c} reference={c === reference ? null : reference} busy={busy} />
            {c.output.elapsedMs !== null && <details><summary>Response details</summary><code>{result.lines[i]?.text}</code></details>}
            {file && <Link to={`/inspect?${new URLSearchParams({ file: file.name, digest: file.behavior_digest! })}`}>Inspect file</Link>}
            {!busy && c.output.status === "done" && applied?.length === 1 &&
              <VariantWorkspaceAction variant={c.variant} registry={info.files} workspace={workspace}
                appliedDigest={applied[0]!.behavior_digest} />}
          </td>;
        })}</tr></tbody>
      </LaneTable>
      {!busy && <button type="button" onClick={openGrid}>Try prompt grid</button>}
    </>}
  </section>;
}
