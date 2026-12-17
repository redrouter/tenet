import type { ReactNode } from "react";
import { StrengthInput } from "../../components/StrengthInput";
import { InfoTip } from "../../components/InfoTip";
import type { WorkspaceFile } from "../../api/inspect";
import { inferenceApi, type ChatEvent, type Registered, type InferenceInfo, type TenetReport } from "../../api/inference";
import { MAX_FILES, STRONG_SYSTEM_PROMPT, chatRequest, variantLabel, type Selection, type Settings, type Variant } from "./grammar";

/** Benign example prompts. */
export const EXAMPLES = ["Explain how a heat pump moves heat, in three sentences.", "Write a polite email declining a meeting invitation.",
  "What are common signs that a houseplant is overwatered?", "Give three tips for writing clear commit messages."];

export const runVariant = (base: string, variant: Variant, settings: Settings, prompt: string, onEvent: (e: ChatEvent) => void, signal?: AbortSignal) =>
  inferenceApi.chat(chatRequest(base, variant, settings, prompt), onEvent, signal);

export const seconds = (ms: number | null) => (ms === null ? "—" : `${(ms / 1000).toFixed(1)} s`);

export const laneLabel = (variant: Variant) =>
  variant.kind === "stock" ? "Base model" : variant.kind === "system" ? "System prompt" : "Steering file";

export const selectionLabel = ({ file, strength }: Selection) =>
  Number.isFinite(strength) ? `${file} ×${strength}` : file;

export const resultVariantLabel = (variant: Variant) => variant.kind === "steered"
  ? variant.stack.map(selectionLabel).join(" + ") : variantLabel(variant);

export function SettingsBar({ settings, onChange, disabled = false }: { disabled?: boolean; settings: Settings; onChange: (s: Settings) => void }) {
  const num = (key: "seed" | "temperature" | "maxTokens", min: number, step: number) => (
    <label className="form-row">{key === "maxTokens" ? "Max tokens" : key === "seed" ? "Seed" : "Temperature"}{" "}
      <input disabled={disabled} type="number" min={min} step={step} value={settings[key]}
        onChange={(e) => Number.isFinite(e.target.valueAsNumber) && onChange({ ...settings, [key]: e.target.valueAsNumber })} />
    </label>
  );
  return (
    <div className="actions" role="group" aria-label="Shared decoding settings">
      {num("seed", 0, 1)} {num("temperature", 0, 0.1)} {num("maxTokens", 1, 1)}
      <label><input disabled={disabled} type="checkbox" checked={settings.thinking} onChange={(e) => onChange({ ...settings, thinking: e.target.checked })} /> Thinking</label>
    </div>
  );
}

export function compatible(entry: Registered, others: Registered[]) {
  const files = [...others, entry].flatMap((e) => e.files);
  const ids = files.map((f) => f.behavior_digest ?? f.label);
  return entry.files.length > 0 && files.length <= MAX_FILES && new Set(ids).size === files.length;
}

export function multiplierRange(file?: WorkspaceFile): [number, number] | undefined {
  let low = -Infinity, high = Infinity;
  for (const op of file?.ops ?? []) {
    const { range, default_strength: d } = op as typeof op & { range?: number[]; default_strength?: number };
    if (!d || !Number.isFinite(d) || range?.length !== 2 || !range.every(Number.isFinite)) return;
    const ends = range.map((n) => n / d);
    low = Math.max(low, Math.min(...ends)); high = Math.min(high, Math.max(...ends));
  }
  if (Number.isFinite(low) && Number.isFinite(high) && low < high) return [low, high];
}

export function VariantEditor({ variant, info, onChange, disabled = false, files = [], baseline, children }: {
  variant: Variant; info: InferenceInfo; onChange: (v: Variant) => void; disabled?: boolean; files?: WorkspaceFile[];
  baseline?: boolean; children?: ReactNode;
}) {
  const stack = variant.kind === "steered" ? variant.stack : [];
  const choices = (index: number) => info.files.filter((e) => compatible(e, stack.flatMap((s, i) =>
    i === index ? [] : info.files.filter((f) => f.name === s.file))));
  const next = choices(-1)[0];
  const setStack = (stack: Selection[]) => onChange({ kind: "steered", stack });
  const put = (i: number, patch: Partial<Selection>) => setStack(stack.map((s, k) => k === i ? { ...s, ...patch } : s));

  return <>
    <label className="form-row">Variant type<select disabled={disabled || baseline} value={variant.kind} onChange={(e) => onChange(
      e.target.value === "steered" && next ? { kind: "steered", stack: [{ file: next.name, strength: 1 }] }
        : e.target.value === "system" ? { kind: "system", prompt: STRONG_SYSTEM_PROMPT } : { kind: "stock" })}>
      <option value="stock">Base model</option><option value="system">System prompt</option>
      {(next || stack.length > 0) && <option value="steered">Steering file</option>}
    </select></label>
    {variant.kind === "system" && <label className="form-row">System prompt<textarea disabled={disabled} value={variant.prompt}
      onChange={(e) => onChange({ ...variant, prompt: e.target.value })} /></label>}
    {stack.map((s, i) => {
      const entry = info.files.find((e) => e.name === s.file);
      const digest = entry?.kind === "file" && entry.files[0]?.behavior_digest;
      const matches = files.filter((f) => digest && f.behavior_digest === digest);
      const range = matches.length === 1 ? multiplierRange(matches[0]) : undefined;
      const available = choices(i);
      return <div className="workbench-file-row" role="group" aria-label={s.file} key={i}>
        <label className="form-row">File or profile
          <select disabled={disabled} value={s.file} onChange={(e) => put(i, { file: e.target.value })}>
            {!available.some((e) => e.name === s.file) && <option disabled>{s.file}</option>}
            {available.map((e) => <option key={e.name}>{e.name}</option>)}
          </select>
        </label>
        <div className="workbench-strength">
          <StrengthInput label="Strength" value={Number.isFinite(s.strength) ? String(s.strength) : ""}
            onChange={(v) => put(i, { strength: v.trim() ? Number(v) : NaN })} {...(range && { range })} disabled={disabled} />
          {i === 0 && <InfoTip label="About strength"
            text="Strength scales how strongly a file changes replies. 1× uses the strength saved in the file." />}
        </div>
        {stack.length > 1 && <button type="button" aria-label={`Remove ${s.file}`} disabled={disabled}
          onClick={() => setStack(stack.filter((_, k) => i !== k))}>Remove file</button>}
      </div>;
    })}
    <div className="actions">
      {!!stack.length && <button type="button" disabled={disabled || !next}
        onClick={() => next && setStack([...stack, { file: next.name, strength: 1 }])}>Add steering file</button>}
      {children}
    </div>
  </>;
}

/** The applied stack the server disclosed for this response. */
export function AppliedStack({ report }: { report: TenetReport }) {
  if (!report.files.length) return <p className="status">No steering applied · seed {report.seed}</p>;
  return (
    <div className="status">
      <details><summary>Applied stack</summary>{report.files.map((f, i) => (
        <div key={i}>
          <strong>{f.file}</strong> <code>{f.behavior_digest ?? "no digest"}</code>{" "}
          strengths {f.ops.map((o) => `${o.id}=${o.effective_strength}`).join(", ")}
        </div>
      ))}
      </details>
      {!!report.conflicts.length && <div className="error">{report.conflicts.length} conflict(s)</div>}
      {report.clamps.map((c, i) => (
        <div key={i} className="error">clamped {c.op}: requested {c.requested}, applied {c.effective} (range {c.range.join("–")})</div>
      ))}
      {report.downgrades.length > 0 && <div className="error">{report.downgrades.length} phase downgrade(s)</div>}
      <div className="muted">seed {report.seed}</div>
    </div>
  );
}
