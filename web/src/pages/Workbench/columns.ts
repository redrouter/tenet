// Column state for side-by-side chat: two to four variants.
import type { ChatEvent, TenetReport, Usage } from "../../api/inference";
import { MAX_FILES, STRONG_SYSTEM_PROMPT, type Variant } from "./grammar";

export const MIN_COLUMNS = 2, MAX_COLUMNS = 4;

export interface Output {
  status: "idle" | "running" | "done" | "error"; content: string; reasoning: string; report: TenetReport | null;
  usage: Usage | null; finish: string | null; elapsedMs: number | null; error: string | null;
}

export interface Column { id: number; variant: Variant; output: Output }
export interface ColumnsState { next: number; columns: Column[] }

export const EMPTY_OUTPUT: Output = { status: "idle", content: "", reasoning: "", report: null, usage: null, finish: null, elapsedMs: null, error: null };

/** Stock, the mandatory system-prompt baseline, and a steered column with the first registered file. */
export function initialColumns(firstFile?: string): ColumnsState {
  const variants: Variant[] = [
    { kind: "stock" },
    { kind: "system", prompt: STRONG_SYSTEM_PROMPT },
  ];
  if (firstFile) variants.push({ kind: "steered", stack: [{ file: firstFile, strength: 1 }] });
  return { next: variants.length, columns: variants.map((variant, id) => ({ id, variant, output: EMPTY_OUTPUT })) };
}

export type ColumnsAction = { type: "add"; variant: Variant } | { type: "remove"; id: number }
  | { type: "variant"; id: number; variant: Variant } | { type: "start"; id: number } | { type: "event"; id: number; event: ChatEvent }
  | { type: "done"; id: number; elapsedMs: number } | { type: "error"; id: number; message: string; elapsedMs: number };

const output = (state: ColumnsState, id: number, update: (o: Output) => Output): ColumnsState => ({
  ...state, columns: state.columns.map((c) => (c.id === id ? { ...c, output: update(c.output) } : c)),
});

/** The system-prompt baseline is always shown: its last column stays. */
export function isLastBaseline(state: ColumnsState, id: number): boolean {
  const baselines = state.columns.filter((c) => c.variant.kind === "system");
  return baselines.length === 1 && baselines[0]!.id === id;
}

export function columnsReducer(state: ColumnsState, action: ColumnsAction): ColumnsState {
  switch (action.type) {
    case "add":
      if (state.columns.length >= MAX_COLUMNS) return state;
      return { next: state.next + 1, columns: [...state.columns, { id: state.next, variant: action.variant, output: EMPTY_OUTPUT }] };
    case "remove":
      if (state.columns.length <= MIN_COLUMNS || isLastBaseline(state, action.id)) return state;
      return { ...state, columns: state.columns.filter((c) => c.id !== action.id) };
    case "variant": {
      const variant = action.variant;
      if (variant.kind === "steered" && variant.stack.length > MAX_FILES) return state;
      if (variant.kind !== "system" && isLastBaseline(state, action.id)) return state;
      return { ...state, columns: state.columns.map((c) => (c.id === action.id ? { ...c, variant, output: EMPTY_OUTPUT } : c)) };
    }
    case "start":
      return output(state, action.id, () => ({ ...EMPTY_OUTPUT, status: "running" }));
    case "event":
      return output(state, action.id, (o) => {
        const e = action.event;
        const key = e.type === "delta" && e.key === "content" ? "content" : "reasoning";
        if (e.type === "delta") return { ...o, [key]: o[key] + e.text };
        if (e.type === "report") return { ...o, report: e.report };
        if (e.type === "usage") return { ...o, usage: e.usage };
        return { ...o, finish: e.reason };
      });
    case "done":
      return output(state, action.id, (o) => ({ ...o, status: "done", elapsedMs: action.elapsedMs }));
    case "error":
      return output(state, action.id, (o) => ({ ...o, status: "error", error: action.message, elapsedMs: action.elapsedMs }));
  }
}
