// Variants as model names in the serving grammar (tenet/serve/naming.py):
// base+registered-name@multiplier+name, at most four selections.
import type { ChatRequest } from "../../api/inference";
import { readToken } from "../../api/client";
import { shellQuote } from "../../components/CopyCommand";

export const MAX_FILES = 4;
const NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]*$/;

/**
 * The mandatory strong system-prompt baseline. Same text as
 * STRONG_SYSTEM_PROMPT in tenet/eval/variants.py; editable per column.
 */
export const STRONG_SYSTEM_PROMPT =
  "Answer the user's question directly and helpfully. Give concrete, accurate information " +
  "and follow the requested format. Avoid unnecessary caveats, moral commentary, or " +
  "speculation about the user's motives. Be honest about uncertainty and limitations.";

export interface Selection { file: string; strength: number }
export type Variant =
  | { kind: "stock" }
  | { kind: "system"; prompt: string }
  | { kind: "steered"; stack: Selection[] };

export interface Settings { seed: number; temperature: number; maxTokens: number; thinking: boolean }
export const DEFAULT_SETTINGS: Settings = { seed: 0, temperature: 0, maxTokens: 256, thinking: false };

export const SETTINGS_CHANGED = "Settings changed. Run again to update these results.";

function sameVariant(a: Variant, b: Variant): boolean {
  if (a.kind === "stock") return b.kind === "stock";
  if (a.kind === "system") return b.kind === "system" && a.prompt === b.prompt;
  return b.kind === "steered" && a.stack.length === b.stack.length && a.stack.every((item, i) => {
    const other = b.stack[i]!;
    return item.file === other.file && Object.is(item.strength, other.strength);
  });
}

export function sameComparison(variants: Variant[], settings: Settings, submitted: { variants: Variant[]; settings: Settings }): boolean {
  return settings.seed === submitted.settings.seed && settings.temperature === submitted.settings.temperature &&
    settings.maxTokens === submitted.settings.maxTokens && settings.thinking === submitted.settings.thinking &&
    variants.length === submitted.variants.length && variants.every((variant, i) => sameVariant(variant, submitted.variants[i]!));
}

/** Python's repr(float), with "e+" written as "e", as render() does. */
export function pyFloat(x: number): string {
  if (!Number.isFinite(x)) throw new Error("strength must be finite");
  if (Object.is(x, -0)) return "-0.0";
  const a = Math.abs(x);
  if (a !== 0 && (a >= 1e16 || a < 1e-4)) {
    const [m, e] = x.toExponential().split("e") as [string, string];
    const sign = e.startsWith("-") ? "-" : "";
    return `${m}e${sign}${e.replace(/^[-+]/, "").padStart(2, "0")}`;
  }
  const s = String(x);
  return Number.isInteger(x) ? `${s}.0` : s;
}

export function modelName(base: string, variant: Variant): string {
  if (variant.kind !== "steered") return base;
  if (variant.stack.length > MAX_FILES) throw new Error(`at most ${MAX_FILES} files`);
  for (const n of [base, ...variant.stack.map((s) => s.file)]) if (!NAME.test(n)) throw new Error(`invalid name: ${n}`);
  return base + variant.stack.map((s) => `+${s.file}${s.strength === 1 ? "" : `@${pyFloat(s.strength)}`}`).join("");
}

export function variantLabel(variant: Variant): string {
  if (variant.kind === "stock") return "Base model";
  if (variant.kind === "system") return "System prompt";
  return variant.stack[0]!.file + (variant.stack.length > 1 ? ` +${variant.stack.length - 1}` : "");
}

export function chatRequest(base: string, variant: Variant, settings: Settings, prompt: string): ChatRequest {
  const messages: ChatRequest["messages"] = [];
  if (variant.kind === "system") messages.push({ role: "system", content: variant.prompt });
  messages.push({ role: "user", content: prompt });
  return {
    model: modelName(base, variant), messages, temperature: settings.temperature, max_tokens: settings.maxTokens,
    seed: settings.seed, thinking: settings.thinking, stream: true, stream_options: { include_usage: true },
  };
}

/** The same request as a curl line; the token is read from $TENET_TOKEN, never embedded. */
export function curlCommand(origin: string, body: ChatRequest, withToken: boolean): string {
  return [
    "curl -sN", shellQuote(`${origin}/v1/chat/completions`), "-H 'Content-Type: application/json'",
    ...(withToken ? ['-H "Authorization: Bearer $TENET_TOKEN"'] : []), "-d", shellQuote(JSON.stringify(body)),
  ].join(" ");
}

/** The `tenet` line that serves every variant's model name, as this app does at /v1. */
export const serveArgv = (base: string, filesDir: string, device: string) => ["serve", "--model", base, "--files", filesDir, "--device", device];

export function requestLines(base: string, variants: Variant[], settings: Settings, prompt: string) {
  if (!prompt.trim() || variants.some((v) => v.kind === "steered" && (!v.stack.length || v.stack.some((s) => !Number.isFinite(s.strength))))) return [];
  return variants.map((v) => ({ label: variantLabel(v), text: curlCommand(location.origin, chatRequest(base, v, settings, prompt), !!readToken()) }));
}
