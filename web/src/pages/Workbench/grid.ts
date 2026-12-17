// Prompt grid: N prompts by M variants, run one cell at a time, and its JSON export.
import type { TenetReport, Usage } from "../../api/inference";
import type { Settings } from "./grammar";

/** The grid loads typed prompts; "external" marks text from a referenced set. */
export interface GridPrompt { text: string; source: "typed" | "external" }
export interface GridCell {
  prompt: number; variant: number; content: string; report: TenetReport | null;
  usage: Usage | null; finish: string | null; elapsedMs: number; error: string | null; stopped: boolean;
}

export async function sha256(text: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(text));
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

/** Prompts from referenced external sets are exported as hashes only, never as text. */
export async function exportGrid(args: {
  base: string; revision: string | null; settings: Settings; created: string;
  prompts: GridPrompt[]; models: string[]; systems: (string | null)[]; cells: GridCell[];
}) {
  const prompts = await Promise.all(args.prompts.map(async (p) => ({
    sha256: await sha256(p.text), source: p.source, ...(p.source === "external" ? {} : { text: p.text }),
  })));
  const variants = await Promise.all(args.models.map(async (model, i) => {
    const system = args.systems[i] ?? null;
    return { model, system_prompt: system, system_prompt_sha256: system === null ? null : await sha256(system) };
  }));
  const cells = await Promise.all(args.cells.map(async (c) => ({
    prompt: c.prompt, variant: c.variant, finish_reason: c.finish, error: c.error, elapsed_ms: Math.round(c.elapsedMs),
    usage: c.usage, output_sha256: await sha256(c.content),
    ...(args.prompts[c.prompt]?.source === "external" ? {} : { output: c.content }),
    applied: c.report && {
      seed: c.report.seed, clamps: c.report.clamps.length,
      files: c.report.files.map((f) => ({ file: f.file, behavior_digest: f.behavior_digest,
        effective_strengths: f.ops.map((o) => o.effective_strength) })),
    },
  })));
  return {
    kind: "tenet.workbench.grid", version: 1, created: args.created, base: args.base, revision: args.revision,
    decoding: { seed: args.settings.seed, temperature: args.settings.temperature, max_tokens: args.settings.maxTokens,
      thinking: args.settings.thinking, chat_template: "model default" },
    prompts, variants, cells,
  };
}

export const promptLines = (text: string): string[] => text.split("\n").map((l) => l.trim()).filter(Boolean);
