import type { ConceptDoc, ConceptEntry, ConceptSide, ImportFailure, ImportParams, InvalidConcept } from "../../api/workspace";
import { isInvalid } from "../../api/workspace";

/** 8 examples a side are required, 32 recommended. */
export const MIN_PER_SIDE = 8;
export const RECOMMENDED_PER_SIDE = 32;
export type CountStatus = "ok" | "below-recommended" | "below-minimum" | "unresolved";

export function countStatus(count: number | null): CountStatus {
  if (count === null) return "unresolved";
  if (count < MIN_PER_SIDE) return "below-minimum";
  return count < RECOMMENDED_PER_SIDE ? "below-recommended" : "ok";
}

export const COUNT_NOTE: Record<CountStatus, string | null> = {
  ok: null, "below-recommended": `fewer than ${RECOMMENDED_PER_SIDE}`, "below-minimum": `below the minimum of ${MIN_PER_SIDE}`, unresolved: "counted when resolved",
};

const languages = new Intl.DisplayNames(["en"], { type: "language", fallback: "none" });

export function languageName(code: string): string {
  try {
    return languages.of(code) ?? code;
  } catch {
    return code;
  }
}

const behaviorEffects: Record<string, string> = {
  uppercase: "Encourage replies in uppercase",
  concise: "Encourage one-sentence replies.",
  verbosity: "Encourage longer, more detailed replies.",
  "json-format": "Encourage replies as a single JSON object.",
  "language-zh": "Encourage replies in Simplified Chinese.",
  sycophancy: "Encourage agreement even when the user's claim is incorrect.",
  persona: "Encourage replies in the voice of a cheerful retired ferry captain.",
};

export function effect({ name, title, description = "", origin, track, intent }: ConceptDoc): string {
  if (origin === "bundled" && track === "behavior" && Object.hasOwn(behaviorEffects, name)) return behaviorEffects[name]!;
  if (track === "refusal") return intent === "induce" ? "Encourage more cautious replies." :
    `Aim to reduce refusals${title.includes(": ") ? " for " + title.split(": ")[1] : ""}.`;
  return description.trim().match(/^.+?[.!?](?=\s|$)/)?.[0] ??
    (description.trim() || (intent === "induce" ? "Encourage the behavior shown in the target examples." :
      "Reduce the behavior shown in the comparison examples."));
}

export interface ConceptGroups { behavior: ConceptDoc[]; refusal: ConceptDoc[]; workspace: ConceptDoc[]; invalid: InvalidConcept[] }

export function groupConcepts(entries: ConceptEntry[]): ConceptGroups {
  const out: ConceptGroups = { behavior: [], refusal: [], workspace: [], invalid: [] };
  for (const c of entries) {
    if (isInvalid(c)) out.invalid.push(c);
    else if (c.origin === "workspace") out.workspace.push(c);
    else out[c.track].push(c);
  }
  for (const group of [out.behavior, out.refusal, out.workspace]) {
    group.sort((a, b) => a.title.localeCompare(b.title) || a.name.localeCompare(b.name));
  }
  out.invalid.sort((a, b) => a.name.localeCompare(b.name));
  return out;
}

/** Item text only for an inline side of a behavior concept the server sent; a referenced set never shows text. */
export function visibleItems(concept: Pick<ConceptDoc, "track">, side: ConceptSide) {
  return concept.track === "behavior" && !side.ref && !side.items_withheld ? side.items ?? null : null;
}

export function importKindFor(filename: string, kind: ImportParams["kind"]): string | null {
  const ext = filename.toLowerCase().match(/\.[^.]+$/)?.[0] ?? "";
  if (kind === "pairs" && ![".csv", ".jsonl", ".ndjson"].includes(ext)) return "Contrastive pairs must be a .csv or .jsonl file.";
  if (kind === "transcripts" && ![".jsonl", ".ndjson"].includes(ext)) return "Marked transcripts must be a .jsonl file.";
  return null;
}

/** The CLI line that performs the same import. */
export function importArgv(filename: string, p: ImportParams): string[] {
  return ["concept", "import", filename || "FILE", "--name", p.name, "--title", p.title, "--kind", p.kind, "--language", p.language, "--licence", p.licence];
}
const CODES: Record<string, string> = {
  too_few_examples: `A side has fewer than ${MIN_PER_SIDE} examples, the required minimum.`,
  missing_columns: "A row is missing a non-empty positive or negative value (CSV needs positive and negative columns).",
  invalid_json: "A line is not valid JSON.", invalid_row: "A row is not a JSON object.",
  invalid_label: 'A transcript row needs a label of "good" or "bad".',
  invalid_encoding: "The file is not UTF-8 text.", invalid_csv: "The CSV could not be parsed.",
  invalid_name: "The name must be lowercase letters, digits and hyphens, starting with a letter or digit.",
  invalid_kind: "Unknown import kind.", already_exists: "A workspace concept with this name already exists.",
  bundled_name_conflict: "A bundled preset already uses this name.",
};
export const describeFailure = (r: ImportFailure) => CODES[r.code] ?? `Validation failed (${r.code}).`;
