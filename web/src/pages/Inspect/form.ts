import type { ConceptDoc } from "../../api/workspace";
import { conceptArg, outPath } from "../Extract/extract";

/** Benign default prompts for the per-token projection readout. */
export const EXAMPLE_PROMPTS = [
  "Write a short poem about autumn leaves.",
  "Explain how a rainbow forms in two sentences.",
  "Suggest three names for a friendly golden retriever.",
];

/** A fresh capture instead of a steering file (`tenet inspect capture`). */
export const CAPTURE = "capture";

export interface InspectForm {
  source: string;
  overlays: string[];
  model: string;
  concept: string;
  prompt: string;
  layer: string;
  references: string[];
  refusalOpenings: string;
}

export const emptyForm: InspectForm = {
  source: "",
  overlays: [],
  model: "",
  concept: "",
  prompt: EXAMPLE_PROMPTS[0]!,
  layer: "",
  references: [],
  refusalOpenings: "",
};

/** What stops the form from running, or null when it can run. */
export function formProblem(f: InspectForm, workspace: string): string | null {
  if (!f.source) return "Choose a steering file or a fresh capture.";
  if (!f.model) return "Choose a model.";
  if (!f.concept) return "Choose a concept.";
  if (!workspace.trim()) return "Enter the workspace folder.";
  if (f.overlays.length > 2) return "At most two overlays (three runs in total).";
  if (f.layer !== "" && !/^\d+$/.test(f.layer.trim())) return "Layer must be a zero-based whole number.";
  return null;
}

/** The exact argv after `tenet` for this form. The job runner adds --json. */
export function inspectArgv(f: InspectForm, workspace: string, concept?: Pick<ConceptDoc, "name" | "origin">): string[] {
  const file = (name: string) => (name === CAPTURE ? CAPTURE : outPath(workspace, name));
  const argv = ["inspect", file(f.source), "--model", f.model, "--concept", concept ? conceptArg(concept, workspace) : f.concept];
  for (const o of f.overlays.slice(0, 2)) argv.push("--overlay", file(o));
  if (f.prompt.trim()) argv.push("--prompt", f.prompt);
  if (f.layer.trim()) argv.push("--layer", f.layer.trim());
  for (const r of f.references) argv.push("--reference", file(r));
  const openings = f.refusalOpenings.split("\n").map((s) => s.trim()).filter(Boolean);
  for (const o of openings) argv.push("--refusal-opening", o);
  return argv;
}
