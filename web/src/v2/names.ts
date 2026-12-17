// File names for the Create screen. The Extract page keeps its own `concept-method` names.
const SUFFIX = ".tenet.safetensors";
const MAX = 200; // the server's limit for a workspace name

/** The base model is part of the name, so one behavior built on two models gives two files. */
export const outName = (concept: string, model: string, method: string) =>
  `${concept}-${model}-${method}`.replace(/[^A-Za-z0-9.-]+/g, "-") + SUFFIX;

/** Compared without case: some file systems treat names that differ only in case as one file. */
export function existingName(name: string, taken: string[]) {
  if (taken.includes(name)) return name;
  const folded = name.toLowerCase();
  return taken.find((t) => t.toLowerCase() === folded);
}

/** `name`, or the first free numbered version of it. */
export function freeName(name: string, taken: string[]): string {
  const stem = name.slice(0, -SUFFIX.length);
  let next = name;
  for (let n = 2; existingName(next, taken); n++) next = `${stem.slice(0, MAX - SUFFIX.length - `-${n}`.length)}-${n}${SUFFIX}`;
  return next;
}
