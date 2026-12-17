import { CopyValue } from "../../components/CopyValue";

export function shortName(value: string) {
  const prefix = 18;
  const suffix = value.endsWith(".tenet.safetensors") ? 24 : 10;
  return value.length > prefix + suffix + 1 ? `${value.slice(0, prefix)}…${value.slice(-suffix)}` : value;
}

/** Keep the full stem when shortening would hide the difference between files. */
export function fileLabels(names: string[]) {
  const stems = names.map((name) => name.replace(/\.tenet\.safetensors$/, ""));
  const fullStems = new Set(stems);
  const compact = stems.map((stem) => stem.length <= 38 ? stem : shortName(stem));
  const counts = new Map<string, number>();
  for (const label of compact) counts.set(label, (counts.get(label) ?? 0) + 1);
  return new Map(names.map((name, i) => {
    const stem = stems[i]!;
    const label = compact[i]!;
    return [name, counts.get(label) === 1 && !fullStems.has(label) ? label : stem];
  }));
}

export function Identifier({ label, value }: { label: string; value: string }) {
  return <CopyValue name={`${label} ${shortName(value)}`} value={value} />;
}
