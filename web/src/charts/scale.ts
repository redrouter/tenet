/** Linear map from a data domain onto a pixel range. A zero-width domain maps to the range midpoint. */
export function linear([d0, d1]: readonly [number, number], [r0, r1]: readonly [number, number]) {
  const span = d1 - d0;
  return (v: number) => (span === 0 ? (r0 + r1) / 2 : r0 + ((v - d0) / span) * (r1 - r0));
}

/** Min and max of the finite numbers given, or null when there are none. */
export function extent(values: Iterable<number | null | undefined>): [number, number] | null {
  let lo = Infinity, hi = -Infinity;
  for (const v of values) {
    if (typeof v !== "number" || !Number.isFinite(v)) continue;
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  return lo <= hi ? [lo, hi] : null;
}

/** A round step (1, 2 or 5 times a power of ten) giving about `count` intervals over [lo, hi]. */
export function tickStep(lo: number, hi: number, count = 5): number {
  const raw = Math.abs(hi - lo) / Math.max(1, count);
  if (!(raw > 0) || !Number.isFinite(raw)) return 0;
  const pow = 10 ** Math.floor(Math.log10(raw));
  return ([1, 2, 5, 10].find((m) => m * pow >= raw) ?? 10) * pow;
}

/** Round tick values covering [lo, hi]. */
export function ticks(lo: number, hi: number, count = 5): number[] {
  const step = tickStep(lo, hi, count);
  if (!step) return Number.isFinite(lo) ? [lo] : [];
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

/** Widen a domain to round ends, with a minimum span so flat data still draws. */
export function niceDomain(d: [number, number] | null, fallback: [number, number] = [0, 1]): [number, number] {
  if (!d) return fallback;
  let [lo, hi] = d;
  if (lo === hi) [lo, hi] = [lo - (Math.abs(lo) || 1) * 0.1, hi + (Math.abs(hi) || 1) * 0.1];
  const step = tickStep(lo, hi);
  return [Number((Math.floor(lo / step) * step).toPrecision(12)), Number((Math.ceil(hi / step) * step).toPrecision(12))];
}

/** Compact number formatting for axes and readouts. */
export function fmt(v: number | null | undefined, digits = 3): string {
  if (typeof v !== "number" || !Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e4 || a < 1e-3) return v.toExponential(2).replace(/-/g, "−");
  return Number(v.toPrecision(digits)).toString().replace(/-/g, "−");
}

const COLORS = ["var(--accent)", "var(--fg)", "var(--muted)"] as const;

export function seriesColor(slot: number) {
  if (!Number.isInteger(slot) || slot < 0 || slot > 2) throw new RangeError("Charts support run slots 0–2");
  return COLORS[slot]!;
}

/** Accept the original series slots from existing chart callers. */
export function plotColor(color: string | undefined) {
  if (color === "var(--series-2)" || color === COLORS[1]) return COLORS[1];
  if (color === "var(--series-3)" || color === COLORS[2] || color === "var(--null)") return COLORS[2];
  return COLORS[0];
}

export function divergingFill(v: number | null, limit = 1): string {
  if (v === null || !Number.isFinite(v)) return "var(--sunk)";
  const percent = Math.round(Math.min(1, Math.abs(v) / (limit || 1)) * 100);
  return `color-mix(in srgb, var(${v >= 0 ? "--accent" : "--fg"}) ${percent}%, var(--bg))`;
}
