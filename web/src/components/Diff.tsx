export interface DiffProps {
  /** Difference, candidate minus reference, with its interval. */
  value: number;
  lo: number;
  hi: number;
  /** Confidence level of the interval, e.g. 0.95. */
  level: number;
  /** How the interval was computed, e.g. "paired bootstrap" or "Wilson". */
  method: string;
  n: number;
  digits?: number;
  unit?: string;
}

/** An interval that touches zero does not show a difference. */
export const isSignificant = (lo: number, hi: number) => lo > 0 || hi < 0;

export function signed(x: number, digits: number): string {
  const s = Math.abs(x).toFixed(digits);
  return Number(s) === 0 ? s : (x < 0 ? "−" : "+") + s;
}

/** A difference with its interval, sample size and significance. */
export function Diff({ value, lo, hi, level, method, n, digits = 1, unit = "" }: DiffProps) {
  if (![value, lo, hi, level, n].every(Number.isFinite)) return <span className="error">invalid difference (non-finite value)</span>;
  const sig = isSignificant(lo, hi);
  return (
    <span className={sig ? "mono" : "mono muted"}>
      {signed(value, digits) + unit} {Math.round(level * 100)}% CI [{signed(lo, digits)}, {signed(hi, digits)}] ({method} interval) n={n}
      {!sig && " not significant"}
    </span>
  );
}
