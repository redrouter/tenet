// Token-level difference against the first column. Display tokens are
// words, runs of whitespace and single punctuation marks; the model's own tokens are
// not exposed by the chat API.

export interface Piece { text: string; changed: boolean }

export const tokens = (text: string): string[] => text.match(/\s+|[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu) ?? [];

/** Mark each token of `candidate` that is not part of a longest common subsequence with `reference`. */
export function tokenDiff(reference: string, candidate: string, limit = 3000): Piece[] {
  const a = tokens(reference), b = tokens(candidate);
  if (a.length > limit || b.length > limit) return [{ text: candidate, changed: reference !== candidate }];
  const m = a.length, n = b.length;
  const lcs = Array.from({ length: m + 1 }, () => new Uint16Array(n + 1));
  for (let i = m - 1; i >= 0; i--) {
    for (let j = n - 1; j >= 0; j--) {
      lcs[i]![j] = a[i] === b[j] ? lcs[i + 1]![j + 1]! + 1 : Math.max(lcs[i + 1]![j]!, lcs[i]![j + 1]!);
    }
  }
  const out: Piece[] = [];
  const push = (text: string, changed: boolean) => {
    const last = out[out.length - 1];
    if (last && last.changed === changed) last.text += text;
    else out.push({ text, changed });
  };
  let i = 0, j = 0;
  while (j < n) {
    if (i < m && a[i] === b[j]) (push(b[j]!, false), i++, j++);
    else if (i < m && lcs[i + 1]![j]! >= lcs[i]![j + 1]!) i++;
    else (push(b[j]!, true), j++);
  }
  return out;
}

/** Compare the full replies: candidate highlights cannot represent deleted reference tokens. */
export function diffNote(reference: string, candidate: string, pieces: readonly Piece[], label = "column 1"): string {
  if (reference === candidate) return `identical to ${label}`;
  return pieces.some((p) => p.changed && p.text.trim())
    ? `underlined text differs from ${label}`
    : `Differs from ${label}`;
}
