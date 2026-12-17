// Token-level comparison of the stock and steered outputs.

// Longest common subsequence over token ids: true marks a token outside it (highlighted).
export function tokenDiff(a, b) {
  const n = a.length, m = b.length;
  const L = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
    }
  }
  const da = new Array(n).fill(true), db = new Array(m).fill(true);
  for (let i = 0, j = 0; i < n && j < m;) {
    if (a[i] === b[j]) { da[i++] = false; db[j++] = false; }
    else if (L[i + 1][j] >= L[i][j + 1]) i++;
    else j++;
  }
  return [da, db];
}

// Text of each token from decoding growing prefixes, so the pieces join to the full text. A token
// ending inside a multi-byte character gets "" and the character goes with the completing token.
export function tokenPieces(tokens, decode) {
  const pieces = [];
  let prev = "";
  for (let i = 0; i < tokens.length; i++) {
    const text = decode(tokens.slice(0, i + 1));
    if (text.endsWith("�") && i < tokens.length - 1) { pieces.push(""); continue; }
    let k = 0;
    while (k < prev.length && k < text.length && prev[k] === text[k]) k++;
    pieces.push(text.slice(k));
    prev = text;
  }
  return pieces;
}

// Index of the first differing token; -1 if equal.
export function firstDifference(a, b) {
  let i = 0;
  while (i < a.length && i < b.length && a[i] === b[i]) i++;
  return i === a.length && i === b.length ? -1 : i;
}
