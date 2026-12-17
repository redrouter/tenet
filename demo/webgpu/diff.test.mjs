// Run: cd demo/webgpu && node --test
import test from "node:test";
import assert from "node:assert/strict";
import { firstDifference, tokenDiff, tokenPieces } from "./diff.js";

test("tokens outside the longest common subsequence are marked", () => {
  const [a, b] = tokenDiff([1, 2, 3, 4], [1, 9, 3, 4, 5]);
  assert.deepEqual(a, [false, true, false, false]);
  assert.deepEqual(b, [false, true, false, false, true]);
  assert.deepEqual(tokenDiff([7, 8], [7, 8]), [[false, false], [false, false]]);
  assert.deepEqual(tokenDiff([], [1]), [[], [true]]);
});

test("first difference", () => {
  assert.deepEqual([firstDifference([1, 2, 3], [1, 2, 4]), firstDifference([1, 2], [1, 2, 3]), firstDifference([1], [1])], [2, 2, -1]);
});

test("pieces join to the decoded text, holding split characters for the completing token", () => {
  // A toy byte-level decoder: token 1 and 2 are the two halves of "é".
  const table = { 0: [0x61], 1: [0xc3], 2: [0xa9], 3: [0x62] };
  const decode = (ids) => new TextDecoder().decode(Uint8Array.from(ids.flatMap((i) => table[i])));
  const ids = [0, 1, 2, 3];
  const pieces = tokenPieces(ids, decode);
  assert.deepEqual(pieces, ["a", "", "é", "b"]);
  assert.equal(pieces.join(""), decode(ids));
});
