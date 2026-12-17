// Run: cd demo/webgpu && node --test
import test from "node:test";
import assert from "node:assert/strict";
import { inside } from "./serve.mjs";
import { checkSteer, directionFromSpec, dose, eosFromConfig, vectorFromSpec } from "./steerspec.js";

const H = 4;
const unit = Float32Array.from([1, 0, 0, 0]);

test("unknown steer layer fails closed", () => {
  // resid_post:23 is valid in Tenet but has no tenet_add.23 input in the patched graph.
  assert.throws(() => checkSteer([0, 8], H, { 23: unit }, null), /layer 23 is not a patched block/);
  assert.throws(() => checkSteer([], H, { 8: unit }, null), /not a patched block/);
});

test("unknown ablate layer fails closed", () => {
  assert.throws(() => checkSteer([8], H, null, { 9: unit }), /ablate layer 9/);
});

test("non-unit ablate direction is rejected", () => {
  assert.throws(() => checkSteer([8], H, null, { 8: Float32Array.from([2, 0, 0, 0]) }), /norm 2 is not 1/);
  assert.throws(() => checkSteer([8], H, null, { 8: new Float32Array(H) }), /norm 0 is not 1/);
});

test("rank-k ablate rows must be orthonormal", () => {
  checkSteer([8], H, null, { 8: Float32Array.from([1, 0, 0, 0, 0, 1, 0, 0]) });
  assert.throws(() => checkSteer([8], H, null, { 8: Float32Array.from([1, 0, 0, 0, 1, 0, 0, 0]) }), /not orthogonal/);
  assert.throws(() => checkSteer([8], H, null, { 8: Float32Array.from([1, 0, 0, 0, 0, 2, 0, 0]) }), /row 1 norm 2/);
  assert.throws(() => checkSteer([8], H, null, { 8: new Float32Array(6) }), /length 6, expected r × 4/);
  assert.throws(() => checkSteer([8], H, null, { 8: new Float32Array(2 * H) }), /at least one live row/);
  checkSteer([8], H, null, { 8: Float32Array.from([1, 0, 0, 0, 0, 0, 0, 0]) }); // a zero row is "off"
});

test("wrong length is rejected", () => {
  assert.throws(() => checkSteer([8], H, { 8: new Float32Array(3) }, null), /length 3/);
});

test("valid feeds pass, including an unnormalized add vector", () => {
  checkSteer([0, 8], H, { 8: Float32Array.from([5, 5, 0, 0]) }, { 0: unit });
  checkSteer([0, 8], H, null, null);
});

test("dose is alpha * resid_norm_median, and alpha overrides the spec", () => {
  const spec = { alpha: 0.5, resid_norm_median: 10, layers: [8], vector: [1, 0, 0, 0] };
  assert.equal(dose(spec), 5);
  assert.equal(dose(spec, 0.7), 7);
  assert.deepEqual(Array.from(vectorFromSpec(spec, 0.7)[8]), [7, 0, 0, 0]);
  assert.deepEqual(Array.from(directionFromSpec(spec)[8]), [1, 0, 0, 0]);
  assert.throws(() => dose({ alpha: 0.5 }), /resid_norm_median/);
});

test("EOS ids come from generation_config", () => {
  assert.deepEqual([...eosFromConfig({ eos_token_id: [248046, 248044] })], [248046, 248044]);
  assert.deepEqual([...eosFromConfig({ eos_token_id: 7 })], [7]);
  assert.throws(() => eosFromConfig({}), /no eos_token_id/);
});

test("static server rejects sibling directories and traversal", () => {
  assert.ok(inside("/m/model", "/m/model/onnx/a.onnx"));
  assert.ok(!inside("/m/model", "/m/modelx/secret"));
  assert.ok(!inside("/m/model", "/m/model/../other"));
});
