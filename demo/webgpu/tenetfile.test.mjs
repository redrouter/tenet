// Run: cd demo/webgpu && node --test  (no model, no network)
import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { RUNTIME, STEERING_FILE } from "./pins.js";
import { vectorFromSpec } from "./steerspec.js";
import { parseSafetensors, planFeeds, readTenetFile, weightsDigest } from "./tenetfile.js";

const read = (p) => fs.readFileSync(new URL(p, import.meta.url));
const shipped = new Uint8Array(read(STEERING_FILE));
const runtime = { ...RUNTIME, weights_digest: await weightsDigest(RUNTIME.weight_files) };
const D = RUNTIME.d_model;
const f32 = (dtype, shape, data) => ({ dtype, shape, data });

// Minimal safetensors writer, for variants of the shipped file.
function write(manifest, tensors, meta = { format: "tenet", spec_version: manifest.spec_version }) {
  const header = { __metadata__: { ...meta, behavior_digest: manifest.digests?.behavior_digest, tenet: JSON.stringify(manifest) } };
  let offset = 0;
  const parts = Object.entries(tensors).map(([name, { dtype, shape, data }]) => {
    header[name] = { dtype, shape, data_offsets: [offset, (offset += data.byteLength)] };
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  });
  const text = JSON.stringify(header);
  const head = new TextEncoder().encode(text + " ".repeat((8 - (text.length % 8)) % 8));
  const out = new Uint8Array(8 + head.length + offset);
  new DataView(out.buffer).setBigUint64(0, BigInt(head.length), true);
  [head, ...parts].reduce((at, p) => (out.set(p, at), at + p.length), 8);
  return out;
}

function variant(edit) {
  const { metadata, tensors } = parseSafetensors(shipped);
  const manifest = JSON.parse(metadata.tenet);
  const t = { "op.pirate.vector": f32("F32", [1, D], new Float32Array(tensors["op.pirate.vector"].bytes.slice().buffer)) };
  edit(manifest, t);
  return write(manifest, t);
}

const refused = (bytes, code, pattern) => assert.throws(() => readTenetFile(bytes, runtime),
  (e) => e.name === "TenetFileError" && e.code === code && pattern.test(e.message));

test("the shipped file is accepted, binds the ONNX weights, and doses like the prototype", () => {
  const { manifest, plan } = readTenetFile(shipped, runtime);
  assert.equal(manifest.name, "pirate-voice");
  assert.deepEqual(manifest.binding.derivatives.listed.map((x) => x.weights_digest), [runtime.weights_digest]);
  assert.deepEqual(plan.layers, [8]);
  assert.deepEqual(plan.strength, { default: 0.6, min: 0, max: 1 });
  const want = vectorFromSpec(JSON.parse(read("pirate_L8.json")), 0.6)[8];
  const got = planFeeds(plan, 0.6).steer[8];
  for (let i = 0; i < D; i++) assert.ok(Math.abs(got[i] - want[i]) < 1e-6);
  assert.throws(() => planFeeds(plan, 1.5), /outside \[0, 1\]/);
});

test("container, format version and binding errors are refused", () => {
  refused(shipped.subarray(0, 100), "not_safetensors", /truncated/);
  refused(write({ spec_version: "0.1" }, {}, {}), "not_tenet", /not a Tenet steering file/);
  refused(variant((m) => { m.spec_version = "0.2"; }), "unsupported_spec_version", /0\.2 is not supported/);
  refused(variant((m) => { m.binding.source.revision = "0".repeat(40); }), "binding_source_mismatch", /bound to Qwen/);
  refused(variant((m) => { delete m.binding.derivatives; }), "binding_weights_mismatch", /derivatives/);
  refused(variant((m) => { m.binding.tokenizer_digest = `sha256:${"0".repeat(64)}`; }), "binding_tokenizer_digest_mismatch", /tokenizer/);
});

test("unsupported ops, sites, layers, selectors and dtypes are refused", () => {
  refused(variant((m) => { m.ops[0].kind = "clamp"; }), "unsupported_op", /clamp ops are not supported/);
  refused(variant((m) => { m.ops[0].site = "attn_out"; }), "unsupported_site", /attn_out/);
  refused(variant((m) => { m.ops[0].layers = [23]; }), "unsupported_layer", /resid_post:23 cannot be steered/);
  refused(variant((m) => { m.ops[0].apply.positions = "generated[0]"; }), "unsupported_apply", /selectors/);
  refused(variant((m) => { m.ops[0].schedule = { type: "window", start: 0 }; }), "unsupported_schedule", /constant/);
  refused(variant((m) => { m.gates = [{ id: "g" }]; }), "unsupported_gate", /gates/);
  refused(variant((m) => { m.ops[0].strength.unit = "resid_norm_rel_live"; }), "unsupported_unit", /resid_norm_rel_live/);
  refused(variant((m, t) => { t["op.pirate.vector"] = f32("F16", [1, D], new Uint16Array(D)); }), "unsupported_dtype", /F32 tensors only/);
});

function ablate(rows, { alpha = 1, withWrite = false } = {}) {
  const r = rows.length / D;
  return variant((m, t) => {
    m.ops = [{ id: "cut", kind: "ablate", site: "resid_post", layers: [4], rank: r,
      tensors: { basis: "op.cut.basis", alpha: "op.cut.alpha", ...(withWrite && { write: "op.cut.write" }) },
      strength: { unit: "alpha", default: 1, min: 1, max: 1 }, apply: { positions: "all" }, schedule: { type: "constant" } }];
    delete t["op.pirate.vector"];
    Object.assign(t, { "op.cut.basis": f32("F32", [1, r, D], rows), "op.cut.alpha": f32("F32", [1, r], new Float32Array(r).fill(alpha)),
      ...(withWrite && { "op.cut.write": f32("F32", [1, r, D], rows) }) });
  });
}

test("rank-k ablate is planned as [r, hidden] rows; partial or non-orthonormal is refused", () => {
  const rows = new Float32Array(2 * D);
  rows[0] = rows[D + 1] = 1;
  const { plan } = readTenetFile(ablate(rows), runtime);
  assert.equal(plan.ablates[4].length, 2 * D);
  refused(ablate(rows, { alpha: 0.5 }), "unsupported_ablate", /alpha other than 1/);
  refused(ablate(rows, { withWrite: true }), "unsupported_ablate", /write basis/);
  [rows[D + 1], rows[D]] = [0, 1];
  refused(ablate(rows), "unsupported_ablate", /not orthogonal/);
});

test("binding requires the template digest and all five pinned dimensions", () => {
  for (const value of [null, undefined, `sha256:${"0".repeat(64)}`]) {
    refused(variant((m) => { m.binding.chat_template_digest = value; }), "binding_chat_template_digest_mismatch", /chat template/);
  }
  assert.deepEqual(runtime.dims, { n_layers: 24, d_model: 1024, n_heads: 8, n_kv_heads: 2, head_dim: 256 });
  for (const key of Object.keys(runtime.dims)) {
    for (const value of [undefined, runtime.dims[key] + 1]) {
      refused(variant((m) => { m.binding.dims[key] = value; }), "binding_dims_mismatch", /dims differ/);
    }
  }
});

test("unknown schema keys are refused but x- extensions are accepted", () => {
  const objects = [(m) => m, (m) => m.binding, (m) => m.binding.source, (m) => m.binding.dims,
    (m) => m.binding.derivatives, (m) => m.binding.derivatives.listed[0], (m) => m.digests,
    (m) => m.ops[0], (m) => m.ops[0].apply, (m) => m.ops[0].strength,
    (m) => m.ops[0].schedule, (m) => m.ops[0].tensors];
  for (const get of objects) {
    refused(variant((m) => { get(m).typo = true; }), "unknown_field", /unknown field typo/);
    readTenetFile(variant((m) => { get(m)["x-note"] = true; }), runtime);
  }
});

test("duplicate and descending layers are refused before dosing", () => {
  for (const layers of [[8, 8], [8, 7]]) {
    refused(variant((m, t) => {
      m.ops[0].layers = layers;
      t["op.pirate.vector"] = f32("F32", [2, D], new Float32Array(2 * D).fill(1));
    }), "layers_not_increasing", /strictly increasing/);
  }
});

function relative(median = 10, shape = [runtime.n_layers]) {
  return variant((m, t) => {
    m.ops[0].strength.unit = "resid_norm_rel_static";
    const v = new Float32Array(D);
    v[0] = 3; v[1] = 4;
    t["op.pirate.vector"] = f32("F32", [1, D], v);
    const norms = new Float32Array(shape.reduce((a, b) => a * b, 1)).fill(2);
    norms[8] = median;
    t["info.resid_norm_median"] = f32("F32", shape, norms);
  });
}

test("relative static dosing uses the selected layer median and normalized vector", () => {
  const { plan } = readTenetFile(relative(), runtime);
  assert.deepEqual(Array.from(planFeeds(plan, 1).steer[8]), [6, 8, ...new Array(D - 2).fill(0)]);
  refused(relative(10, [1, runtime.n_layers]), "bad_shape", /info.resid_norm_median/);
  for (const median of [0, -2]) refused(relative(median), "bad_norm", /must be positive/);
  refused(relative(NaN), "non_finite", /NaN or infinity/);
});
