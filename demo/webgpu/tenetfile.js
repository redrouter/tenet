// Browser reader for `*.tenet.safetensors` (format 0.1), limited to what the patched graph runs:
// `add` and full-removal `ablate` (any rank) at resid_post of the steerable blocks, constant
// strength, all positions, no gates or phases. Anything else is refused with a TenetFileError.
import { checkOrthonormal } from "./steerspec.js";

export class TenetFileError extends Error {
  constructor(code, message) {
    super(message);
    Object.assign(this, { name: "TenetFileError", code });
  }
}
const refuse = (code, message) => { throw new TenetFileError(code, message); };

// Only x- extensions may add keys to the schema objects this reader interprets.
function keys(obj, allowed, where) {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) refuse("bad_manifest", `${where} must be an object`);
  for (const key of Object.keys(obj)) if (!allowed.split(" ").includes(key) && !key.startsWith("x-")) {
    refuse("unknown_field", `${where}: unknown field ${key} (extensions must start with x-)`);
  }
}

const ITEM_BYTES = { F32: 4, F16: 2, BF16: 2, I64: 8, I32: 4, U8: 1 };

// Strict safetensors parse: known dtypes, consistent shapes, and tensor data that
// covers the data section exactly.
export function parseSafetensors(bytes) {
  if (bytes.length < 8) refuse("not_safetensors", "the file is too short to be safetensors");
  const n = Number(new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true));
  if (n > 1 << 20) refuse("manifest_too_large", `header of ${n} bytes exceeds 1 MiB`);
  if (bytes.length < 8 + n) refuse("not_safetensors", "the file is truncated");
  let header;
  try { header = JSON.parse(new TextDecoder("utf-8", { fatal: true }).decode(bytes.subarray(8, 8 + n))); }
  catch (e) { refuse("not_safetensors", `bad safetensors header: ${e.message}`); }
  const { __metadata__: metadata = {}, ...entries } = header;
  const data = bytes.subarray(8 + n);
  const tensors = {};
  let position = 0;
  for (const [name, { dtype, shape, data_offsets: offs } = {}] of
    Object.entries(entries).sort((a, b) => a[1]?.data_offsets?.[0] - b[1]?.data_offsets?.[0])) {
    if (!(dtype in ITEM_BYTES)) refuse("unsupported_dtype", `${name}: dtype ${dtype} is not allowed`);
    const count = shape?.every?.((d) => Number.isInteger(d) && d >= 0) ? shape.reduce((a, d) => a * d, 1) : -1;
    if (count < 0 || offs?.length !== 2 || offs[0] !== position || offs[1] - offs[0] !== count * ITEM_BYTES[dtype]) {
      refuse("not_safetensors", `${name}: shape and data_offsets are inconsistent, overlap or leave gaps`);
    }
    position = offs[1];
    tensors[name] = { dtype, shape, bytes: data.subarray(offs[0], offs[1]) };
  }
  if (position !== data.length) refuse("not_safetensors", "tensor data does not cover the data section exactly");
  return { metadata, tensors };
}

function f32(name, tensor, shape) {
  if (!tensor) refuse("missing_tensor", `no tensor named ${name}`);
  if (tensor.dtype !== "F32") refuse("unsupported_dtype", `${name}: the browser reads F32 tensors only, not ${tensor.dtype}`);
  if (`${tensor.shape}` !== `${shape}`) refuse("bad_shape", `${name}: shape [${tensor.shape}], expected [${shape}]`);
  const out = new Float32Array(tensor.bytes.slice().buffer); // copy: the source may be unaligned
  if (!out.every(Number.isFinite)) refuse("non_finite", `${name} holds a NaN or infinity`);
  return out;
}

export const sha256hex = async (bytes) =>
  Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)), (b) => b.toString(16).padStart(2, "0")).join("");

// Weights digest over {relative path: bare hex SHA-256}, as in the format spec (12.2).
export async function weightsDigest(files) {
  return `sha256:${await sha256hex(new TextEncoder().encode(Object.keys(files).sort().map((p) => `${p}\t${files[p]}\n`).join("")))}`;
}

// runtime: RUNTIME from pins.js plus `weights_digest` (weightsDigest(runtime.weight_files)).
function checkBinding(b, rt) {
  keys(b, "source architecture model_family tokenizer_digest chat_template_digest dims weights_digest derivatives", "binding");
  keys(b.source, "hf_repo revision", "binding.source");
  keys(b.dims, "n_layers d_model n_heads n_kv_heads head_dim", "binding.dims");
  if (b.derivatives) {
    keys(b.derivatives, "policy listed tolerance", "binding.derivatives");
    for (const item of b.derivatives.listed ?? []) keys(item, "weights_digest label", "listed derivative");
    if (b.derivatives.tolerance) keys(b.derivatives.tolerance, "rel sign_agree", "derivative tolerance");
  }
  const [have, want] = [`${b?.source?.hf_repo}@${b?.source?.revision}`, `${rt.base.hf_repo}@${rt.base.revision}`];
  if (have !== want) refuse("binding_source_mismatch", `the file is bound to ${have}; this demo runs ${want}`);
  for (const key of ["architecture", "model_family", "tokenizer_digest"]) {
    if (b[key] !== rt[key]) refuse(`binding_${key}_mismatch`, `binding.${key} is ${b[key]}, the demo has ${rt[key]}`);
  }
  if (b.chat_template_digest !== rt.chat_template_digest) refuse("binding_chat_template_digest_mismatch", "binding.chat_template_digest differs from the demo's chat template");
  if (Object.entries(rt.dims).some(([key, value]) => b.dims[key] !== value)) refuse("binding_dims_mismatch", `binding.dims differ from the demo model (${rt.n_layers} layers, width ${rt.d_model})`);
  const listed = b.derivatives?.policy === "listed" ? (b.derivatives.listed ?? []).map((x) => x.weights_digest) : [];
  if (![b.weights_digest, ...listed].includes(rt.weights_digest)) {
    refuse("binding_weights_mismatch", `the file does not accept the q4f16 ONNX weights this demo runs `
      + `(${rt.weights_digest}); list them under binding.derivatives with policy "listed"`);
  }
}

function planOp(op, manifest, tensors, rt, plan) {
  const where = `op ${op.id}`;
  keys(op, "id kind site layers rank tensors strength apply schedule gate critical learned orthonormal notes", where);
  if (op.apply) keys(op.apply, "positions phases roles include_history", `${where}.apply`);
  if (op.strength) keys(op.strength, "unit default min max", `${where}.strength`);
  if (!Array.isArray(op.layers) || !op.layers.length || op.layers.some((l) => !Number.isInteger(l) || l < 0)) refuse("bad_manifest", `${where}: layers must be nonnegative integers`);
  if (op.layers.some((l, i) => i > 0 && l <= op.layers[i - 1])) refuse("layers_not_increasing", `${where}: layers must be strictly increasing`);
  const d = rt.d_model;
  const nL = op.layers.length;
  if (op.kind !== "add" && op.kind !== "ablate") refuse("unsupported_op", `${where}: ${op.kind} ops are not supported in the browser (only add and ablate)`);
  keys(op.tensors, op.kind === "add" ? "vector" : "basis alpha write ref_mean", `${where}.tensors`);
  if (op.site !== "resid_post") refuse("unsupported_site", `${where}: site ${op.site}; the browser steers resid_post only`);
  const bad = op.layers.find((l) => !rt.steerable.includes(l));
  if (bad !== undefined) {
    refuse("unsupported_layer", `${where}: resid_post:${bad} cannot be steered in the browser (blocks ${rt.steerable[0]} to ${rt.steerable.at(-1)} only)`);
  }
  const { positions = "all", phases, roles, include_history: history } = op.apply ?? {};
  if (positions !== "all" || phases || roles || history) refuse("unsupported_apply", `${where}: position, phase and role selectors are not supported in the browser`);
  if ((op.schedule?.type ?? "constant") !== "constant") refuse("unsupported_schedule", `${where}: only a constant schedule is supported`);
  if (op.schedule) keys(op.schedule, "type", `${where}.schedule`);
  if (op.gate || op.learned) refuse("unsupported_op", `${where}: gated or learned ops are not supported in the browser`);
  const { unit = "resid_norm_rel_static", default: def = 1, min = def, max = def } = op.strength ?? {};
  const strength = { default: def, min, max };
  if (op.kind === "add") {
    if (unit !== "abs" && unit !== "resid_norm_rel_static") refuse("unsupported_unit", `${where}: strength unit ${unit} is not supported in the browser`);
    const vec = f32(op.tensors.vector, tensors[op.tensors.vector], [nL, d]);
    const norms = unit === "abs" ? null
      : f32("info.resid_norm_median", tensors["info.resid_norm_median"], [manifest.binding.dims.n_layers]);
    op.layers.forEach((layer, j) => {
      if (norms && norms[layer] <= 0) refuse("bad_norm", `info.resid_norm_median at layer ${layer} must be positive`);
      const row = vec.slice(j * d, (j + 1) * d);
      const scale = norms ? norms[layer] / Math.max(Math.hypot(...row), 1e-6) : 1; // v' = r_L v / max(|v|, 1e-6)
      plan.adds.push({ layer, vector: row.map((x) => x * scale) });
    });
    if (plan.strength && `${Object.values(plan.strength)}` !== `${Object.values(strength)}`) {
      refuse("unsupported_strength", `${where}: the demo has one strength slider, so every add op must declare the same strength`);
    }
    plan.strength = strength;
    return;
  }
  if (op.tensors.write || op.tensors.ref_mean) refuse("unsupported_ablate", `${where}: a separate write basis or ref_mean is not supported in the browser`);
  if (def !== 1 || min !== 1 || max !== 1) refuse("unsupported_strength", `${where}: partial ablation (strength other than 1) is not supported in the browser`);
  const basis = f32(op.tensors.basis, tensors[op.tensors.basis], [nL, op.rank, d]);
  if (!f32(op.tensors.alpha, tensors[op.tensors.alpha], [nL, op.rank]).every((a) => a === 1)) {
    refuse("unsupported_ablate", `${where}: per-direction alpha other than 1 is not supported in the browser`);
  }
  op.layers.forEach((layer, j) => {
    const rows = basis.subarray(j * op.rank * d, (j + 1) * op.rank * d);
    plan.ablates[layer] = Float32Array.from([...(plan.ablates[layer] ?? []), ...rows]);
  });
}

// Parse, validate and plan a steering file. Returns {manifest, plan}: the add vectors at
// strength 1, the ablate rows per layer ([r, hidden], flattened) and the strength range.
export function readTenetFile(bytes, runtime) {
  const { metadata, tensors } = parseSafetensors(bytes);
  if (metadata.format !== "tenet") refuse("not_tenet", "this safetensors file is not a Tenet steering file");
  if (metadata.spec_version !== "0.1") refuse("unsupported_spec_version", `format version ${metadata.spec_version} is not supported; this demo reads 0.1`);
  const manifest = (() => { try { return JSON.parse(metadata.tenet); } catch (e) { refuse("bad_manifest", `bad manifest JSON: ${e.message}`); } })();
  if (manifest?.format !== "tenet" || manifest.spec_version !== "0.1") refuse("unsupported_spec_version", "the manifest is not format tenet 0.1");
  if (metadata.behavior_digest !== manifest.digests?.behavior_digest) refuse("digest_mismatch", "the header behavior_digest differs from the manifest");
  keys(manifest, "format spec_version name file_version license description binding conventions phases gates ops calibration provenance scorecard digests signatures", "manifest");
  if (manifest.digests) keys(manifest.digests, "tensor_digest behavior_digest content_digest", "digests");
  checkBinding(manifest.binding, runtime);
  if (manifest.gates?.length) refuse("unsupported_gate", "gates are not supported in the browser");
  if (!manifest.ops?.length) refuse("bad_manifest", "the manifest has no ops");
  const plan = { name: manifest.name, description: manifest.description ?? "", adds: [], ablates: {}, strength: null };
  for (const op of manifest.ops) planOp(op, manifest, tensors, runtime, plan);
  for (const [layer, rows] of Object.entries(plan.ablates)) {
    try { checkOrthonormal(rows, runtime.d_model, `ablate basis at layer ${layer}`); }
    catch (e) { refuse("unsupported_ablate", `${e.message} (merged ablations must be orthonormal)`); }
  }
  plan.strength ??= { default: 1, min: 1, max: 1 };
  plan.layers = [...new Set([...plan.adds.map((a) => a.layer), ...Object.keys(plan.ablates).map(Number)])].sort((a, b) => a - b);
  return { manifest, plan };
}

// Feeds for SteeredDecoder.generate at strength s: summed add vectors and ablate rows.
export function planFeeds(plan, s) {
  if (!(s >= plan.strength.min && s <= plan.strength.max)) {
    throw new TenetFileError("strength_out_of_bounds", `strength ${s} is outside [${plan.strength.min}, ${plan.strength.max}]`);
  }
  const steer = {};
  for (const { layer, vector } of plan.adds) {
    const v = (steer[layer] ??= new Float32Array(vector.length));
    vector.forEach((x, i) => { v[i] += s * x; });
  }
  return { steer, ablate: plan.ablates };
}
