// Steering-spec helpers with no runtime imports, so Node can unit-test them
// (node --test demo/webgpu/steerspec.test.mjs). Used by steer.js in the browser.

export const UNIT_TOL = 1e-3;

// The dose is always alpha * resid_norm_median, on every path (browser, CPU, compare).
export function dose(spec, alpha = spec.alpha) {
  if (!Number.isFinite(alpha) || !Number.isFinite(spec.resid_norm_median)) {
    throw new Error("spec needs numeric alpha and resid_norm_median");
  }
  return alpha * spec.resid_norm_median;
}

export function vectorFromSpec(spec, alpha = spec.alpha) {
  const scale = dose(spec, alpha);
  const steer = {};
  for (const k of spec.layers) steer[k] = Float32Array.from(spec.vector, (x) => x * scale);
  return steer;
}

export function directionFromSpec(spec) {
  const ablate = {};
  for (const k of spec.layers) ablate[k] = Float32Array.from(spec.vector);
  return ablate;
}

// Fail closed: a steer/ablate key the graph has no inputs for, a wrong length,
// or non-orthonormal ablate rows (r × hidden, flattened) is an error, never a silently unsteered run.
export function checkSteer(layers, hidden, steer, ablate) {
  const have = new Set(layers.map(Number));
  for (const [kind, map] of [["steer", steer], ["ablate", ablate]]) {
    for (const [key, vec] of Object.entries(map ?? {})) {
      const k = Number(key);
      if (!have.has(k)) {
        throw new Error(`${kind} layer ${key} is not a patched block (graph has ${[...have].join(",") || "none"})`);
      }
      const ok = kind === "ablate" ? vec.length > 0 && vec.length % hidden === 0 : vec.length === hidden;
      if (!ok) throw new Error(`${kind} layer ${k}: length ${vec.length}, expected ${kind === "ablate" ? "r × " : ""}${hidden}`);
      if (kind === "ablate") checkOrthonormal(vec, hidden, `ablate layer ${k}`, true);
    }
  }
}

// Rows of `flat` ([r, hidden]) must be orthonormal within UNIT_TOL. With zeroRowsOff,
// an all-zero row among several is "off" (the patched graph's padding) and is skipped.
export function checkOrthonormal(flat, hidden, what, zeroRowsOff = false) {
  const r = flat.length / hidden;
  const row = (i) => flat.subarray(i * hidden, (i + 1) * hidden);
  const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);
  const live = [];
  for (let i = 0; i < r; i++) {
    const n = Math.sqrt(dot(row(i), row(i)));
    if (zeroRowsOff && r > 1 && n === 0) continue;
    if (Math.abs(n - 1) > UNIT_TOL) throw new Error(`${what}: ${r === 1 ? "direction" : `row ${i}`} norm ${n} is not 1`);
    for (const j of live) if (Math.abs(dot(row(i), row(j))) > UNIT_TOL) throw new Error(`${what}: rows ${j} and ${i} are not orthogonal`);
    live.push(i);
  }
  if (!live.length) throw new Error(`${what}: at least one live row is required`);
}

export function eosFromConfig(cfg) {
  const e = cfg?.eos_token_id;
  const ids = Array.isArray(e) ? e : e == null ? [] : [e];
  if (!ids.length) throw new Error("generation_config.json has no eos_token_id");
  return new Set(ids.map(Number));
}
