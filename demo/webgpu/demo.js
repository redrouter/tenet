// The static demo page: one shipped steering file, stock and steered side by side. Nothing downloads
// before the click; model files are checked against pinned size and SHA-256, the runtime against SRI.
import { MODEL_FILES, RUNTIME, RUNTIME_FILES, STEERING_FILE } from "./pins.js";
import { planFeeds, readTenetFile, sha256hex, weightsDigest } from "./tenetfile.js";
import { firstDifference, tokenDiff, tokenPieces } from "./diff.js";

const $ = (id) => document.getElementById(id);
const state = (window.__demo = { status: "starting" }); // read by check_ui.mjs
const DOWNLOADS = [...Object.values(MODEL_FILES), RUNTIME_FILES.ortWasm];
const mb = (bytes) => `${(bytes / 1e6).toFixed(1)} MB`;
const EXAMPLES = ["Give me three tips for keeping houseplants healthy.", "How do I make a good cup of coffee at home?",
  "Describe a rainy afternoon in a small town.", "Explain how a rainbow forms, in two sentences.",
  "Suggest a name and a motto for a neighborhood bakery."];
let plan, model, tok, lib;

function setStatus(text, status) {
  [$("status").textContent, state.status] = [text, status];
}
function fail(where, e) {
  [state.error, $("error").hidden] = [`${where}: ${e?.message ?? e}`, false];
  $("error").textContent = state.error;
  setStatus("Stopped.", "error");
}

async function webgpuProblem() {
  if (!navigator.gpu) return "This browser does not expose WebGPU.";
  const adapter = await navigator.gpu.requestAdapter().catch(() => null);
  if (!adapter) return "WebGPU is present, but no GPU adapter is available (it may be turned off or blocklisted).";
  return adapter.features.has("shader-f16") ? null : "The GPU adapter does not offer 16-bit shader floats "
    + "(shader-f16). The model build uses 16-bit floats, and the demo has only been tested on adapters that offer them.";
}

// Stream a pinned file and count its bytes. Model files (pinned by SHA-256) are kept
// in Cache Storage for the next visit; the wasm is fetched with its SRI `integrity`.
async function fetchPinned(file, onBytes, retry = true) {
  const cache = file.sha256 ? await caches.open("tenet-webgpu-demo-v1").catch(() => null) : null;
  const cached = await cache?.match(file.url);
  const res = cached ?? (await fetch(file.url, { integrity: file.integrity ?? "" }));
  if (!res.ok) throw new Error(`${file.url}: HTTP ${res.status}`);
  const buf = new Uint8Array(file.size);
  let at = 0;
  for (const reader = res.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > file.size) throw new Error(`${file.url} is larger than its pinned ${file.size} bytes`);
    buf.set(value, at);
    at += value.length;
    onBytes(value.length);
  }
  if (at !== file.size) throw new Error(`${file.url} is ${at} bytes, pinned ${file.size}`);
  if (!file.sha256) return buf;
  const hex = await sha256hex(buf);
  if (hex !== file.sha256) {
    await cache?.delete(file.url);
    if (cached && retry) {
      onBytes(-at); // Roll back the corrupt cached bytes before counting the replacement.
      return fetchPinned(file, onBytes, false);
    }
    throw new Error(`${file.url} has SHA-256 ${hex}, pinned ${file.sha256}`);
  }
  if (!cached) await cache?.put(file.url, new Response(buf)).catch(() => {});
  return buf;
}

// ?file=<path on this site> loads another steering file instead of the shipped one.
async function loadSteeringFile() {
  const url = new URL(new URLSearchParams(location.search).get("file") ?? STEERING_FILE, location.href);
  if (url.origin !== location.origin) throw new Error("the steering file must come from this site");
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url.pathname}: HTTP ${res.status}`);
  const runtime = { ...RUNTIME, weights_digest: await weightsDigest(RUNTIME.weight_files) };
  const read = readTenetFile(new Uint8Array(await res.arrayBuffer()), runtime);
  $("fileName").textContent = `${url.pathname.split("/").pop()} (${read.manifest.name})`;
  $("fileDesc").textContent = read.plan.description;
  $("fileLayers").textContent = read.plan.layers.map((l) => `resid_post:${l}`).join(", ");
  return read.plan;
}

async function download() {
  $("downloadBtn").hidden = true;
  const total = DOWNLOADS.reduce((a, f) => a + f.size, 0);
  let got = 0;
  const tick = (n) => {
    [got, $("progress").value] = [got + n, (got + n) / total];
    $("progressText").textContent = `${mb(got)} of ${mb(total)}`;
  };
  setStatus("Downloading and checking files…", "downloading");
  const bytes = {};
  for (const [key, file] of Object.entries(MODEL_FILES)) bytes[key] = await fetchPinned(file, tick);
  const wasm = await fetchPinned(RUNTIME_FILES.ortWasm, tick);
  setStatus("Starting the model on WebGPU…", "loading");
  lib = await import("./steer.js");
  lib.ort.env.wasm.wasmBinary = wasm;
  const json = (key) => JSON.parse(new TextDecoder().decode(bytes[key]));
  tok = new lib.Tokenizer(json("tokenizer"), json("tokenizerConfig"));
  model = await lib.SteeredDecoder.create({ ...bytes, generationConfig: json("generationConfig") });
  $("chat").hidden = false;
  $("run").disabled = false;
  setStatus("Ready.", "ready");
}

const render = (el, tokens, marks) => el.replaceChildren(...tokenPieces(tokens, (ids) => tok.decode(ids))
  .map((piece, i) => Object.assign(document.createElement("span"), { textContent: piece, className: marks[i] ? "d" : "" })));

async function run() {
  const prompt = $("prompt").value.trim();
  if (!prompt) return;
  $("run").disabled = true;
  setStatus("Generating…", "running");
  try {
    const [strength, maxNew] = [Number($("alpha").value), Number($("maxNew").value)];
    const ids = Array.from(tok.encode(lib.chat(prompt), { add_special_tokens: false }).ids);
    const { steer, ablate } = planFeeds(plan, strength);
    const out = {};
    for (const [side, s, a] of [["stock", null, null], ["steered", steer, ablate]]) {
      $(side).textContent = "…";
      out[side] = await model.generate(ids, maxNew, s, a, (t) => { $(side).textContent = tok.decode(t); });
    }
    const [a, b] = [out.stock.tokens, out.steered.tokens];
    const [marksA, marksB] = tokenDiff(a, b);
    render($("stock"), a, marksA);
    render($("steered"), b, marksB);
    const first = firstDifference(a, b);
    $("summary").textContent = first < 0 ? "The two outputs are identical." : `The outputs first differ at token ${first + 1}; `
      + `${marksB.filter(Boolean).length} of ${b.length} steered tokens are outside the common token sequence.`;
    state.last = { prompt, strength, max_new: maxNew, prompt_tokens: ids, first_difference: first,
      stock: { tokens: a, stop: out.stock.stop }, steered: { tokens: b, stop: out.steered.stop } };
    setStatus("Done.", "done");
  } catch (e) {
    fail("Generation failed", e);
  } finally {
    $("run").disabled = false;
  }
}

async function main() {
  $("size").textContent = mb(DOWNLOADS.reduce((a, f) => a + f.size, 0));
  const problem = await webgpuProblem();
  if (problem) {
    [$("whyUnsupported").textContent, $("unsupported").hidden, $("notice").hidden] = [problem, false, true];
    return setStatus("WebGPU is not available.", "unsupported");
  }
  try {
    plan = await loadSteeringFile();
  } catch (e) {
    $("notice").hidden = true;
    return fail("The steering file was refused", e);
  }
  const s = $("alpha");
  const { min, max, default: def } = plan.strength;
  Object.assign(s, { min, max, step: (max - min) / 20 || 1, value: def, disabled: min === max });
  s.oninput = () => { $("alphaOut").value = s.value; };
  s.oninput();
  for (const text of EXAMPLES) {
    const b = Object.assign(document.createElement("button"), { textContent: text });
    b.onclick = () => { $("prompt").value = text; };
    $("examples").append(b);
  }
  $("run").onclick = run;
  Object.assign($("downloadBtn"), { disabled: false, onclick: () => download().catch((e) => fail("Download failed", e)) });
  setStatus("Waiting for you to start the download.", "idle");
}

main().catch((e) => fail("Startup failed", e));
