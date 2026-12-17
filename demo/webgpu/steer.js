// Greedy decoding of a patched Qwen3.5 ONNX decoder on ONNX Runtime Web (WebGPU),
// with per-block residual steering inputs (see patch_onnx.py).
// Bare specifiers: index.html maps them to the pinned CDN files, prove.html to node_modules.
import * as ort from "onnxruntime-web";
import { Tokenizer } from "@huggingface/tokenizers";
import { checkSteer, eosFromConfig } from "./steerspec.js";

export { vectorFromSpec, directionFromSpec } from "./steerspec.js";
export { ort, Tokenizer };

// Wasm glue from the ORT bundle's directory. One thread: no worker, so no COOP/COEP needed.
ort.env.wasm.wasmPaths = new URL(".", import.meta.resolve("onnxruntime-web")).href;
ort.env.wasm.numThreads = 1;

export function chat(user) {
  return `<|im_start|>user\n${user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`;
}

function halfToFloat(h) {
  const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * 2 ** (e - 15) * (1 + f / 1024);
}

function lastRow(tensor) {
  const v = tensor.dims[tensor.dims.length - 1];
  const n = tensor.data.length;
  const row = new Float32Array(v);
  const isHalf = tensor.type === "float16" && !(tensor.data instanceof Float32Array);
  for (let i = 0; i < v; i++) {
    const x = tensor.data[n - v + i];
    row[i] = isHalf && typeof x === "number" && tensor.data instanceof Uint16Array ? halfToFloat(x) : Number(x);
  }
  return row;
}

function argmax(a) {
  let best = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
  return best;
}

function topk(a, k) {
  return Array.from(a.keys()).sort((x, y) => a[y] - a[x]).slice(0, k);
}

async function fetchJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
}

export async function loadTokenizer(base) {
  const [json, cfg] = await Promise.all([
    fetchJson(`${base}/tokenizer.json`),
    fetchJson(`${base}/tokenizer_config.json`),
  ]);
  return new Tokenizer(json, cfg);
}

// graph, data: URL or bytes of the .onnx file and of the weight file it names `dataName`.
function session(graph, dataName, data, device) {
  return ort.InferenceSession.create(graph, {
    executionProviders: [device],
    externalData: [{ path: dataName, data }],
    graphOptimizationLevel: "all",
  });
}

export class SteeredDecoder {
  static async load(base, decoderFile, { device = "webgpu", embedDevice = "webgpu" } = {}) {
    const data = `${decoderFile.replace(/\.tenet\.onnx$/, ".onnx")}_data`;
    return SteeredDecoder.create({
      embedGraph: `${base}/onnx/embed_tokens_q4f16.onnx`, embedData: `${base}/onnx/embed_tokens_q4f16.onnx_data`,
      decoderGraph: `${base}/onnx/${decoderFile}`, decoderData: `${base}/onnx/${data}`, decoderDataName: data,
      generationConfig: await fetchJson(`${base}/generation_config.json`), device, embedDevice,
    });
  }

  static async create({ embedGraph, embedData, decoderGraph, decoderData, generationConfig,
    decoderDataName = "decoder_model_merged_q4f16.onnx_data", device = "webgpu", embedDevice = "webgpu" }) {
    const self = new SteeredDecoder();
    self.embed = await session(embedGraph, "embed_tokens_q4f16.onnx_data", embedData, embedDevice);
    self.dec = await session(decoderGraph, decoderDataName, decoderData, device);
    self.eos = eosFromConfig(generationConfig);
    self.layers = self.dec.inputNames
      .filter((n) => n.startsWith("tenet_add."))
      .map((n) => Number(n.split(".")[1]));
    self.hidden = 1024;
    return self;
  }

  async release() {
    await this.dec.release();
    await this.embed.release();
  }

  emptyState() {
    const st = {};
    for (const name of this.dec.inputNames) {
      if (name.startsWith("past_key_values")) st[name] = new ort.Tensor("float16", new Uint16Array(0), [1, 2, 0, 256]);
      else if (name.startsWith("past_conv")) st[name] = new ort.Tensor("float16", new Uint16Array(6144 * 4), [1, 6144, 4]);
      else if (name.startsWith("past_recurrent")) st[name] = new ort.Tensor("float16", new Uint16Array(16 * 128 * 128), [1, 16, 128, 128]);
    }
    return st;
  }

  steerFeeds(steer, ablate) {
    // steer: {layer: Float32Array} added to the residual after that block.
    // ablate: {layer: r orthonormal rows, flattened} projected out first. Others: zeros (off).
    checkSteer(this.layers, this.hidden, steer, ablate);
    const feeds = {};
    for (const k of this.layers) {
      const rows = ablate?.[k] ?? new Float32Array(this.hidden);
      feeds[`tenet_add.${k}`] = new ort.Tensor("float32", steer?.[k] ?? new Float32Array(this.hidden), [this.hidden]);
      feeds[`tenet_dir.${k}`] = new ort.Tensor("float32", rows, [rows.length / this.hidden, this.hidden]);
    }
    return feeds;
  }

  async generate(ids, maxNew, steer = null, ablate = null, onToken = null) {
    let state = this.emptyState(), past = 0, cur = ids, firstLogits = null;
    const out = [];
    const fetches = this.dec.outputNames.filter((n) => !n.startsWith("tenet_resid"));
    let stop = "max_new";
    for (let step = 0; step < maxNew; step++) {
      const n = cur.length;
      const { [this.embed.outputNames[0]]: emb } = await this.embed.run({
        [this.embed.inputNames[0]]: new ort.Tensor("int64", BigInt64Array.from(cur.map(BigInt)), [1, n]),
      });
      const pos = new BigInt64Array(3 * n);
      for (let r = 0; r < 3; r++) for (let i = 0; i < n; i++) pos[r * n + i] = BigInt(past + i);
      const feeds = {
        inputs_embeds: emb,
        attention_mask: new ort.Tensor("int64", new BigInt64Array(past + n).fill(1n), [1, past + n]),
        position_ids: new ort.Tensor("int64", pos, [3, 1, n]),
        ...state,
      };
      Object.assign(feeds, this.steerFeeds(steer, ablate));
      const res = await this.dec.run(feeds, fetches);
      past += n;
      const logits = lastRow(res.logits);
      firstLogits ??= logits;
      state = {};
      for (const [name, val] of Object.entries(res)) {
        if (name.startsWith("present.")) state[name.replace("present.", "past_key_values.")] = val;
        else if (name.startsWith("present_")) state[name.replace("present_", "past_")] = val;
      }
      const next = argmax(logits);
      if (this.eos.has(next)) { stop = "eos"; break; }
      out.push(next);
      onToken?.(out);
      cur = [next];
    }
    return { tokens: out, stop, firstLogits, top5: topk(firstLogits, 5) };
  }
}
