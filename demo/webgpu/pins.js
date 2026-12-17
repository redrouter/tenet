// Every file the demo page downloads, pinned by revision, size and SHA-256 (sizes and
// hashes from the Hugging Face API at these revisions, checked on downloaded copies).
export const BASE = { hf_repo: "Qwen/Qwen3.5-0.8B", revision: "2fc06364715b967f1860aea9cf38778875588b17" };
export const ONNX = { hf_repo: "onnx-community/Qwen3.5-0.8B-ONNX", revision: "8fe9dbe3fb39fe902e18df9be84b6a0ac77ae0f6" };
const hf = (repo, path, size, sha256) =>
  ({ url: `https://huggingface.co/${repo.hf_repo}/resolve/${repo.revision}/${path}`, path, size, sha256 });

export const MODEL_FILES = {
  tokenizer: hf(BASE, "tokenizer.json", 12807982, "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
  tokenizerConfig: hf(BASE, "tokenizer_config.json", 16709, "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"),
  chatTemplate: hf(BASE, "chat_template.jinja", 7755, "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"),
  generationConfig: hf(ONNX, "generation_config.json", 248, "dc0cbe66543f310896469b7b1448af792f403293a1080baaf04d586c57b23e48"),
  embedGraph: hf(ONNX, "onnx/embed_tokens_q4f16.onnx", 1064, "8218531ac44ae9978d50647f1d907c53c308f758514b992504238c77843c254d"),
  embedData: hf(ONNX, "onnx/embed_tokens_q4f16.onnx_data", 147005440, "ec4a1f13ff942653b52000a7a0ec40504110d8be9a0ecab2da4d3063588ed563"),
  decoderData: hf(ONNX, "onnx/decoder_model_merged_q4f16.onnx_data", 436662272, "468cf83a51e81e27ffb4210268b1b09979e68dd128ad5fe347e5d08721cecc41"),
  // The patched decoder graph (patch_onnx.py output), served with the page.
  decoderGraph: { url: "model/decoder_model_merged_q4f16.tenet.onnx", size: 1054007,
    sha256: "7d6c50e9f401707ca010ca1b14468b878d705d853c1a8ab21fa4aa747270b265" },
};

// What the page runs, for the steering file's base binding check.
export const RUNTIME = {
  base: BASE, architecture: "Qwen3_5ForConditionalGeneration", model_family: "qwen3_5", n_layers: 24, d_model: 1024,
  // Full text dimensions from BASE at its pinned config.json revision.
  dims: { n_layers: 24, d_model: 1024, n_heads: 8, n_kv_heads: 2, head_dim: 256 },
  steerable: Array.from({ length: 23 }, (_, i) => i), // resid_post:23 feeds the final norm: no graph input
  tokenizer_digest: `sha256:${MODEL_FILES.tokenizer.sha256}`,
  chat_template_digest: `sha256:${MODEL_FILES.chatTemplate.sha256}`,
  // The weights actually run, hashed as in the format spec (12.2).
  weight_files: Object.fromEntries([MODEL_FILES.embedData, MODEL_FILES.decoderData].map((f) => [f.path, f.sha256])),
};

export const STEERING_FILE = "pirate.tenet.safetensors";

// ONNX Runtime Web and the tokenizer, pinned by version and SRI hash. index.html's import
// map repeats the module entries; the page fetches the wasm with `integrity`.
const npm = (pkg, file, integrity, size) =>
  ({ url: `https://cdn.jsdelivr.net/npm/${pkg}/dist/${file}`, local: `${pkg.replace(/@[^@/]+$/, "")}/dist/${file}`, integrity, size });
export const RUNTIME_FILES = {
  ort: npm("onnxruntime-web@1.31.1", "ort.webgpu.min.mjs", "sha384-aMG9NGKcj83ZD2AMjPev6sLctK3QhG+MTjMhAxuHlNCjMuYUrTBEHKo9NfA+UqZq"),
  ortGlue: npm("onnxruntime-web@1.31.1", "ort-wasm-simd-threaded.asyncify.mjs",
    "sha384-MZXSqYGZtrCJ8cYZ26C4RYRYYoYtDVV2GnAEL1cLiD+oOr3MrUSe3Hur4S7NidC1"),
  ortWasm: npm("onnxruntime-web@1.31.1", "ort-wasm-simd-threaded.asyncify.wasm",
    "sha384-Da9/alSN2rEHI5XIgPPOp70/HfJ82/URSSpUwy1h4UmGMPkJtb6PoMwvcBHy5h8P", 28747738),
  tokenizers: npm("@huggingface/tokenizers@0.2.0", "tokenizers.min.mjs", "sha384-Tl2lMbeE3RCGFLOUGQ7LhvaagysxiOw/9dulz2sD6jxNa1MckRJQBbYdVHhOoqEs"),
};
