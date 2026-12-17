# In-browser WebGPU demo

The [static demo](../demo/webgpu/README.md) runs Qwen3.5-0.8B in the browser.
It shows stock and steered replies side by side and highlights differing tokens.
To try it locally, run `node demo/webgpu/serve.mjs` and open
`http://127.0.0.1:8765/` in a WebGPU browser with `shader-f16` support.

## Model and steering

The page loads the q4f16 ONNX export at revision
`8fe9dbe3fb39fe902e18df9be84b6a0ac77ae0f6`. The patched decoder reuses the
original weights. It supports constant F32 additions and full orthogonal
ablations at `resid_post` on blocks 0 through 22. The final block has no
steering input. The browser checks the file's binding by digest before
downloading weights. It cannot run the quantized load-time probe check.

The [example file](../demo/webgpu/README.md#how-the-steering-file-was-made)
adds a pirate style direction at block 8. Chat is single-turn with thinking
off. Output can differ from the CPU reference. Steering quality, capability,
KL, speed and memory use are unmeasured. The always-refused check has not
been run for this model.

## Hosting notes

The demo is a directory of plain files. Upload these from `demo/webgpu/` to any static host and keep the same layout: `index.html`, `demo.js`, `pins.js`, `tenetfile.js`, `diff.js`, `steer.js`, `steerspec.js`, `pirate.tenet.safetensors` and `model/decoder_model_merged_q4f16.tenet.onnx` (1,054,007 bytes). Nothing else from the directory is needed at run time.

- **HTTPS is required.** WebGPU and `crypto.subtle`, which the page uses for the hash checks, only work in a secure context. `localhost` also counts as secure.
- **Headers.** Serve JavaScript as `text/javascript`. The single-threaded runtime needs no cross-origin isolation headers. A content security policy must allow the inline import map, scripts from jsDelivr, WebAssembly and connections to Hugging Face and its redirect targets.
- **Where the bytes come from.** The model weights, tokenizer, chat template and generation config come from Hugging Face at the pinned revisions. They total 596,501,470 bytes, plus the 1,054,007-byte patched graph from the host. ONNX Runtime Web 1.31.1 and `@huggingface/tokenizers` 0.2.0 come from jsDelivr: the modules through an import map with SRI integrity, and the 28,747,738-byte wasm through `fetch` with `integrity`. `check_pins.test.mjs` checks these hashes against the lockfile-installed copies. The page's own size notice shows the sum, 626.3 MB. Self-hosting the weights would mean copying the pinned files and changing the URLs in `pins.js`; the hash checks stay the same.
- **No analytics and no other external scripts.** Prompts and outputs stay in the tab. Model files are kept in the browser's Cache Storage under `tenet-webgpu-demo-v1`.
- **Changing the steering file.** Replace `pirate.tenet.safetensors`, or pass `?file=<path on the same site>`. A file outside the supported subset is refused before any download.
