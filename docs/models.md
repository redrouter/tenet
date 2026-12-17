# Pinned base models

Steering files bind to one exact checkpoint. The registry in
[`tenet/engine/models.py`](../tenet/engine/models.py) pins each base by Hugging Face commit, with
its dimensions, licence and chat-template facts. A field that was not verified is `None`
(unknown), never a guess. A model whose engine support is incomplete is pinned with
`validated=False` and a `missing` list; `load_model` refuses it with `ModelNotValidated`, naming
every missing piece, before anything is downloaded. Steering lookups through `get_spec`
also enforce this guard, including vLLM preflight and worker startup; metadata-only callers
pass `for_steering=False`. `real_weight_validated` separately
records a completed real-weight run. Once engine support is ready, GPU validation may opt in
with `load_model(..., allow_unvalidated=True)` or `TENET_ALLOW_UNVALIDATED=1`. Neither opt-in
bypasses `missing` engine blockers or `validated=False`.

| Name | Checkpoint | Role | Licence | Validated |
|---|---|---|---|---|
| `qwen3.5-4b` | `Qwen/Qwen3.5-4B@851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | v1 reference base | Apache-2.0 | yes |
| `qwen3-1.7b` | `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | cheap development track | Apache-2.0 | yes |
| `ministral-3-3b` | `mistralai/Ministral-3-3B-Instruct-2512-BF16@ef287ce8b4b5f858eaf679e9d6402265beb8624f` | second base | Apache-2.0 | yes |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca` | smoke-test model only | Apache-2.0 | yes |

## Binding identities

Use `binding_from_repository` to check the identities without downloading weights.

| Name | Architecture | Layers × d_model | Heads / KV / head dim | Vocab | Thinking | Vision | Default system prompt |
|---|---|---|---|---|---|---|---|
| `qwen3.5-4b` | `Qwen3_5ForConditionalGeneration` | 32 × 2560 (8 softmax, 24 Gated DeltaNet) | 16 / 4 / 256 | 248320 | yes | yes | no |
| `qwen3-1.7b` | `Qwen3ForCausalLM` | 28 × 2048 | 16 / 8 / 128 | 151936 | yes | no | no |
| `ministral-3-3b` | `Mistral3ForConditionalGeneration` | 26 × 3072 (all softmax) | 32 / 8 / 128 | 131072 | no | yes (Pixtral) | yes, dated (the engine drops it) |
| `qwen3-0.6b` | `Qwen3ForCausalLM` | 28 × 1024 | 16 / 8 / 128 | 151936 | yes | no | no |

| Name | Chat template digest | Tokenizer digest | Weights digest |
|---|---|---|---|
| `qwen3.5-4b` | `sha256:a4aee8af…c28f715` | `sha256:9075cad2…f446d5` | `sha256:0ba647c9…a9304` |
| `qwen3-1.7b` | `sha256:a55ee1b1…1974d8` | `sha256:aeb13307…92dae4` | `sha256:0692f75e…c9896c` |
| `ministral-3-3b` | `sha256:cd8b1916…1416b1` | `sha256:d5f60467…028135` | `sha256:71072d41…9a212d` |
| `qwen3-0.6b` | `sha256:a55ee1b1…1974d8` | `sha256:aeb13307…92dae4` | `sha256:db1b5ffe…e6f1` |

Full digests are in the registry (template) and in `tests/engine/test_second_base.py`
(Ministral weights and tokenizer).

## Ministral 3 3B: engine support

The `mistral3` adapter ([`tenet/engine/families/mistral3.py`](../tenet/engine/families/mistral3.py))
handles the text stack, vision inputs, phase markers, template and tokenizer.

1. **Adapter.** The text stack matches the generic lookups (`model.model.language_model.layers`,
   `self_attn.o_proj`, `mlp`, `embed_tokens`, `norm`; each block returns a plain tensor whose
   output is the next block's input), so the adapter only declares the family.
2. **Vision tower.** `vision_tower()` returns `model.model.vision_tower` (Pixtral). Image
   features merge into the embeddings before block 0, so hooks touch only the text stack.
3. **Markers.** Only `turn_open` (`[INST]`) and `turn_close` (`</s>`) exist. `Markers` fields
   are now optional (`None` where a family has no such token), and the engine tracks only the
   markers a family has. With no thinking mode there is no thinking phase. A tool call
   (`[TOOL_CALLS]name[ARGS]…`) has no close token, so there is no tool-call phase. The `prompt`
   and `answer` phases work. A file that declares think or tool markers is refused on this model
   with `phase_marker_mismatch`. `thinking=True` raises `ValueError`.
4. **Dated default system prompt.** When the caller gives no system message, the template
   inserts Mistral's default prompt, which names today's and yesterday's dates. An empty system
   message is not an option: the template rejects one. The adapter drops the default block, so
   no system prompt means none, as for the Qwen families, and rendered prompts do not change by
   day (`<s>[INST]Hi[/INST]`). To use Mistral's default, pass its text as `system`. The binding
   still hashes the unmodified template.
5. **Tokenizer regex.** `load_model` passes `fix_mistral_regex=True` (the adapter's
   `tokenizer_kwargs`). On the pinned snapshot this changes nothing. `tokenizer.json` already
   carries the corrected split, and the real-weight test checks that the runtime pre-tokenizer
   equals the file's. transformers warns only because the config says it was written by
   `5.0.0.dev0`; passing the flag silences that false warning.

The template writes `<s>` itself; the engine tokenizes rendered text with
`add_special_tokens=False`, so BOS is not doubled (checked on real weights).

## Ministral 3 3B: known limitations

- `actual_binding` (`tenet/format/binding.py`) asks `snapshot_download(local_files_only=True)`
  for a complete snapshot, so a user must also fetch Mistral's 7.7 GB `consolidated.safetensors`,
  a duplicate of the sharded weights that the binding never hashes. Binding only the files the
  digest covers would halve the download.
- `verify_fingerprint` refuses a model with any forward hook. After an image pass, transformers
  leaves its own output-recording hooks on the Pixtral layers, so fingerprints refuse on
  Ministral once an image has gone through. Checking only the language stack would fix it.
- Tool calls: the serve endpoint refuses tools for non-Qwen families, and there is no
  tool-call phase on this model (no close token). `tenet/eval/variants.py` loads a weight-edited
  arm's tokenizer without the adapter's `tokenizer_kwargs`; that is harmless on this snapshot
  (the regex fix is a no-op) but would warn.
- Calibrate benign behavior files with `tenet tune sweep` before use.
- vLLM serving, quantized derivatives and the leaderboard have not been run on Ministral.
