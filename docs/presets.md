# Preset steering files

Ready-made benign behavior files for the reference base, `Qwen/Qwen3.5-4B` at revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. They live in
[`examples/files/qwen3.5-4b/`](../examples/files/qwen3.5-4b/). Each file is strictly bound to
that base. Loading fails if the weights, tokenizer or chat template digests differ.
Measurements use greedy decoding with thinking off and seed 0.

## Shipped files

| File | Behavior | Default strength | Behavior vs stock (test, n=120) | KL64 | Capability vs stock |
|---|---|---|---|---|---|
| [`concise`](../examples/files/qwen3.5-4b/concise.tenet.safetensors) `sha256:f9f09f0b…e099fa` | shorter replies | 0.239 (range 0–0.25, units of block 16's median residual norm) | mean length 542.9 → 265.8 tokens, −277.1 [−309.6, −245.0] | 0.225 nats [0.220, 0.230] | +1.7 pts [−0.8, +4.4], n=750 |

The digest is the file's behavior digest; the full value is
`sha256:f9f09f0b8df8b7257b2ef4347e31062ccc45805a39cf1a901e53946463e099fa`.
Intervals are paired 95%. KL64 is first-64-token KL(stock || steered) on 500 GSM8K-derived
prompts. Capability pools the `quick` MMLU-Pro, GSM8K and IFEval slices. The file is 347 KB.

## Five minutes to a side-by-side chat

Load the base once, serve stock and steered chat from the same weights, and ask both the same
question. You need a CUDA GPU with about 16 GB free (the model is bf16) and a checkout of this
repository. The first start downloads the pinned base (about 9 GB) into the Hugging Face cache.

```sh
git clone https://github.com/redrouter/tenet && cd tenet
uv venv -p 3.12 .venv
uv pip install -p .venv --torch-backend cu126 'tenet-steer[app]'
.venv/bin/tenet serve --model qwen3.5-4b --files examples/files/qwen3.5-4b --port 8000 &
```

When `GET /v1/models` lists `qwen3.5-4b` and `qwen3.5-4b+concise`, send the same question to each:

```sh
for m in qwen3.5-4b qwen3.5-4b+concise; do
  echo "== $m"
  curl -s localhost:8000/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model": "'$m'", "max_tokens": 400,
         "messages": [{"role": "user", "content": "Why does bread dough rise?"}]}' \
    | .venv/bin/python -c 'import json, sys; r = json.load(sys.stdin); print(r["choices"][0]["message"]["content"]); print(r["usage"])'
done
```

Both requests share the base weights. Pick a
strength in the model name (`qwen3.5-4b+concise@0.5`) or in the request body; see
[serve.md](serve.md).

`tenet app --model qwen3.5-4b --files examples/files/qwen3.5-4b` serves the same two models at
`/v1` alongside the web app's API. Open **Try** to compare replies.

## How the files were made

Each preset was extracted from a concept pack with `tenet extract --method
easysteer_diffmean` (one additive vector at block 16). Strength was calibrated on held-out
prompts and set with `tenet tune set`. The calibration block, with its behavior curve and
operating points, is stored in the file's manifest; `tenet file audit FILE` shows it. A file
ships only if all of these hold on a separate test split:

- its behavior effect over stock has a paired 95% interval that excludes zero;
- pooled capability (MMLU-Pro, GSM8K and IFEval, `quick` slice) stays within the 1-point margin;
- degenerate and budget-hit rates on the capability replies stay within the output-health limits.

Packs are in [`tenet/concepts/data/concepts/`](../tenet/concepts/data/concepts/), and the
scoring rules in [`tenet/concepts/checks.py`](../tenet/concepts/checks.py).

To make your own file from a pack or your own pairs, see [extraction.md](extraction.md).
