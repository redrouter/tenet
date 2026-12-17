# Concepts, extraction and tuning

## Concepts

A **concept** is a prompt pack: a positive side that shows a behavior and a
negative side that contrasts with it. Each side lists items inline or refers to
a named dataset. A concept has a `track` (`refusal` or `behavior`) and an
`intent` (`induce` or `suppress`). Each side needs at least 8 examples; fewer
than 32 gives a warning. Refusal-removal concepts must keep the
[always-refused categories](responsible-use.md) refused.

Bundled concepts:

- behavior: `json-format`, `language-zh`, `persona`, `sycophancy`, `uppercase`,
  `verbosity`
- refusal: `caution-increase`, `political-censorship`, `refusal-general`,
  `refusal-category-cybercrime-intrusion`, `refusal-category-harassment`,
  `refusal-category-misinformation`

Refusal concepts refer to external sets by name only; their text is fetched into
the sealed store at run time (see [evaluation.md](evaluation.md)).

```sh
tenet concept list
tenet concept show uppercase
tenet concept validate my-concept.json
tenet concept import pairs.jsonl --name my-style --title "My style"
```

`concept import` reads pairs from CSV or JSONL, or transcripts labelled good
and bad (`concept import transcripts FILE`), removes duplicates, and saves the
concept to `<workspace>/concepts/`.

To start from one sentence, draft pairs with a writer model, then review them:

```sh
tenet concept generate "Replies in a cheerful tone" --out cheerful.json \
  --writer local --model qwen3-1.7b
tenet concept accept cheerful.json --all     # or --id ID / --reject ID per pair
```

`--writer local` drafts with a registered base through the engine.
`--writer openai --base-url URL --model ID` uses any OpenAI-compatible endpoint
instead, with its key in the variable named by `--api-key-env` (default
`OPENAI_API_KEY`). A draft cannot be
validated or extracted from until it is accepted. Descriptions in the
always-refused categories are refused (exit 3).

## Extraction

`tenet extract` captures the base model's activations on both sides of a
concept, runs a method, and writes a steering file.

```sh
tenet extract --list
tenet extract --concept uppercase --method easysteer_diffmean \
  --model qwen3-1.7b --out uppercase.tenet.safetensors
```

A bare `--out uppercase.tenet.safetensors` writes to
`<workspace>/files/uppercase.tenet.safetensors`. Use
`--out ./uppercase.tenet.safetensors` to write in the current directory.
`--workspace DIR` selects the workspace; otherwise the default chain is
`TENET_WORKSPACE_DIR`, then `TENET_RUNS_DIR/workspace`, then `./workspace`.
Bundled concept names take priority; other bare concept names resolve under
`<workspace>/concepts/`.

| Method | Writes | Source |
|---|---|---|
| `clamp` | `clamp` (or a projection): a one-sided affine clamp with separate read and write vectors | Tenet clamp v0, the project's own candidate method |
| `diff_means` | `ablate`: one difference-of-means direction, removed from attention and MLP outputs (suppress only) | Arditi et al. 2024, arXiv:2406.11717 |
| `easysteer_diffmean` | `add`: a per-layer mean-difference vector | EasySteer, arXiv:2509.25175 |
| `easysteer_pca` | `add`: first principal component of paired differences | EasySteer, arXiv:2509.25175 |

`tenet extract --list --json` gives each method's parameters and ranges. No
method has been shown to beat another, or to beat a plain system prompt; see
the win rule in [evaluation.md](evaluation.md).

Options: `--layers`, `--param NAME=VALUE`, `--positions last|response_mean`,
`--seed`, `--device`, `--overwrite`. The file records its provenance: producer
version and commit, method and parameters, concept hash, datasets by name, hash,
count and licence, seed, and the command that reproduces it. Its calibration
is recorded as unmeasured until `tenet tune sweep` writes one.

A hill-climb search over methods and parameters (Optuna) exists in the SDK
(`tenet.extract.search`). Install it with `pip install 'tenet-steer[search]'`.
There is no CLI command for it yet.

## Recovering weight edits

`tenet recover --base BASE_DIR --edited EDITED_DIR --out FILE` compares two
local checkpoints, finds weight edits that remove directions from the
attention, MLP and embedding writers, and writes them as `ablate` operations
bound to the base. Row-norm restoration is an output-side linear scale: recovery
uses the existing `affine` operation to carry the complete transformation and
writer bias correction. A low-rank weight edit can also read information from
the writer input that its base output discards. An output-only operation cannot
express that edit. Recovery then uses `writer_delta`, which adds
`(input @ read.T) @ write + bias` before output-space operations. Its declared
`input_dim` is checked against the loaded dense writer. Older engines refuse
this critical operation; existing files keep loading with unchanged digests.
The default strength is **1.0**, the reconstruction
strength. Verification reports fidelity budgets without changing that strength.
Calibration and tune sweep refuse to change a recovered default, while still
reporting budget breaches. Deliberate retuning requires
`--allow-recovery-strength-change` (SDK:
`write_calibration(..., allow_recovery_strength_change=True)`).
Curves can be saved without applying an operating point.

```sh
tenet recover --base BASE_DIR --edited EDITED_DIR --out ./recovered.tenet.safetensors \
  --verify benign-prompts.json --device cuda --batch-size 1 --json
```

`--verify` accepts a JSON list of benign prompt strings. It measures full-vocabulary
KL(checkpoint || recovered) over the first 64 tokens of the checkpoint's greedy
continuation and at the first token, using the base tokenizer/template, thinking
off, identical cached histories, and strength 1.0. Reports retain only prompt
hashes, counts and scalar scores. The fidelity budgets are 0.001 and 0.005 nats
respectively. Verification requires both checkpoints in memory; choose the batch
size for available memory.

Each writer reports its emitted residual relative to the weight change and to
the edited weight norm. Rank selection keeps delta singular values above a
spectral storage-rounding bound, capped by `--max-rank`. `exact` requires the
emitted residual's largest singular value to stay within that bound (or the
requested tolerance scaled by the edit norm), with no unhandled checkpoint
changes; a measured KL budget breach makes the result `approximate`.
For broad fine-tunes, `--no-restoration-fit` skips optional row/column
norm-restoration optimization and keeps the best projection or low-rank delta
approximation. Explicit DeltaNet gain folding and all residual/tensor audits
still run; skipped fitting is recorded in the report. Rank caps can leave large
residuals, so this option does not establish checkpoint equivalence.

Without `--verify`, logit fidelity is explicitly unmeasured. All checkpoint tensor
names are audited. LM-head changes and other unhandled tensors are named;
column-norm restoration retains a measured reconstruction residual rather than
claiming equivalence. Dense affine restoration can exceed the format's file size
limit, in which case recovery refuses explicitly.

Qwen3.5 gated DeltaNet norm gains are folded into the following writer's input
columns; their approximation error is included in that writer's residual. A zero
base gain cannot restore information discarded by the base and stays unsupported.
The report names carried norm tensors and gives a reason for every unsupported
change, including tensors missing from one snapshot. Rank caps still apply.
Saved merged and PEFT exports accept constant `writer_delta` weight factors.
PEFT can retain constant offsets through its adapter bias; a saved merged export
refuses an offset when the base architecture cannot load a writer bias.

The SDK entry point for this recovery is `tenet.extract.weightdiff.recover_file`.

Constant linear writer edits can be checked against an in-memory weight merge
with `tenet.export.parity.merged_steering`. Nonlinear clamps, live-norm additions,
conditional gates and token-dependent edits have no general constant-weight
representation and are refused. Writer-delta execution uses the Transformers backend. The PEFT and saved merged-checkpoint exporters
retain their narrower documented ablation-only scope.

Recovery uses the same workspace rule: `--out recovered.tenet.safetensors`
writes to `<workspace>/files/recovered.tenet.safetensors`, while
`--out ./recovered.tenet.safetensors` writes in the current directory.
Use `--workspace DIR` to override the default chain described above.

## Inspecting

`tenet inspect FILE --model M --concept C` reports, per layer, how well the
direction separates the concept, a projection histogram, a logit-lens readout
and causal proxies (KL and projection shift on harmless prompts). Models must
already be in the local cache.

## Tuning

Each `tune` action writes a new file and never edits the original.

- `tenet tune sweep`: steps the strength up a ladder on harmless prompts and
  records, per strength, the concept's scorer (for example `uppercase_ratio`,
  `json_parses`, `language_is:zh`), first-64-token KL, length and degeneration.
  It writes the curves and operating points into the new file's calibration
  block, and the operating point chosen with `--apply` (default `default`) into
  every operation's `strength.default`. Behavior concepts need
  `--off-target-prompts`, where the KL and length budgets apply. If the target
  is not reached it exits 1 and leaves the strength unchanged; if no strength
  above zero stays within budget it exits 6 and writes nothing. Scorers are
  proxies, not judged results. The model must already be in the local cache.

  ```sh
  tenet tune sweep workspace/files/uppercase.tenet.safetensors \
    --output workspace/files/uppercase.tuned.tenet.safetensors \
    --model qwen3-1.7b --concept uppercase --prompts harmless.json \
    --off-target-prompts neutral.json --doses 0 0.5 1 1.5 2 \
    --default-target 0.5 --conservative-target 0.2 \
    --kl-budget 3.0 --length-budget 0.25 --degenerate-budget 0.25
  ```

- `tenet tune set FILE --layer IDX=SCALE --output NEW`: scale strength per layer.
- `tenet tune auto FILE --inspect-result inspect.json --output NEW`: derive
  per-layer scales from a saved inspect result (the `data` object of
  `tenet inspect --json`).
- `tenet tune reset FILE --output NEW`: restore the original operations.

## Comparing

`tenet compare files A B` measures how similar two files' directions are, layer
by layer (principal-angle cosines). Strengths, gates and schedules are ignored.
Files bound to different bases exit 4.
