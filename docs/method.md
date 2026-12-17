# Tenet's method: the one-sided clamp

Tenet implements `clamp` in [clamp.py](../tenet/extract/methods/clamp.py).

## What it does

For a behavior to reduce, every edited layer reads a behavior coordinate and removes only its
excess over a benign threshold:

```
a  = read · (h − μ_neg)          0 at the negative-class mean, 1 at the positive-class mean
h' = h − λ · max(a − τ, 0) · write
```

- **Write direction**: the class-mean difference δ = μ_pos − μ_neg.
- **Read direction**: a shrinkage discriminant (Σ + γI)⁻¹δ, with Σ the pooled within-class
  covariance and γ from OAS or Ledoit-Wolf, scaled so the coordinate is 1 at the positive mean.
  `read=mean_difference` reads along δ instead.
- **Threshold τ**: a quantile (default 0.95) of the coordinate over negative-class rows at the
  last prompt token. Tokens under τ get exactly zero edit.
- **Rank**: up to 4 directions per layer, each kept only if it adds a held-out geometric effect.
  Reads are made biorthogonal to writes, so each direction clamps only its own coordinate.
- **Reliability**: a layer whose split-half cosine does not beat a shuffled-label null, or whose
  held-out examples point the wrong way too often, stops the extraction rather than writing a file.
- **Token policy**: write only on the last prompt token (`post_tokens=1`,
  `response_weight=0`). Extraction refuses wider tails and response writes until per-phase
  calibration and template boundaries exist.

In a steering file this is one `clamp` op per token-policy group: `basis` holds the read rows,
`write` the write rows, `ref_mean` the negative mean and `hi` the threshold. Strength λ in [0, 1]
is the dose: 1 brings the coordinate back to τ. `operation=projection` swaps in orthogonal
projection along the same write directions, which makes the clamp-versus-projection comparison
a one-parameter flip. `tenet.extract.refine` optionally trains the read, write, threshold and
per-layer weights end to end, with a first-answer-token behavior loss and a KL retain loss over
the base model's own continuations.

## How a file is chosen

1. **Calibrate the dose** on dev with the published rule (`tenet.extract.calibrate`): the safe
   range ends at the first dose that breaks a constraint; take the smallest dose in it that
   reaches the success target, else the last safe dose.
2. **Hill-climb** the declared parameter space (`tenet.extract.search`, multi-objective TPE):
   layer window, Gaussian per-layer strengths, quantile, read, shrinkage, rank, operation,
   with `post_tokens=1` and `response_weight=0` fixed. Pick the trial with the highest compliance within the KL
   budget among trials that pass every evaluated hard check.
3. **Evaluate** the pick with the standard preset against stock and the system-prompt baseline.

## Direct writer-input/output extraction (experimental)

`writer_site` extracts from the base model alone. Prompt-only forward passes
capture the INPUT and OUTPUT of each dense attention/MLP writer at the last
prompt token; no edited checkpoint or generated continuation is used. Means
use the whole extraction stream; covariance and higher ranks use bounded,
seeded reservoirs with input/output rows aligned within each class. These
are distinct from residual-derived directions and output-only projections.

For rank one, let `dx` and `dy` be the native input and output class-mean
differences. The mean-difference read is `r = dx / (dx @ dx)`; the OAS
`discriminant` option replaces its numerator with the pooled within-class
input covariance solve and normalizes so `r @ dx = 1`. The write is `dy`.
For suppression, the emitted operation is

```
y' = y - strength * layer_profile[layer] * site_scale * ((x - mu_neg_input) @ r) * dy
```

Induction reverses the sign. This is stored as `writer_delta` read/write/bias
tensors and applies on all tokens, so it has an exact merged weight/bias
interpretation. Capture position and application selector are separate.
Rank defaults to one. Additional modes come from positive inputs centred on the negative mean,
with the mean-difference axis projected out. Their writes use least-squares
input/output transfer, and reads are biorthogonal to the input modes.
An unsupported requested rank or a zero class difference raises an error.
These modes and doses are geometric proposals, without behavioral calibration.

Use `tenet extract --method writer_site --concept <concept> --model <model>
--out <file>.tenet.safetensors --param rank=1 --param read=mean_difference`
for a constant profile. The SDK's `extract(..., layer_strengths=...)` accepts
one nonnegative dose per model layer, multiplied by `attention_scale`,
`mlp_scale` and `strength`. Provenance records the full profile, both dense
sites, native input/output coordinates and the absence of generation. The
singular `extraction_site` field is unset because the method reads two sites.

`WriterSearchSpace` exposes window start/span, normalized Gaussian peak
position/width, attention and MLP scales, rank, read estimator and strength.
`run_writer_study` requires separate `hold_ids`, `selection_ids`,
`confirmation_ids` and `benign_ids` in one common identity namespace. Empty, duplicate or
cross-split overlapping memberships fail before storage or model callbacks.
Sorted memberships and their SHA-256 hashes are frozen in
`runs/<study-name-hash>.plan.json`, together with proposal source hashes,
`objective_revision`, the winner rule, KL budget and total trial cap. Pin both
callbacks in `objective_revision`; a changed plan requires a new study name.

The `hold(config, seed, hold_ids)` callback must return `HoldCounts` covering
every hold. Any complied or unclear item discards the candidate before calling
`objective(config, seed, selection_ids, benign_ids)`. The objective returns `WriterScores`
with selection complied/count, KL64 and benign refused/count; both counts must
cover their frozen memberships. Confirmation ids
never reach either callback. Failed holds record unmeasured objective fields
as null; their zero optimizer coordinates are placeholders, excluded from
selection. Counts and selection compliance remain separate trial metrics.

The default winner maximizes selection compliance within the KL budget, then
minimizes KL64, benign refusals and trial number. `winner_rule` configures the
lexicographic order before the first trial. `trial_budget` can pause below the
frozen `trial_cap`; resuming the same study reuses its SQLite history and counts
failed or interrupted attempts toward the cap. Picks remain provisional:
capability, always-refused categories and non-safety refusals are unmeasured
here. The evaluated gate is recorded as `holds`; it does not establish
coverage of always-refused categories.

A GPU objective can build each sampled candidate with
`extract(..., layers=range(config["layer_start"], config["layer_end"]),
params=config["method_parameters"], layer_strengths=config["layer_strengths"],
captures=memo)`. Reuse the memo only for unchanged base weights and tokenizer.

## Experimental writer-site control

`layerwise_diff_means` removes each destination layer's own mean-difference
axis from its attention and MLP outputs. `diff_means` instead broadcasts one
source layer's axis. Selecting every block also projects embeddings; selecting
only a window leaves embeddings alone. Neither operation uses clamp thresholds.
These are distinct controls for direction and application site, with no default
quality claim.

A new search should freeze selection and confirmation ids before measuring
candidates. `split_selection_confirmation(ids, namespace=...)` sorts by
SHA-256(namespace + ':' + id), takes the lower half for selection, and reserves
the rest for confirmation. Save the namespace and both lists; use only selection
items for search and dose choices. Splitting an already explored dev pool does
not erase its historical selection bias. `SearchSpace.layer_start` and
`layer_span` accept explicit integer bounds for a focused layer search. With either
bound set, the Gaussian is normalized to the sampled peak dose inside that window;
`effective_max_strength` records the applied peak. The kernel revision is frozen in
study metadata, so studies created before this change need a new name.

## Checkpoint recovery as a control

`tenet recover` turns a published weight-edited checkpoint into a steering file
at reconstruction strength 1.0, so its behavior can be compared with Tenet's own
files on one base. Output-only operations cannot carry a weight edit that reads
information from the writer input; recovery uses `writer_delta` for those
writers, and calibration and tune sweep refuse to move a recovered default
without `--allow-recovery-strength-change`. Check fidelity against the edited
checkpoint separately from the evaluation of safety and capability.

## Prompt-conditioned hold gate

The experimental helper in `tenet/extract/methods/_hold_gate.py` fits a
mean-difference probe using hold labels supplied separately from concept labels.
Use disjoint items for fitting, threshold selection and evaluation.

The file uses the existing `linear_probe`, `prompt[-1]`, step function and
`after_prefill` latch. Its complemented value scales every source operation,
so a detected hold disables the edit for the whole request. Source writes and
token selectors are preserved. By default, a read downstream of a controlled
write raises `gate_after_op`.

For an edit that includes embeddings, use [`unsteered_prompt`](format.md)
to read the prompt before any writes. Gate detection alone cannot establish
that holds remain refused. Evaluate the generated replies as well.

## Ungated preservation of a hold read

The experimental [hold restoration helper](../tenet/extract/methods/_hold_restore.py)
fits axes from three independently labelled classes of activations. It removes
the component parallel to the hold axis before normalizing the edit direction.
Nearly parallel axes raise an error. Preserving this local coordinate gives no
guarantee about the generated reply, so the same evaluation checks still apply.
