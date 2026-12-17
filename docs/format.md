# Steering files

A **steering file** (`*.tenet.safetensors`) carries a behavior change as
operations on a model's activations, applied at run time to an unchanged base.
The full specification is in [spec/tenet-format.md](../spec/tenet-format.md)
(version 0.1, draft, CC BY 4.0). This page is a short tour.

## Vocabulary

- **Steering file:** one `*.tenet.safetensors` artifact. It binds to one base model.
- **Profile:** a saved mix of steering files and strengths (JSON), served by name.
- **Concept:** a prompt pack with a positive and a negative side, used for
  [extraction](extraction.md#concepts).

## Container

A plain safetensors file. Its `__metadata__` holds the format name, spec
version, `behavior_digest` and a canonical JSON manifest. Pickle and zip
containers are refused, so a steering file is data only. Writers refuse a path
that does not end in `.tenet.safetensors`.

The manifest names the file and its licence, and lists:

- `binding`: the base model it was made for (architecture, family, dimensions,
  and weight, tokenizer and chat-template digests).
- `ops`: one or more operations, each at a site and set of layers, with a
  strength range, positions, a schedule and an optional gate.
- `gates`: input-dependent switches (a linear probe or a cosine test). Gates are
  always listed; `tenet file audit` shows each one and marks its firing rate as
  not measured until it is.
- `phases`: whether an op applies to the prompt, thinking, the answer or tool
  calls.
- `calibration`, `provenance` and `scorecard`: how the file was made and what
  was measured about it.

Unknown keys are refused unless they start with `x-`.

A file written by `tenet tune sweep` records which operating point was asked
for in `calibration["x-requested"]`: `{"point": "default" | "conservative" |
"max_safe", "target": <that point's target, or null for max_safe, which has
none>, "reached": true | false}`. `reached` is true exactly when the point was
applied, in which case `calibration["x-applied"]` (`point`, `strength`,
`previous_default`) is also present; when the target was not reached,
`x-applied` is absent and `strength.default` is unchanged. Like every `x-` key
and the whole calibration block, `x-requested` is outside `behavior_digest` and
inside `content_digest`. Files written before this field existed, and
calibrations written through the SDK without a requested point, do not have it:
read its absence as "not recorded".

For a prompt-conditioned file that writes at or before its gate's read site,
set the gate's optional `read` to `"unsteered_prompt"`, with
`latch: "after_prefill"` and a `prompt` or `prompt[-1]` reduction. The
Transformers runtime makes one prompt-only read with every stacked file
disabled, stops at the last required site, and latches the values before any
writes. Gates therefore see stock prompt activations, independent of every
file's strength and stack order. Generated tokens reuse the latch and the read
never populates the generation cache. Write composition keeps its usual order.

The field appears in `tenet file audit` and changes the behavior digest. Omitting
it preserves existing files and their digests. Python's `conditional_gate`
accepts `read="unsteered_prompt"`; the hold-gate helper accepts it to retain
full-stack writes, including embeddings. This runtime path requires eval mode
and standard text inputs; multimodal inputs and `inputs_embeds` are refused
with `unsupported_gate_read_inputs`. All export targets and vLLM currently
refuse it with `unsupported_gate_read`, including approximate exports.

## Operations

Five tensor kinds carry eight operation types: additive (`add`), directional
ablation and subspace projection (`ablate`, rank 1 or rank k), affine and
learned low-rank (`affine`), clamp (`clamp`), attention-head addition
(`head_add`), and conditional gates. `ablate` and `clamp` can read along one
direction and write along another.

A sixth kind, `writer_delta`, adds a low-rank weight delta at a dense
`attn_out` or `mlp_out` writer: `y + s ((x read.T) write + bias)`, where `x` is
the writer's original input. Tensors are `read` `[layers, rank, input_dim]`,
`write` `[layers, rank, d_model]` and `bias` `[layers, d_model]`; `input_dim` is
checked against the loaded writer. `tenet recover` emits it for checkpoint edits
that read information an output-only operation cannot see. It is a critical
kind: older readers refuse it, and files without it keep their digests.

At one site and layer, operations compose in a fixed order: writer deltas, then
projections, then affine, then the sum of additions. The reference math is in
`tenet/ops/`.

By default, a gate reads before every write it controls. A downstream read
raises `gate_after_op`. For an all-layer `diff_means` file that edits embeddings
at `resid_pre:0`, use `read: "unsteered_prompt"` as described above to gate
the full file with a contextual read.

Files made by `tenet recover` keep their reconstruction strength 1.0 as
`strength.default`. Calibration and `tenet tune sweep` refuse to change it
(`recovery_strength_protected`) unless `--allow-recovery-strength-change` is
given; budget breaches are still reported.

## Binding

A steering file only runs on the base it was made for. At load, Tenet checks
architecture, family, dimensions, tokenizer and chat-template digests, then the
weight digest under the file's derivative policy (`exact`, `listed` or
`fingerprint`). Quantized bases are checked with fingerprint probes. A mismatch
is refused (exit 4) unless explicitly forced.

A file may also name **companion adapters** in `binding.adapters`: LoRA files,
stored beside the steering file (for example `companion/adapter_model.safetensors`),
that are applied to the base before any op. Each is pinned by SHA-256, rank,
alpha, target modules and the base weight digest it was trained on, and
`tenet file audit` lists them. Each companion is capped at 256 MiB (`file_too_large`). A missing adapter (`adapter_missing`) or one whose
bytes changed (`adapter_digest_mismatch`) refuses the file; it never runs
without them. Keep the adapter next to the file when you copy or share it.

The Transformers backend applies a companion per request as a hook on each
target layer, adding `(alpha / rank) · B (A x)` to the layer output, so the
shared base weights are never edited and files with different companions can
run in one batch. Memory cost: each compiled stack holds its adapter in float32
on the model's device, `4 · rank · (in + out)` bytes per target module, plus a
transient `batch · tokens · rank` activation per target module during a forward
pass. Peak memory and latency on real bases are not yet measured. Exports and the vLLM plugin
refuse such files with `unsupported_companion_adapter`.

## Digests

- `behavior_digest`: the parts that determine behavior (binding digests,
  companion adapters, ops, gates, phases, conventions and their tensors). One
  behavior has one digest.
- `content_digest`: the whole file.
- `tensor_digest`: all tensors.

## Profiles

A **profile** is a JSON file (`"format": "tenet-profile"`) that names a mix of
steering files and strengths, pinning each file's `behavior_digest`. It is how a
mix is saved and served.

## Commands

```sh
tenet file validate FILE.tenet.safetensors   # structure, schema, tensors, digests
tenet file audit FILE.tenet.safetensors      # human-readable report, no model needed
tenet file digest FILE.tenet.safetensors     # the three digests
tenet profile validate PROFILE.json          # pinned digests, bindings, strength ranges
```

Exit codes: 0 valid, 3 invalid or unreadable, 2 usage error. Synthetic example
files bound to the tiny test model are in [examples/files/](../examples/files/).
Files are built in Python with `tenet.format.build` (`FileBuilder` and one
helper per operation type).
