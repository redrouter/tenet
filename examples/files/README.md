These are benign synthetic coordinate edits for `tenet.testing.tiny_loaded()`
(default Qwen3 fixture, seed 0). They have no measured behavioral effect or
calibration claim. The conditional example caps a coordinate when a linear
probe fires; its firing rate is **not measured**.

Regenerate from the repository root:

```sh
.venv/bin/python examples/files/generate.py
.venv/bin/python -m pytest tests/format/test_build.py -q
```

`binding.json` records computed weight, tokenizer and template digests from the
macOS ARM tiny-model snapshot used to create these examples. PyTorch seeded
initialization differs across CPU implementations, so ordinary regeneration
reuses that recorded identity without loading a model. To bind to the current
platform's tiny model and regenerate both files, run:

```sh
.venv/bin/python examples/files/generate.py --record-binding
```

This explicitly replaces the recorded snapshot binding and the example files. The local
source revision names its generation recipe; it is not a remote model revision.
Weight identity uses the named-tensor SHA-256 encoding in `tenet.format.digest`.
The regression test regenerates both files and the profile and compares bytes.

SDK entry points live in `tenet.format.build`: `FileBuilder`, `additive`,
`directional_ablation`, `subspace_projection`, `affine`, `learned_low_rank`,
`clamp`, `attention_head`, `conditional_gate`, and `Profile`. Tensor parameters
include their layer axis. Static relative additions require measured per-layer
residual norms supplied as `resid_norm_median`; these examples use absolute units.

A file names one concept; multiple operations may implement that concept.
A version 0.1 `tenet-profile` pins the behavior digest of each referenced file.
Use `Profile.from_files(name=..., files=[{"path": ...}], base_dir=...)` to record
current identities; validation refuses replaced files. A profile references separate files. Relative paths resolve beside the profile,
and profile strengths multiply operation defaults within their declared ranges.
The conflict policy is `warn` or `error`, for runtime stack admission.

```sh
tenet file validate examples/files/push.tenet.safetensors --json
tenet file audit examples/files/conditional-cap.tenet.safetensors --json
tenet file digest examples/files/push.tenet.safetensors --json
tenet profile validate examples/files/profile.json --json
```

These commands return 0 on success, 3 on invalid or unreadable input, and 2 on
usage errors. Audit verifies container integrity and reports binding declarations;
verifying a binding against a running model is separate. Learned LoReFT files
can be constructed without asserting runtime support for learned edits.
