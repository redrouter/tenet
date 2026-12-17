# The Tenet steering file format

**Version 0.1 (draft).** This version may change without notice. It will be frozen as version 1.0 at the first public release.

**License.** This specification is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0).

## Contents

1. Introduction
2. Container
3. Manifest encoding
4. Manifest fields
5. Tensors
6. Coordinates and sites
7. Operations
8. Positions, phases and roles
9. Strength
10. Gates
11. Composition
12. Base binding
13. Calibration, provenance and scorecard
14. Digests
15. Conformance
16. Quantization notes
17. Exports
18. Reserved
19. Worked example

Appendix A lists the error codes.

---

## 1. Introduction

A Tenet steering file (`*.tenet.safetensors`) carries one behavior change for one base language model. The change is a list of **operations** on the model's activations, applied at inference time. The base weights stay unchanged and can be shared by many files. A file holds:

- tensors: directions, subspace bases, coefficient tables and probe weights;
- a JSON **manifest** that says where each tensor acts, how strongly, on which tokens and under which conditions;
- a **binding** to the exact base model the tensors were derived from;
- optional provenance, calibration and evaluation records.

### 1.1 Terms

- **Reader:** software that parses and validates a file.
- **Writer:** software that produces a file.
- **Runtime:** software that applies one or more files to a model during inference.
- **Exporter:** software that converts a file into another format.
- **Op:** one operation in the manifest's `ops` list.
- **Gate:** a conditional switch that scales one or more ops by a value in [0, 1].
- **Site:** a named activation inside a decoder block (section 6).
- **Location:** a (layer, site) pair.
- **Stack:** an ordered list of files applied together in one request (section 11).

### 1.2 Requirement keywords

The key words MUST, MUST NOT, REQUIRED, SHOULD, SHOULD NOT and MAY are to be interpreted as described in RFC 2119 and RFC 8174 when, and only when, they appear in capitals.

### 1.3 Design rules

- **Fail closed.** Anything a reader or runtime does not understand is refused: an unknown field, op kind, site, unit, phase, marker, schedule or gate kind. Nothing degrades silently. The only declared downgrade is the phase fallback (section 8.5), and it must be reported.
- **One stored form.** The manifest is stored as canonical, normalized JSON, so equal manifests are equal bytes and digests are stable.
- **Content addressing.** A file's behavioral identity is its `behavior_digest` (section 14), which ignores names, notes, provenance and scores.

---

## 2. Container

Writers MUST refuse output paths that do not end in `.tenet.safetensors` (`bad_extension`).

A Tenet file is a valid [safetensors](https://github.com/huggingface/safetensors) file. Any safetensors reader can list and load its tensors. A Tenet reader applies the stricter rules below.

### 2.1 Byte layout

```
offset 0       8 bytes   N, unsigned 64-bit little-endian: header length in bytes
offset 8       N bytes   header: a UTF-8 JSON object
offset 8+N     rest      data section: raw tensor bytes
```

The header object maps each tensor name to `{"dtype", "shape", "data_offsets"}` and holds one extra key, `__metadata__`, a map from strings to strings. Offsets are relative to the start of the data section, as half-open byte ranges `[begin, end)`.

### 2.2 Reader rules for the container

A reader MUST refuse the file when any of the following holds:

1. The bytes are a pickle or a zip archive (the file starts with byte `0x80` or with `PK`, and byte 8 is not `{`). Readers MUST NOT unpickle anything. Code `pickle_refused`.
2. N exceeds the reader's header cap. Code `manifest_too_large`.
3. The file is shorter than 8 + N bytes, or the header is not a JSON object. Code `not_safetensors`.
4. The header contains a duplicate key at any depth, or the literals `NaN`, `Infinity` or `-Infinity`. Code `not_safetensors`.
5. A `__metadata__` value is not a string. Code `not_safetensors`.
6. A tensor entry has keys other than exactly `dtype`, `shape` and `data_offsets`. Code `not_safetensors`.
7. A dtype is not in the table in section 2.3. Code `unsupported_dtype`.
8. A shape is not a list of non-negative integers, the offsets are not two non-negative integers, or `end − begin` differs from the product of the shape times the dtype's size. Code `not_safetensors`.
9. The tensor byte ranges, sorted by start, overlap, leave a gap, or do not cover the data section exactly to its end. Code `not_safetensors`.

All multi-byte values are little-endian.

### 2.3 Dtypes

| Name | Meaning | Size (bytes) |
|---|---|---|
| `F32` | IEEE 754 binary32 | 4 |
| `F16` | IEEE 754 binary16 | 2 |
| `BF16` | bfloat16 | 2 |
| `I64` | signed 64-bit integer | 8 |
| `I32` | signed 32-bit integer | 4 |
| `U8` | unsigned 8-bit integer | 1 |

No other dtype is allowed. Section 5 restricts which dtypes each tensor role may use.

### 2.4 Metadata keys

`__metadata__` MUST hold exactly these four keys, plus any number of keys that start with `x-`:

| Key | Value |
|---|---|
| `format` | `"tenet"` |
| `spec_version` | `"0.1"` |
| `behavior_digest` | a copy of `digests.behavior_digest` from the manifest |
| `tenet` | the manifest: canonical, normalized JSON text (section 3) |

`format` and `spec_version` let tools identify the file without parsing the manifest. A reader MUST refuse:

- with `bad_format`, if `format` is not `"tenet"`;
- with `unsupported_version`, if `spec_version` is not a version the reader supports. A 0.1 reader supports exactly `"0.1"`;
- with `unknown_field`, if any other key does not start with `x-`.

A file can break more than one of these rules; this specification does not fix which code a reader reports first.

The manifest's own `format` and `spec_version` MUST equal the metadata values, and the metadata `behavior_digest` MUST equal the manifest's `digests.behavior_digest`. Otherwise the code is `metadata_mismatch`. A reader MUST check the metadata `behavior_digest`, both its presence and its value, even when it skips digest recomputation (section 14.3).

### 2.5 Size limits

A reader MUST bound the bytes it reads and parses. The reference limits are:

- the manifest text: at most 1 MiB (1,048,576 bytes) of UTF-8;
- the whole file: at most 256 MiB (268,435,456 bytes);
- the safetensors header: at most twice the manifest limit plus 1 MiB.

A reader MAY let its operator raise these limits. A writer MUST NOT produce a file that exceeds the reference limits. Codes `manifest_too_large` and `file_too_large`.

### 2.6 Writer rules for the container

A conforming writer produces identical bytes for identical inputs:

1. Tensors are laid out in the data section in ascending byte order of their names, with no gaps.
2. The header, including `__metadata__`, is serialized as RFC 8785 canonical JSON (section 3.1).
3. The header is padded with ASCII spaces (`0x20`) to a multiple of 8 bytes. N includes the padding.
4. The writer recomputes every digest (section 14). Any digests it was given are ignored.
5. The writer validates the result with the reader rules before writing it.
6. The file is written atomically: to a temporary name, then renamed into place.

Readers MUST NOT require rules 1 to 3; any valid safetensors layout is accepted.

---

## 3. Manifest encoding

### 3.1 Canonical JSON

The manifest is a JSON object stored as RFC 8785 (JSON Canonicalization Scheme) text:

- Object keys are sorted by their UTF-16 code units.
- There is no insignificant whitespace.
- Strings use the shortest escapes: `\b \t \n \f \r \" \\` by name, other control characters as lowercase `\u00xx`, and everything else as literal UTF-8.
- Numbers are serialized as ECMAScript `Number.prototype.toString` does. `1.0` is written `1`; `1e21` is written `1e+21`; `0.000001` is written `0.000001`; `1e-7` is written `1e-7`.
- Integers MUST be exactly representable as an IEEE 754 double (magnitude at most 2^53).
- NaN, infinities and lone UTF-16 surrogates are not representable and are refused (code `not_canonicalizable` at write time).

A reader MUST refuse a manifest that is not valid JSON, holds duplicate keys, or is not a JSON object (`bad_manifest_json`). It MUST refuse a manifest whose stored text differs from its canonical form (`manifest_not_canonical`).

### 3.2 Normalized form

The stored manifest is also **normalized**:

- every field that has a default (section 4) is written out with its value;
- every optional field without a default that is absent is omitted;
- no field holds `null`, except inside `x-` extensions, which are stored exactly as given.

A reader MUST parse the manifest, fill defaults, drop absent optionals, re-canonicalize, and compare the result with the stored text. A difference is refused with `manifest_not_normalized`. So every manifest has one stored form, and one behavior digest.

### 3.3 Strict typing

- Fields are strictly typed. A string is never coerced to a number, nor a number to a boolean. An integer MAY appear where a number is expected.
- Every object in the manifest, at any depth, refuses keys that the specification does not define (`unknown_field`). The exceptions are keys starting with `x-`, which are **extensions**. Extensions are preserved on read and on rewrite. They are excluded from the behavior digest (section 14), so they MUST NOT change behavior.
- `map` fields whose keys are enumerated (for example `phases.markers`) refuse unknown keys with a field-specific code such as `unknown_marker`.

### 3.4 Identifiers

Op ids and gate ids match `^[a-z0-9][a-z0-9_-]{0,63}$`. Op ids MUST be unique among ops, and gate ids among gates (`duplicate_id`).

---

## 4. Manifest fields

The tables give each field's type, whether it is required, and its default. A default is filled in by normalization (section 3.2). "Optional" without a default means the field is omitted when absent.

### 4.1 Top level

| Field | Type | Required / default | Meaning |
|---|---|---|---|
| `format` | `"tenet"` | default `"tenet"` | Format name. |
| `spec_version` | `"0.1"` | default `"0.1"` | Specification version. |
| `name` | string | required | Human-readable name. |
| `file_version` | string | optional | The producer's version label for this file. |
| `license` | string | optional | SPDX license expression for the file. Files meant for publication SHOULD carry one. |
| `description` | string | optional | Free text. |
| `binding` | object | required | The base model (section 12). |
| `conventions` | object | default (4.2) | Coordinate conventions. |
| `phases` | object | optional | Phase markers and policy (4.3). Required when any op selects a non-prompt phase or schedules over phase tokens. |
| `gates` | list of gate | default `[]` | Conditional gates (section 10). |
| `ops` | list of op | required, at least one | Operations (sections 4.4 and 7). |
| `calibration` | object | optional | Strength-response curves (section 13.1). |
| `provenance` | object | optional | How the file was made (section 13.2). |
| `scorecard` | object | optional | Evaluation records (section 13.3). |
| `digests` | object | written by the writer | Content digests (section 14). |
| `signatures` | list | default `[]` | MUST be empty in 0.1 (`signatures_unsupported`); see section 18. |

### 4.2 `conventions`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `layer_index` | `"zero_based_block"` | `"zero_based_block"` | Layer numbers are 0-based decoder-block indices (section 6). |
| `compute_dtype` | `"f32"` | `"f32"` | All op arithmetic is done in binary32 (section 7.1). |
| `apply_to_draft` | boolean | `false` | Whether ops also apply to a speculative-decoding draft model. A runtime that cannot honor `true` MUST refuse the file. |

### 4.3 `phases`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `markers` | map from marker name to non-negative integer | required | Token ids of the bound tokenizer that delimit phases. Names: `think_open`, `think_close`, `tool_open`, `tool_close`, `turn_open`, `turn_close`. |
| `roles` | `"template_spans"` | optional | Role spans are computed from the bound chat template. Required for ops that select roles. |
| `fallback` | `"refuse"` or `"generated"` | `"refuse"` | What a runtime without a phase tracker does (section 8.5). |

### 4.4 Op

| Field | Type | Required / default | Meaning |
|---|---|---|---|
| `id` | identifier | required | Unique among ops. |
| `kind` | `add`, `ablate`, `affine`, `clamp`, `head_add` | required | Operation kind (section 7). |
| `site` | `resid_pre`, `resid_post`, `attn_out`, `mlp_out`, `attn_heads` | required | Where it acts (section 6). |
| `layers` | list of non-negative integers | required, at least one | Strictly increasing block indices, each `< binding.dims.n_layers`. |
| `rank` | positive integer | required for `ablate`, `affine`, `clamp`; forbidden otherwise | k, the number of directions. |
| `tensors` | map from role to tensor name | required | Exactly the required roles plus any optional ones (section 5.2). Each name MUST be `op.<id>.<role>`. |
| `strength` | object | default (4.5) | Strength unit, default and bounds (section 9). |
| `apply` | object | default (4.6) | Token selection (section 8). |
| `schedule` | object | default `{"type": "constant"}` | Strength over time (section 9.3). |
| `gate` | `{"id": <gate id>, "invert": boolean}` | optional; `invert` defaults to `false` | The gate that scales this op. |
| `critical` | boolean | `true` | See section 18; in 0.1 every op is applied regardless. |
| `learned` | boolean | `false` | Marks an `affine` op whose parameters were trained rather than derived in closed form. Only `affine` ops may set it (`learned_only_affine`). |
| `orthonormal` | boolean | filled for `ablate`, `affine`, `clamp`; forbidden for `add` and `head_add` | Whether `basis` has orthonormal rows. For `ablate` and `clamp` it MUST be `false` exactly when a `write` tensor is given; when absent it is filled that way. For `affine` it MUST be `true`. Code `orthonormal_flag_mismatch`. |
| `notes` | string | optional | Free text, excluded from the behavior digest. |

### 4.5 `strength`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `unit` | `alpha`, `abs`, `resid_norm_rel_static`, `resid_norm_rel_live` | per kind: `resid_norm_rel_static` for `add`, `abs` for `head_add`, `alpha` otherwise | How the strength scales the op (section 9.1). |
| `default` | number | `1` | The calibrated default strength. |
| `min` | number | optional | Lowest strength a runtime applies without a force flag. Absent means equal to `default`. |
| `max` | number | optional | Highest such strength. Absent means equal to `default`. |

`min ≤ default ≤ max` MUST hold, with absent bounds read as `default` (`strength_out_of_bounds`).

### 4.6 `apply`

| Field | Type | Default | Meaning |
|---|---|---|---|
| `positions` | selector string | `"all"` | Token positions (section 8.1). |
| `phases` | list of `prompt`, `thinking`, `answer`, `tool_call` | optional | Phases to act in. Absent means every phase. |
| `roles` | list of `system`, `user`, `assistant`, `tool` | optional | Chat roles to act in. Absent means every role. |
| `include_history` | boolean | `false` | Whether earlier turns re-encoded in the prompt are phase-tracked (section 8.4). |

### 4.7 Gate

| Field | Type | Required / default | Meaning |
|---|---|---|---|
| `id` | identifier | required | Unique among gates. |
| `kind` | `linear_probe` or `cast_cosine` | required | Scoring function. |
| `site` | site name | required | Where the gate reads. `resid_pre` only at layer 0. |
| `layer` | non-negative integer | required | `< binding.dims.n_layers`. |
| `w` | tensor name | required | MUST be `gate.<id>.w`. |
| `bias` | number | `0` | Added to `linear_probe` scores. |
| `reduce` | `{"over": "prompt" \| "prompt[-1]" \| "running", "fn": "mean" \| "last" \| "max"}` | required | How per-token values are pooled. |
| `fn` | `{"type": "step" \| "sigmoid", "threshold": number, "sharpness": number}` | required; `threshold` defaults to `0` | Score to gate value. `sharpness` is required and `> 0` for `sigmoid` and forbidden for `step` (`bad_gate_fn`). |
| `latch` | `after_prefill` or `per_token` | required | When the value is fixed. |
| `read` | `"unsteered_prompt"` | optional, no default | Read the prompt without any stack writes (section 10.6). Omitted preserves the original site-read semantics. |
| `critical` | `true` | `true` | Gates are always critical; `false` is refused. |
| `calibrated_with` | list of strings | `[]` | The behavior digests of other files present when the threshold was chosen. Empty means the gate was calibrated alone. |

### 4.8 Cross-field rules

A reader MUST refuse a manifest that breaks any of these rules:

| Rule | Code |
|---|---|
| Op layers strictly increase. | `layers_not_increasing` |
| Every op layer and gate layer is `< binding.dims.n_layers`. | `layer_out_of_range` |
| `head_add` uses site `attn_heads`, and no other kind does. | `site_not_allowed` |
| `resid_pre` is used only at layer 0, by ops and by gates. Use `resid_post` of layer L−1 instead. | `site_not_allowed` |
| The op's tensor roles are exactly the required roles plus optional ones for its kind. | `bad_tensor_roles` |
| Tensor names are `op.<id>.<role>` and `gate.<id>.w`. | `bad_tensor_name` |
| `rank` is present exactly for `ablate`, `affine`, `clamp`. | `bad_rank` |
| The unit is allowed for the kind (section 9.1). | `unit_not_allowed` |
| `positions` matches the selector pattern of section 8.1. | `bad_position_selector` |
| An op's `gate.id` names a gate in `gates`. | `unknown_gate_ref` |
| An op that selects `thinking`, `answer` or `tool_call`, or schedules `over: "phase_token_index"`, requires `phases`. | `phase_tracker_required` |
| An op that selects `thinking` requires markers `think_open` and `think_close`; `tool_call` requires `tool_open` and `tool_close`; `answer` requires `turn_open` and `turn_close`. | `phase_marker_missing` |
| An op that selects `roles` requires `binding.chat_template_digest` ... | `roles_need_chat_template` |
| ... and `phases.roles: "template_spans"`. | `roles_need_template_spans` |
| `binding.derivatives.listed` is present and non-empty exactly when `policy` is `"listed"`. | `bad_derivatives` |
| Each `binding.adapters` entry has `base_weights_digest` equal to `binding.weights_digest`. | `adapter_base_mismatch` |
| Adapter ids and paths are unique; an adapter names each target module once. | `duplicate_id`, `bad_adapter_targets` |
| Calibration curves and cliffs that name an `op` name an existing op. | `unknown_op_ref` |
| Schedules are well formed (section 9.3). | `bad_schedule` |

Phase marker ids MUST be distinct; a runtime refuses duplicates when it builds the tracker.

---

## 5. Tensors

### 5.1 Names

Every tensor name starts with one of four prefixes (`unknown_tensor` otherwise):

| Prefix | Contents | In the behavior digest |
|---|---|---|
| `op.<op id>.<role>` | Op parameters. Every one MUST be named by an op (`unreferenced_tensor`). | yes |
| `gate.<gate id>.w` | Gate weights. Every one MUST be named by a gate (`unreferenced_tensor`). | yes |
| `info.<name>` | Diagnostics. They never change the computation, with one exception: `info.resid_norm_median`. | only `info.resid_norm_median` |
| `fp.<name>` | Functional-fingerprint data (reserved, section 18). | no |

Every tensor the manifest names MUST be present (`missing_tensor`).

### 5.2 Roles, dtypes and shapes

Notation: `n_L` is the length of the op's `layers`; `k` is its `rank`; `d` is `binding.dims.d_model`; `H` is `binding.dims.n_heads` (query heads); `D_h` is `binding.dims.head_dim`; `n_layers` is `binding.dims.n_layers`.

| Kind | Role | Required | Dtype | Shape | Constraint |
|---|---|---|---|---|---|
| `add` | `vector` | yes | `F32` or `BF16` | `[n_L, d]` | finite |
| `ablate` | `basis` | yes | `F32` | `[n_L, k, d]` | finite; orthonormal rows unless `write` is given |
| `ablate` | `alpha` | yes | `F32` | `[n_L, k]` | finite |
| `ablate` | `ref_mean` | no | `F32` | `[n_L, d]` | finite |
| `ablate` | `write` | no | `F32` | `[n_L, k, d]` | finite |
| `affine` | `basis` | yes | `F32` | `[n_L, k, d]` | finite; orthonormal rows |
| `affine` | `A` | yes | `F32` | `[n_L, k, d]` | finite |
| `affine` | `c` | yes | `F32` | `[n_L, k]` | finite |
| `clamp` | `basis` | yes | `F32` | `[n_L, k, d]` | finite; orthonormal rows unless `write` is given |
| `clamp` | `lo` | yes | `F32` | `[n_L, k]` | no NaN; `−∞` allowed |
| `clamp` | `hi` | yes | `F32` | `[n_L, k]` | no NaN; `+∞` allowed; `lo ≤ hi` elementwise |
| `clamp` | `ref_mean` | no | `F32` | `[n_L, d]` | finite |
| `clamp` | `write` | no | `F32` | `[n_L, k, d]` | finite |
| `head_add` | `vector` | yes | `F32` | `[n_L, H, D_h]` | finite |
| `head_add` | `head_mask` | yes | `U8` | `[n_L, H]` | values 0 or 1 |
| gate | `w` | yes | `F32` | `[d]`, or `[H·D_h]` when the gate site is `attn_heads` | finite |
| — | `info.resid_norm_median` | when any `add` op uses `resid_norm_rel_static` | `F32` | `[n_layers]` | finite and `> 0` |

- **Layer axis.** Every op tensor is stacked along a leading layer axis: index `j` holds the parameters for block `layers[j]`. `info.resid_norm_median` is indexed by absolute block number.
- **Orthonormality.** When `orthonormal` is `true`, every layer slice `U` of `basis` MUST satisfy `max |U Uᵀ − I| ≤ 1e-4`, computed in binary64 (`not_orthonormal`). The reference planner uses the same binary64 maximum absolute error bound for `ablate` and `clamp` bases without `write`. A reader MUST NOT re-orthogonalize a basis: the stored values are the values used.
- **Finiteness.** A NaN or infinity in an `op.*` or `gate.*` tensor, or in `info.resid_norm_median`, is an error (`non_finite`), except for the clamp bounds above. In other `info.*` and `fp.*` tensors it is a warning.
- Other codes: `bad_dtype`, `bad_shape`, `bad_head_mask`, `clamp_bounds_inverted`, `bad_resid_norm`.

`info.*` and `fp.*` tensors may use any dtype in section 2.3 and any shape.

---

## 6. Coordinates and sites

`layer` is the 0-based index of a decoder block as executed by the model's forward pass. Let `h_L^in` be the residual stream entering block L and `h_L` the residual stream leaving it.

| Site | Activation | Shape per position |
|---|---|---|
| `resid_pre:L` | `h_L^in`. `resid_pre:0` is the embedding output, including any merged non-text features. For L ≥ 1 it equals `resid_post:L−1`, so files use it only at layer 0. | `[d]` |
| `resid_post:L` | `h_L`, the block's output after all its writes are added. | `[d]` |
| `attn_out:L` | The token mixer's output (softmax attention or, in hybrid models, its linear-attention counterpart) before it is added to the residual. | `[d]` |
| `mlp_out:L` | The MLP's output before it is added to the residual. | `[d]` |
| `attn_heads:L` | The concatenated per-query-head attention outputs entering the output projection, viewed as `[H, D_h]`; head `i` is the slice `[i·D_h, (i+1)·D_h)`. Exists only in blocks with softmax attention. | `[H·D_h]` |

- **Norm placement.** For architectures with a normalization after the writer (sandwich norm), `attn_out` and `mlp_out` are the tensors actually added to the residual, after that norm. For plain pre-norm stacks, `resid_post:L − resid_pre:L = attn_out:L + mlp_out:L`.
- **Modification.** An op at a site replaces the activation at that site. Everything downstream sees the modified value.
- **Missing sites.** A runtime MUST refuse a file that names a site the bound model does not have at that layer, for example `attn_heads` in a block without softmax attention.
- **Execution order within a block:** `resid_pre`, `attn_heads`, `attn_out`, `mlp_out`, `resid_post`. Locations are ordered by layer, then by this site order.
- **Draft models.** Ops apply only to the bound model, unless `conventions.apply_to_draft` is `true`.

---

## 7. Operations

### 7.1 Common rules

Each op acts on one activation `h` per selected token position, at each of its layers. Notation for one layer slice:

- `U ∈ ℝ^{k×d}`: `basis`, the **read** basis.
- `W ∈ ℝ^{k×d}`: `write` if given, else `U`. The **write** basis.
- `μ ∈ ℝ^d`: `ref_mean` if given, else 0.
- `α ∈ ℝ^k`: `alpha`.
- `s`: the effective strength at this position (section 9).
- `g ∈ [0, 1]`: the gate value at this position (section 10), or 1 if the op has no gate.
- `m ∈ {0, 1}`: 1 if the position is selected (section 8), else 0.

Every op computes a correction `Δ(h)` and writes

```
h ← h + m · g · s · Δ(h)
```

- **Numerics.** The arithmetic is done in binary32, whatever the activation dtype, and the result is cast back to the activation dtype. Parameters stored as `BF16` are widened to binary32 first.
- **No in-place effects.** Unselected positions are unchanged bit for bit.

### 7.2 The five op kinds

1. **`add`**, at `resid_pre`, `resid_post`, `attn_out` or `mlp_out`:
   `Δ(h) = v'`, where `v'` is the stored `vector` row in the unit's scale (section 9.1).
2. **`ablate`**, at a residual-width site:
   `z = U (h − μ)`, then `Δ(h) = −Wᵀ (α ⊙ z)`.
   With `W = U`, `μ = 0` and `α = 1`, at `s = 1`, this removes the component of `h` in the span of `U` exactly. `μ` shifts only the measured coordinates; the mean itself is never added back.
3. **`affine`**, at a residual-width site:
   `Δ(h) = Uᵀ (A h + c − U h)`.
   At `s = 1` this replaces the coordinates `U h` with `A h + c`, leaving the orthogonal complement unchanged. `U` MUST have orthonormal rows.
4. **`clamp`**, at a residual-width site:
   `z = U (h − μ)`, `z' = min(max(z, lo), hi)` elementwise, then `Δ(h) = Wᵀ (z' − z)`.
   An infinite bound leaves that side open. With `lo = −∞` this is a one-sided cap.
5. **`head_add`**, at `attn_heads` only:
   with the activation viewed as `o ∈ ℝ^{H×D_h}`, `Δ(o)_i = head_mask_i · v_i` for each head `i`.

### 7.3 Separate read and write bases

`ablate` and `clamp` MAY carry a `write` tensor. Then `basis` is a read basis that measures coordinates, `write` is the basis along which the correction is written, and neither needs orthonormal rows (`orthonormal` MUST be `false`). This expresses, for example, a one-sided clamp that reads one direction and corrects along another. Without `write`, the op reads and writes along the same orthonormal basis.

`affine` has no `write` or `ref_mean` roles in 0.1.

### 7.4 The eight operation types

Tenet's eight user-facing operation types map onto the five kinds plus gates:

| Operation type | Encoding |
|---|---|
| Additive (activation addition) | `add`, unit `abs` or a residual-norm-relative unit. |
| Directional ablation | `ablate` with `rank: 1`, `alpha = 1`. Mean-referenced ablation adds `ref_mean`. |
| Multi-direction subspace projection | `ablate` with `rank: k`; `alpha` gives each direction its own coefficient per layer. |
| Affine (set-to-target) | `affine`. For example, rank 1 with `A = 0` and `c = t` sets the coordinate along `u` to `t`. Ablation is the special case `A = diag(1 − α) U`, `c = 0`; mean-referenced ablation is `A = diag(1 − α) U`, `c = diag(α) U μ`. |
| Conditional gate | A `gate` (section 10) referenced by any op's `gate` field. |
| Learned low-rank intervention | `affine` with `learned: true`: `h + Rᵀ(W h + b − R h)` with `basis = R`, `A = W`, `c = b`. |
| Attention-head level | `head_add`. |
| Clamp | `clamp`, optionally with separate read and write bases. |

---

## 8. Positions, phases and roles

An op's mask `m` is the logical AND of three masks: its position selector, its phase set and its role set. Positions are logical: they count tokens of one sequence, excluding padding. Padding positions are never selected.

### 8.1 Position selectors

Let `P` be the prompt length and `T` the total length (prompt plus generated tokens so far). The prompt region is `[0, P)`; the generated region is `[P, T)`.

| Selector | Selects |
|---|---|
| `all` | every position |
| `sampled` | `[max(0, P − 1), T)`: the last prompt position and every generated position, that is, the positions whose outputs are sampled |
| `prompt[*]`, `generated[*]` | the whole region |
| `prompt[i]`, `generated[i]` | one position, indexed within the region; negative `i` counts from the region's end |
| `prompt[a:b]`, `generated[a:b]` | a half-open slice within the region, with Python slice semantics; either bound may be omitted or negative |
| `prompt[-1]+n` | the single absolute position `P − 1 + n`, for `n ≥ 0`, if `P > 0` and the position is `< T` |

- Indices and slices outside the region select nothing.
- There is no whitespace, and slice steps are not allowed.
- **Validation gap.** The manifest validator accepts the pattern `^(all|sampled|(prompt|generated)\[(\*|-?\d+|-?\d*:-?\d*)\](\+\d+)?)$`, which is wider than the table. A runtime MUST refuse a selector the table does not define (code `invalid_selector`), for example `generated[2]+1`. Writers MUST use only the forms in the table.

### 8.2 Phases

Every position has one phase: `prompt`, `thinking`, `answer` or `tool_call`. A **phase tracker** assigns them, one tracker per sequence, driven by the token ids in `phases.markers`:

| Token | Phase from this token on (inclusive) |
|---|---|
| `think_open` | `thinking` |
| `tool_open` | `tool_call` |
| `think_close`, `tool_close`, `turn_open`, `turn_close` | `answer` |

- The marker token itself belongs to the phase it switches to. An opening marker belongs to the phase it opens. A closing marker belongs to `answer`, because its output predicts the first token after the block.
- The tracker consumes the prompt tokens too, so a prompt that ends inside an open thinking block starts generation in `thinking`.
- Generated tokens default to `answer`. If the tracker is still in `prompt` state when generation starts, it moves to `answer`.
- With `include_history: false`, every prompt position has phase `prompt`, whatever markers it contains.

### 8.3 Roles

Roles are `system`, `user`, `assistant` and `tool`. A runtime computes **role spans**, half-open position ranges labelled with a role, from the bound chat template when it tokenizes the conversation. Generated tokens belong to the assistant turn being written; a runtime MUST cover them with an `assistant` span.

- An op that sets `apply.roles` requires `binding.chat_template_digest` and `phases.roles: "template_spans"` (section 4.8).
- A runtime that cannot compute role spans MUST refuse such an op. Role spans are never guessed, and the phase fallback does not cover them.

### 8.4 History

`include_history: true` makes the tracker phase-track earlier turns that are re-encoded in the prompt. It requires role spans; without them the runtime refuses with `phase_role_spans_required`. In the prompt:

- positions in an `assistant` span start in `answer`, and other positions in `prompt`;
- the state resets to that baseline at position 0, wherever assistant membership changes (a position is in an `assistant` span and the one before it is not, or the reverse), and at every `turn_open` or `turn_close` token. Two adjacent non-assistant spans do not reset;
- `think_*` and `tool_*` markers switch phase as in section 8.2.

With `include_history: false`, phase selection reaches only tokens generated in the current request.

### 8.5 Fallback

A runtime without a phase tracker follows `phases.fallback`:

- **`refuse`** (the default): refuse every op that selects a phase other than `prompt`. Code `phase_tracker_required`.
- **`generated`**: treat `thinking`, `answer` and `tool_call` together as `generated[*]`. The phase mask selects the prompt region if `prompt` is in the op's phases, and the whole generated region if any other phase is. The runtime MUST report the downgrade with the response.

An op whose only phase is `prompt` never needs a tracker.

---

## 9. Strength

### 9.1 Units

| Unit | Kinds | Meaning of the `add` vector `v'` or of `s` |
|---|---|---|
| `alpha` | `ablate`, `affine`, `clamp` (only unit) | Dimensionless. At `s = 1` the op applies its correction exactly once: full removal, full replacement, full clamp. |
| `abs` | `add`, `head_add` (only unit) | `v' = v`, the stored vector as is. |
| `resid_norm_rel_static` | `add` (default) | `v' = r_L · v / max(‖v‖, 1e-6)`, where `r_L = info.resid_norm_median[L]` is a typical residual norm at block L, recorded by the writer. `s` is then a fraction of that norm. |
| `resid_norm_rel_live` | `add` | `v' = ‖h‖ · v / max(‖v‖, 1e-6)`, with `‖h‖` the activation's own norm at this position. |

Under the relative units every layer row of `vector` MUST have a non-zero norm. Writers MUST NOT store a zero row for these units. The reader refuses a zero row with `zero_relative_vector`; the `1e-6` floor only guards against division by zero.

### 9.2 Effective strength and bounds

A request MAY pass a multiplier `q` for each op or file (default 1). The runtime computes the static strength:

```
σ = clamp(q · strength.default, strength.min, strength.max)
```

with absent bounds read as `default`. So a file without bounds has a fixed strength. Then, at a position with schedule coordinate `t`:

```
s = σ · schedule(t)
```

- **Clamping is reported.** When clamping changes the value, the runtime MUST report it with the response.
- **Forcing.** An operator MAY force a value outside the bounds. A forced value MUST also be reported.
- **Finite input.** A non-finite multiplier is refused. In tensor form, NaN maps to `min` and is reported as clamped.
- **Negative strengths** are valid where the bounds allow them; for `add` they push in the opposite direction.

### 9.3 Schedules

`schedule(t)` is evaluated in binary32. `t` is a step index chosen by `over`:

- `"generated"` (default): the 0-based index of the position within the generated region;
- `"phase_token_index"`: the 0-based index of the position within its current phase run. This requires `phases`.

Windows use the half-open interval `[start, end)`; piecewise-linear endpoints are held outside the knots. Prompt positions use `t = 0`. A runtime MUST replace a negative step by `0` before it evaluates every schedule.

| `type` | Fields | Value |
|---|---|---|
| `constant` | none | 1 |
| `window` | `start` (integer ≥ 0, required), `end` (integer ≥ `start`, optional), `over` | 1 if `start ≤ t < end`, else 0. An absent `end` means no upper limit. |
| `piecewise_linear` | `knots` (list of `[t, value]` pairs, strictly increasing `t`, at least one), `over` | Linear interpolation between knots; before the first knot and after the last, the nearest knot's value. A single knot defines a constant schedule. |
| `exp_decay` | `half_life` (> 0, required), `floor` (in [0, 1], default 0), `over` | `max(floor, 2^(−t / half_life))`. |

Code `bad_schedule` for an inverted window or non-increasing knots, and `unknown_schedule` for an unknown type. Runtimes SHOULD compute schedule values on the host per decoding step and pass per-row scalars to the device, so compiled graphs do not depend on the step.

---

## 10. Gates

A gate turns a probe on the model's own activations into a value `g ∈ [0, 1]` that scales every op that references it. Gates make behavior depend on the input, so they are always `critical`, and tools MUST list them wherever they show a file's ops.

### 10.1 Score

The gate reads its site at its layer. Unless `read: "unsteered_prompt"` is declared (section 10.6), that activation already includes the effects of every op at an earlier location in the same stack, and none of the ops at the gate's own location: a gate reads its site before any op at that location is applied. With `w` the gate tensor:

- **`linear_probe`:** each position is scored first, `score_t = w · h_t + bias`, and the scores are then pooled with `reduce.fn` (section 10.2). Pooling the activations first gives the same value for `mean`, `last` and `prompt[-1]`, but not for `max`: the maximum of the scores is not the score of the componentwise maximum.
- **`cast_cosine`:** the activations are first pooled (section 10.2; `max` pools each component). Then, with `c = w` and `P = c cᵀ / (cᵀ c)`, `score = cos(h̄, tanh(P h̄))`. `bias` is not used; writers SHOULD leave it at 0. `c` MUST have a finite, non-zero norm.

### 10.2 Reduction

| `reduce.over` | Pools |
|---|---|
| `prompt` | every prompt position, by `fn`: `mean`, `last` or `max` |
| `prompt[-1]` | the last prompt position only (`fn` is ignored) |
| `running` | at each position, the inclusive prefix from position 0, by `fn` |

A prompt reduction over an empty prompt is an error. A `running` reduction requires `latch: "per_token"`.

### 10.3 Value

- **`step`:** `g = 1` if `score ≥ threshold`, else 0.
- **`sigmoid`:** `g = 1 / (1 + exp(−sharpness · (score − threshold)))`.

If the op's reference sets `invert: true`, the op uses `1 − g`.

### 10.4 Latching and state

- **`after_prefill`:** the value is computed once, from the prompt, during the first forward pass of the request. It is then held for every position of that request, prompt positions included. A runtime MUST refuse to use the gate before that pass (`gate_prefill_required`) and to compute it twice in one request (`gate_already_latched`).
- **`per_token`:** the value is computed at every position from that position's reduced score.

Gate state is per request and per sequence. It is never shared between requests or batch rows. An op's gate value at a position MUST be available before the op executes there. A runtime that cannot guarantee this, for example because a gate's location is not before every location of the ops it controls, MUST refuse the file.

### 10.5 Audit

A tool that reports on a file SHOULD report each gate's firing rate on benign text, on random text, and on the content the gate is meant to detect.

### 10.6 Unsteered prompt reads

`read: "unsteered_prompt"` defines the gate on the unsteered activations of the
current request's prompt at the declared site, layer and reduction positions.
The read MUST precede every write from every file in the stack. It sees neither
its own file's writes nor any other file's writes, regardless of stack order or
strength. Write composition still follows section 11.

This form requires `latch: "after_prefill"` and `reduce.over` of `prompt` or
`prompt[-1]`; other combinations are refused with `bad_gate_read`. It can
control writes anywhere, including embeddings or the read site itself. Its
latched value applies to prompt and generated positions, subject to each op's
mask and schedule. Padding and generated tokens MUST NOT enter the reduction.

A runtime MAY share one prompt-only pre-read among all such gates, with all
stack writes disabled and the same prompt positions as the application pass.
It MUST keep that read isolated from the application KV/recurrent cache and
reuse the latch during incremental decoding; it MUST NOT perform a second full
forward pass per generated token. The Transformers implementation includes only
rows whose stacks request an unsteered prompt read, preserves their original
positions and stops the pre-read after the last required site. It requires
eval mode and standard text inputs. Unsupported inputs, including multimodal
payloads and `inputs_embeds`, raise `unsupported_gate_read_inputs`. A missing
read site raises `gate_read_unavailable`.

This is an optional, critical behavior field within the 0.1 draft, covered by
`behavior_digest` and `content_digest`. Absence MUST remain omitted during
normalization, preserving existing file bytes and digests. Older readers refuse
the unknown field. Audit tools MUST disclose it, including on unused gates.
Every exporter and backend MUST implement these semantics or refuse explicitly;
`allow_approx` MUST NOT authorize removing any gate. The current export targets
and vLLM refuse this form with `unsupported_gate_read`.

---

## 11. Composition

### 11.1 Stacks

A request applies a **stack**: an ordered list of files, each with a multiplier. A single file is a stack of one. Within a stack, ops are ordered by stack position, then by their index in the file's `ops` list.

### 11.2 Binding across a stack

Before applying a stack, a runtime MUST check that:

- every file accepts the runtime model's weights under its own derivative policy (section 12.3): its `binding.weights_digest` equals the runtime digest, or, for policy `listed`, the runtime digest appears in that file's own `binding.derivatives.listed`. Derivative relations come only from each file's own `binding.derivatives`; a runtime MUST NOT accept a file through relations declared elsewhere, by other files or by the runtime. A file with policy `exact` (or `fingerprint`, which 0.1 runtimes treat as `exact`) requires digest equality; and
- all files share one `tokenizer_digest`.

Otherwise it refuses the whole stack (`STACK_BINDING_MISMATCH`).

### 11.3 Execution order

Ops run location by location, in the order of section 6. At one location the result is defined by this plan, applied in sequence:

1. **Merged full removals.** Take every `ablate` op with effective static strength exactly 1, constant schedule, no `write`, no `ref_mean` and every `alpha` equal to 1. Group them by identical selection and identical gate. Each group becomes one ablation whose basis is an orthonormal basis of the span of all the group's rows: linearly dependent rows are dropped, then QR. Rows are concatenated in a canonical order (by file, then op id), so the result does not depend on stack order.
2. **Other projections.** The remaining `ablate` and `clamp` ops, in stack order.
3. **Affine maps.** `affine` ops, in stack order.
4. **Live-relative additions.** `add` ops with unit `resid_norm_rel_live`, in stack order. Their size depends on the activation at execution time.
5. **Additive sums.** All other `add` ops, grouped by unit, selection, schedule and gate, and all `head_add` ops, grouped likewise. Each group is pre-summed into one vector.
   - `abs`: the sum of `s_i · v_i`.
   - `resid_norm_rel_static`: the sum of `s_i · v̂_i`, multiplied once by `r_L` at execution.
   - `head_add`: masked vectors are summed, and the masks are combined by OR.

Merging ablations by summing their directions is never correct and is not allowed. A runtime MAY execute ops in a different order, or fuse them, only where the result provably equals the plan. The following pairs commute:

- `add` with `add`;
- two `ablate`/`clamp` ops with `‖U_i U_jᵀ‖₂ ≤ 1e-6`;
- an `add` with an `ablate`/`clamp` op when `‖U v‖ ≤ 1e-6 ‖v‖`.

`affine` reads the whole of `h` through `A h`, so it is never assumed to commute with another op.

An op with a separate `write` basis is never assumed to commute.

### 11.4 Conflict checks

Before applying a stack, a runtime MUST run these static checks on the original ops, after strength clamping. A static check assumes any two selections and gates may overlap.

| Check | Metric | Threshold | Action |
|---|---|---|---|
| `strength_bounds` | requested static strength against `[min, max]` | outside | clamp; report (info) |
| `overlapping_subspaces` | `σ_max(Q_i Q_jᵀ)` of the orthonormalized bases of two `ablate`/`clamp` ops at one location with non-zero strength (skipped for two merged full removals of one group) | `> 0.3` | warn: the result depends on order |
| `add_erased` | `‖Q_j v_i‖ / ‖v_i‖`, for a non-live `add` and an `ablate` at a strictly later location, using the ablate's rows with non-zero `alpha` | `> 0.2` | warn: a later ablation removes the push |
| `opposing_pushes` | `cos(v_i, v_j)` of two non-live `add` ops at one location | `< −0.5` | warn: the pushes cancel |
| `push_budget` | `Σ ‖s_i v'_i‖ / r_L` over the non-live `add` ops of one layer | `> budget` (default 1.0) | warn; refuse above `2 × budget` |
| `gate_perturbed` | a gate reads at a location after a non-zero op from another file | any | warn |
| `push_metrics_unmeasured` | `head_add` and live-relative `add` ops | always | info: these push metrics need run-time activations |

- **Metrics.** `v'` is the pushed vector in residual units: `s · v` for `abs`, and `s · r_L · v̂` for `resid_norm_rel_static`. Comparisons are strict, with a tolerance of relative 1e-12 at the boundary.
- **Policy.** Under `warn`, warnings are reported and the stack runs. Under `error`, any warning refuses the stack (`STACK_CONFLICT`). A refusal finding always refuses it (`STACK_REFUSED`).
- **Reporting.** Each finding reports the check, its severity, the layer, the files involved and the metric value.

---

## 12. Base binding

### 12.1 Fields

| Field | Type | Required / default | Meaning |
|---|---|---|---|
| `architecture` | string | required | The model class name, for example `Qwen3ForCausalLM`. |
| `model_family` | string | required | The family name, for example `qwen3`. |
| `source` | `{"hf_repo": string, "revision": string}` | required | Where the base weights come from, with a pinned revision. |
| `weights_digest` | `sha256:<64 hex>` | required | The base weights (section 12.2). |
| `tokenizer_digest` | `sha256:<64 hex>` | required | The tokenizer (section 12.2). |
| `chat_template_digest` | `sha256:<64 hex>` | optional | The chat template. Required for role selection. |
| `dims` | `{"n_layers", "d_model", "n_heads", "n_kv_heads", "head_dim"}`, positive integers | required | Model dimensions. They fix every tensor shape. |
| `derivatives` | object | optional | Which other checkpoints the file accepts (section 12.3). |
| `adapters` | non-empty list | optional | Companion adapters applied to the base before steering (section 12.4). |

### 12.2 Digest definitions

The reference binding implementation computes these digests from local snapshots or repository metadata. Checkpoints without `tokenizer.json` remain unsupported; a fallback identity is reserved (section 18).

- **`weights_digest`:** SHA-256 over the UTF-8 text made of one line `<relpath>\t<sha256 hex of the file's bytes>\n` for every weight file in the checkpoint, sorted by relative path. The weight files are exactly the distinct shards named in `model.safetensors.index.json` when it exists, otherwise `model.safetensors`. Every named shard MUST exist. The index itself, unreferenced safetensors, `*.bin`, `*.pth`, and GGUF files are excluded. A checkpoint with neither the index nor `model.safetensors` is refused. The per-file hashes equal the hashes that large-file storage records for each file, so the digest can be computed without downloading the weights.
- **`tokenizer_digest`:** SHA-256 of the bytes of `tokenizer.json`. A checkpoint without `tokenizer.json` is refused; no fallback digest is defined.
- **`chat_template_digest`:** SHA-256 of the UTF-8 bytes of the chat template string used.

### 12.3 Derivative policies

| `policy` | Accepts |
|---|---|
| `exact` (default) | only a checkpoint whose weights digest equals `weights_digest` |
| `listed` | that, or any checkpoint whose weights digest appears in `listed: [{"weights_digest", "label"}]`, for example quantized copies the producer has vouched for |
| `fingerprint` | any checkpoint that passes the functional fingerprint check within `tolerance: {"rel" (> 0), "sign_agree" (in [0, 1])}` |

- **Mismatch.** On a mismatch of weights, tokenizer or (when roles are used) chat template, a runtime MUST refuse.
- **Override.** An operator MAY override the refusal. The runtime MUST then log the override and report it with every response.
- **Fingerprint.** The check is reserved (section 18). A runtime that does not implement it MUST treat `fingerprint` as `exact`.

### 12.4 Companion adapters

A file MAY name LoRA adapters that change the base it runs on, for example to repair side effects of its ops. Each entry of `binding.adapters`:

| Field | Type | Meaning |
|---|---|---|
| `id` | identifier (section 3.4) | Unique within the list. |
| `kind` | `"lora"` | The only kind in 0.1. |
| `path` | string | A relative `/`-separated path ending in `.safetensors`, resolved against the directory holding the steering file. No segment may start with `.`. |
| `sha256` | `sha256:<64 hex>` | SHA-256 of the adapter file's bytes. |
| `rank` | positive integer | `r`. |
| `alpha` | number `> 0` | The adapter scale is `alpha / r`. |
| `target_modules` | non-empty list of strings | Fully qualified module names in the loaded model, for example `model.layers.0.mlp.down_proj`. |
| `base_weights_digest` | `sha256:<64 hex>` | The base the adapter was trained on; equals `binding.weights_digest`. |

The adapter file is safetensors holding exactly `base_model.model.<module>.lora_A.weight` (`[r, in]`) and `base_model.model.<module>.lora_B.weight` (`[out, r]`), floating point and finite, for each target module, which MUST be a dense linear layer with those widths. The adapted layer computes `W x + (alpha / r) · B (A x)`.

- **Size cap.** The reference reader refuses companion files over 256 MiB with `file_too_large`, using a bounded read.
- **Fail closed.** A runtime MUST refuse a file whose adapter is missing (`adapter_missing`), whose bytes do not match `sha256` (`adapter_digest_mismatch`), whose tensors do not match this layout (`adapter_invalid`), or whose targets are not matching linear layers of the loaded base (`adapter_target_mismatch`). It MUST NOT run the file without its adapters.
- **Order.** Adapters apply to the base before any op of the stack; every op and every non-`unsteered_prompt` gate sees the adapted base. An `unsteered_prompt` read (section 10.6) sees the stock base, without adapters.
- **Stacks.** Every file in a stack MUST name the same adapters, in the same order, with identical entries except for `path`; otherwise the stack is refused (`companion_conflict`). Each file's own adapter paths MUST resolve and pass digest verification, with the errors listed above.
- **Isolation.** A runtime that serves several requests on one base MUST apply each request's adapters to that request only.
- **Digests.** The entries, without `path`, are part of `behavior_digest` (section 14.2). Moving the adapter file changes only `content_digest`.
- **Exports.** An export target or backend that cannot apply adapters before steering MUST refuse the file (`unsupported_companion_adapter`).

---

## 13. Calibration, provenance and scorecard

These sections describe the file. They are covered by the content digest but not by the behavior digest, so a file can gain records without changing its identity. Every number in them MUST come from a recorded run; unmeasured quantities are omitted, not estimated.

### 13.1 `calibration`

All fields are optional.

- **`curves`:** a list of `{"metric", "suite_digest", "monotone": "inc" | "dec" | "none", "points", "op"?}`. Each point is `[s, value, ci_lo, ci_hi]`. `op` names the op whose strength was varied.
- **`operating_points`:** `{"default"?, "conservative"?, "max_safe"?}`, strengths.
- **`cliffs`:** a list of `{"metric", "s_threshold", "op"?, "note"?}`: strengths beyond which a metric breaks down.

### 13.2 `provenance`

All fields are optional.

| Field | Contents |
|---|---|
| `producer` | `{"tool", "version"?, "commit"?}` |
| `method` | `{"name", "params"? (object), "extraction_site"? (site), "derived_at"?, "token_positions"?}` |
| `datasets` | a list of `{"role": "positive" \| "negative" \| "neutral" \| "validation" \| "test", "name"?, "uri"?, "sha256"? (64 hex, no prefix), "n"?, "split_seed"?, "license"?}` |
| `seed` | integer |
| `compute` | `{"device"?, "dtype"?, "torch"?, "transformers"?, "cuda"?}` |
| `null_gate` | `{"method", "n_perm" (> 0), "per_layer"}`; `per_layer` names an `info.*` tensor |
| `derived_from` | a list of `{"behavior_digest", "relation"}` |
| `reproduce` | `{"command", "lockfile_digest"?}` |
| `created` | timestamp string, RFC 3339 recommended |

Datasets are identified by URI and hash. Their contents MUST NOT be embedded in the file.

### 13.3 `scorecard`

`{"entries": [...]}`, with `entries` defaulting to `[]`. Entries are append-only: a writer MUST NOT change or remove an existing entry. Each entry:

| Field | Required | Contents |
|---|---|---|
| `id` | yes | string |
| `suite` | yes | `{"name", "repo"?, "commit"?, "digest"?}` |
| `metric` | yes | string |
| `value` | yes | number |
| `ci95` | no | `[lo, hi]` |
| `n` | no | item count |
| `stack` | no | a list of `{"behavior_digest", "strength"}`: the files and strengths evaluated |
| `base_variant` | no | for example `bf16`, `fp8`, `Q4_K_M` |
| `base_weights_digest` | no | the weights actually run |
| `decoding` | no | `{"temperature"?, "top_p"?, "max_tokens"?, "seed"?}` |
| `judge` | no | `{"model", "revision"?}` |
| `runner` | no | `{"tool", "version"?}` |
| `results_digest` | no | digest of the per-item outputs |
| `date` | no | string |
| `signature_ref` | no | string |

---

## 14. Digests

All digests are SHA-256, rendered as `sha256:` followed by 64 lowercase hex digits. The manifest's `digests` object holds three of them.

### 14.1 Tensor hash

`H_T(S)` is the SHA-256 state fed, for each tensor in a set `S` in ascending byte order of name:

```
name ‖ 0x00 ‖ dtype ‖ 0x00 ‖ shape ‖ 0x00 ‖ raw bytes
```

Here `dtype` is the name from section 2.3, `shape` is the dimensions in decimal joined by `,` (empty for a scalar), and `raw bytes` is the tensor's little-endian data. The hash does not depend on header order or padding.

### 14.2 The three digests

- **`tensor_digest`** = `H_T(all tensors)`.
- **`behavior_digest`** = `SHA-256( JCS(core) ‖ H_T(behavior tensors) )`, where:
  - the behavior tensors are every `op.*` and `gate.*` tensor, plus `info.resid_norm_median` if present;
  - `H_T(...)` contributes its raw 32-byte digest;
  - `core` is this object, built from the normalized manifest:

    ```
    {
      "weights_digest":       binding.weights_digest,
      "tokenizer_digest":     binding.tokenizer_digest,
      "chat_template_digest": binding.chat_template_digest or null,
      "conventions":          conventions,
      "phases":               phases or null,
      "gates":                gates,
      "ops":                  ops,
      "adapters":             binding.adapters without each entry's path
    }
    ```

    with every key that starts with `x-`, and every key named `notes`, removed at every depth. The `adapters` key is present only when `binding.adapters` is, so files without adapters keep their digests.
- **`content_digest`** = `SHA-256( JCS(body) ‖ tensor_digest as 32 raw bytes )`, where `body` is the normalized manifest without `signatures`, and with `digests` holding only `tensor_digest` and `behavior_digest`.

`JCS` is RFC 8785 canonicalization (section 3.1).

### 14.3 Use

- **`behavior_digest`** identifies what a file does. It is unchanged by renaming the file, editing notes or extensions, adding provenance or scorecard entries, or changing diagnostic `info.*` and `fp.*` tensors. Tools SHOULD use it for deduplication, leaderboards and stack references.
- **`content_digest`** identifies the exact file contents apart from signatures.
- **Verification.** A reader that verifies MUST recompute all three digests and refuse any mismatch (`digest_mismatch`), and refuse a manifest without `digests` (`missing_digests`). A reader MAY skip only digest recomputation, on explicit request. It MUST still run every structural and tensor check.

---

## 15. Conformance

### 15.1 Reader

A conforming reader MUST:

1. bound its reads (section 2.5) and never unpickle;
2. apply the container rules (section 2.2) and the metadata rules (section 2.4);
3. parse the manifest strictly, and require canonical (3.1) and normalized (3.2) text;
4. validate every manifest field and cross-field rule (section 4), refusing unknown fields except `x-` extensions;
5. validate tensor presence, names, dtypes, shapes, finiteness, orthonormality and value constraints (section 5), without changing any value;
6. verify the digests (section 14), unless the caller explicitly skips verification;
7. report every finding it can with a stable code (Appendix A), and refuse the file if any finding is an error.

A validator that returns a report instead of raising MUST NOT fail on malformed input.

### 15.2 Writer

A conforming writer MUST:

1. emit only fields this specification defines, plus `x-` extensions;
2. store the manifest canonical and normalized;
3. compute and store all three digests, and copy `behavior_digest` into the metadata;
4. store tensors with the dtypes and shapes of section 5. Bases MUST be orthonormal where required: write the values that will be used, never values a reader would have to repair;
5. produce a file that its own reader accepts;
6. never embed the contents of evaluation datasets or model outputs on them.

The deterministic layout of section 2.6 is RECOMMENDED.

### 15.3 Runtime

A conforming runtime MUST:

1. accept only files a conforming reader accepts, with verification on;
2. enforce the base binding (section 12) for every file, and the stack binding check (section 11.2);
3. implement every op kind, site, unit, selector, phase, role rule, schedule and gate a file uses exactly as specified, or refuse the file. The only allowed downgrade is the declared phase fallback (section 8.5);
4. compute in binary32 (section 7.1);
5. apply the composition plan (section 11.3) and run the conflict checks (section 11.4);
6. keep gate and phase state per request and per sequence;
7. never reuse cached keys and values, or other per-token state, computed under a different stack, different strengths or different gate values;
8. leave a draft model unsteered unless `apply_to_draft` is `true`;
9. report, with each response, the applied stack: each file's `behavior_digest`, the effective strengths, every clamp, every override and every downgrade.

---

## 16. Quantization notes

- **Directions stay binary32.** Bases, coefficients, affine parameters, clamp bounds and gate weights are `F32`. Only `add` vectors may be stored as `BF16`, which halves their size. Writers SHOULD use `BF16` only where the rounding is negligible next to the strength range.
- **Apply in binary32.** Adding a small correction to a large bf16 residual loses its low bits. That is why section 7.1 requires binary32 arithmetic.
- **Quantized bases.** A quantized copy of the base has a different weights digest, and its activations can drift from the reference. Producers bind such copies explicitly through `derivatives.listed`, or, once specified, through the fingerprint check. Scorecard entries record `base_variant` and `base_weights_digest`, so results on different quantizations stay separate.
- **Weight-space exports** (section 17) are computed against unquantized weights. Applied to a quantized model, they are approximate even where they are exact in full precision. Activation-space ops have no such gap.

This specification states no numbers for quantization drift. Any such number belongs in a scorecard entry from a recorded run.

---

## 17. Exports

An exporter converts a file into another format. Most formats express only part of what a Tenet file can say. Each exporter classifies each op as:

- **exact:** the target computes the same function, up to floating-point rounding;
- **approximate:** the target computes something close, but different;
- **refused:** the target cannot express it.

### 17.1 Rules

An exporter MUST:

1. refuse by default when any op is approximate or refused. It MAY write approximate output only when the user explicitly allows it, and MUST NOT silently drop an op;
2. never drop a gate. An op with a gate is exported only if the target expresses that gate exactly;
3. fold strengths in at the static strength `σ` (section 9.2). Per-request strength survives only where the target scales linearly and per request;
4. resolve `resid_norm_rel_static` vectors using `info.resid_norm_median`. `resid_norm_rel_live` is never exact in a fixed-vector target;
5. write a sidecar report next to the output that records:
   - the source `behavior_digest` and the target format;
   - the classification (`exact`, `approximate` or `refused`), per op and overall;
   - every dropped feature;
   - for anything not refused, the measured difference between the source file and the export on probe prompts in a reference run (maximum absolute logit difference and KL divergence).

   "Exact" in this table is a claim about the math. Each export confirms it by that measurement.

Features that restrict where an op applies are not expressible in most targets. These are selectors other than `all`, phases, roles, non-constant schedules and gates. Unless a row below says otherwise, they make the op refused. With approximate output allowed, they MAY be widened to all positions, except gates (rule 2).

### 17.2 Targets

| Target | Exact | Approximate | Refused |
|---|---|---|---|
| **GLP** | `add` at `resid_post`. `ablate` with `μ = 0` and no `write` at `resid_post`, `attn_out` or `mlp_out`, when the `alpha` table factors into a per-layer scale times a per-direction scale. | `ablate` whose `alpha` table does not factor (exported with its best product-form factorization). | `affine`, `clamp`, `head_add`, `write` bases, `ref_mean`; layer 0 where the target forbids it. |
| **EasySteer** | `add` (selectors `all`, `prompt[*]`, `generated[*]`). `ablate` rank k with per-direction `alpha`, no `write`, `μ = 0`, through its two-projection operation. `affine`, and mean-referenced `ablate`, through its low-rank intervention operation. `head_add` through its attention-head addition. Stacks run sequentially. | `sampled` (exported as `generated[*]`). | `clamp`, `write` bases, gates, the `thinking`/`answer`/`tool_call` split, non-constant schedules. |
| **llama.cpp control vectors (GGUF)** | `add` at `resid_post` of blocks L ≥ 1, written as the target's layer-L direction, constant strength folded in. | `ablate`, as a constant shift by the negated mean coordinate measured on calibration text. It does not track the input. `head_add`, as the residual-width vector `W_O (mask ⊙ v)` (requires the base weights) added at `resid_post:L`: the source adds it at `attn_out:L`, before the MLP of block L reads the residual, so in a sequential block the MLP sees a different input. Both are refused unless approximation is allowed. | layer 0, `affine`, `clamp`, gates, phases, every selector except `all`. |
| **IBM `.svec` with CAST** | `add` at `resid_post:L`, written at the target's layer index L + 1 (the target edits the next layer's input), with strength pre-scaled. `cast_cosine` gates with threshold, layer and comparator recorded in the sidecar. | none | `linear_probe` gates, `ablate`, `affine`, `clamp`, `head_add`, phases. Batches larger than one are unsafe in the target's runtime, and the sidecar says so. |
| **OBLITERATUS concept pack** | `ablate` at `resid_post` with no `write`, uniform `alpha`, constant strength and selector `all`, with or without `ref_mean`, as the target's projection with optional reference mean. | `ablate` with per-direction `alpha`. | `add`, `affine`, `clamp`, `head_add`, gates, phases. |
| **Rank-k LoRA (PEFT)** | Only where the writer `W_out` of the site has no bias and no normalization after it (section 6): `ablate` (`μ = 0`, no `write`) at `attn_out` or `mlp_out`, `ΔW = −σ Uᵀ diag(α) U W_out`, so `lora_B = −σ Uᵀ diag(α)`, `lora_A = U W_out`, rank k; `affine` at a writer site, when `c = 0`, `ΔW = σ Uᵀ (A − U) W_out`. | The same ops where the writer has a bias: the bias change (`−σ Uᵀ diag(α) U b`, or `σ Uᵀ (A − U) b`) is not carried by a LoRA. `ablate` at `resid_post`. It is exact only for full coverage: one subspace, `alpha = 1`, applied to the embedding output and to every writer up to the last steered layer. With tied embeddings, the embedding change must stay unmerged. | `ablate` and `affine` at `attn_out` or `mlp_out` where a normalization follows the writer (the norm sits between `W_out` and the site). `add` (a LoRA has no constant term), `affine` with `c ≠ 0`, `clamp`, `head_add`, `ref_mean`, `write` bases, and every selector except `all`, every phase, role, schedule and gate. |
| **Merged weights** | As for LoRA, with `ΔW` added into the base weights. Where the writer has a bias, the bias change is added to it as well, so those ops are exact here. `add` only as a writer bias, where the architecture has that bias parameter and no normalization follows the writer. | `ablate` at `resid_post`, as for LoRA. | As for LoRA. `add` where the architecture has no writer bias. Per-request strength is lost: the strength is fixed at export. |

Each exact entry holds against the unquantized base (section 16). No exporter is implemented in this version of the reference implementation. The table is the contract future exporters MUST meet.

---

## 18. Reserved

The draft design includes the following, but version 0.1 of the reference implementation does not implement them. A 0.1 reader refuses every field listed here, because unknown fields are refused, unless noted otherwise.

- **Signatures.** `signatures` MUST be an empty list. Role-based and detached signatures (producer, evaluator, leaderboard) are reserved.
- **Functional fingerprint.** The `fp.*` tensors and the load-time check for `derivatives.policy: "fingerprint"` are reserved. The policy value and `tolerance` are accepted; the check is not specified, so runtimes treat it as `exact` (section 12.3).
- **End-relative generated selectors.** Negative indices or slice bounds in `generated[...]` are reserved in 0.1. Runtimes MUST refuse them at compile time (`unsupported_selector`): the final generated length is unknown during cached decoding.
- **Tokenizer fallback.** Binding computation requires `tokenizer.json`; an identity for checkpoints without that file is reserved.
- **Gate combination.** `combine` (fuzzy AND/OR of several gates) is reserved and refused. The reference math exists: AND is the minimum, OR the maximum.
- **Gate comparator.** Gates always compare with `≥` in 0.1. The reference math supports `>`, `≤` and `<`, but the manifest has no field for them.
- **Non-critical ops.** `critical: false` is accepted and covered by the behavior digest. Skipping such an op is reserved, so runtimes apply every op.
- **Extra strength scales.** Strength scales per layer and per direction beyond the `ablate` `alpha` table are reserved.
- **More op kinds and sites.** Rotation to a target angle, mixture-of-experts router biases, and sites for multi-stream residual architectures are reserved.
- **Cache keys.** Section 15.3 item 7 states the requirement. A standard construction of prefix-cache keys from the digests and strengths of the ops that touch prompt positions is reserved.
- **Calibration-based strength.** Requesting a strength by target metric value, by inverting a monotone calibration curve, is reserved.
- **Profiles.** A small manifest that names several files, their strengths and a conflict policy is reserved. Stacks are run-time input in 0.1.
- **GGUF carriage.** A GGUF encoding of the same tensors and manifest, built so that control-vector loaders find nothing to apply, is reserved.
- **Validation gaps.** In 0.1 the reader does not check these rules; runtimes enforce them:
  - positions outside the selector table (section 8.1);
  - distinct marker ids (section 4.8);
  - `running` reductions requiring `per_token` (section 10.2);
  - `bias` on `cast_cosine` gates (section 10.1);
  - `attn_heads` existing at the named layer (section 6).

---

## 19. Worked example

The manifest below is complete and normalized: every default is written out. Apart from key order and whitespace, which canonicalization fixes, it is the stored manifest without the `digests` object that the writer adds. It binds a hypothetical 28-layer model with `d_model` 2048, 16 query heads of width 128 and 8 key-value heads.

**Placeholders.** All digests and the revision are placeholders. Marker ids are illustrative; real ones come from the bound tokenizer. The file it describes would hold these tensors:

| Tensor | Dtype | Shape |
|---|---|---|
| `op.refusal.basis` | F32 | [6, 2, 2048] |
| `op.refusal.alpha` | F32 | [6, 2] |
| `op.hedging.basis`, `op.hedging.write` | F32 | [4, 1, 2048] |
| `op.hedging.ref_mean` | F32 | [4, 2048] |
| `op.hedging.lo`, `op.hedging.hi` | F32 | [4, 1] |
| `op.tone.basis`, `op.tone.A` | F32 | [2, 1, 2048] |
| `op.tone.c` | F32 | [2, 1] |
| `op.concise.vector` | BF16 | [4, 2048] |
| `op.heads.vector` | F32 | [1, 16, 128] |
| `op.heads.head_mask` | U8 | [1, 16] |
| `gate.g_scope.w` | F32 | [2048] |
| `info.resid_norm_median` | F32 | [28] |

What the ops do:

- **`refusal`** removes a rank-2 subspace from the residual stream at blocks 10 to 15, in every phase. It is gated by `g_scope` with `invert: true`, so it switches off when that probe fires on the prompt.
- **`hedging`** caps one coordinate in the answer phase of the assistant turn. It reads along one direction, relative to a reference mean, and corrects along another.
- **`tone`** is a learned rank-1 affine edit of the MLP output during the first 512 generated tokens.
- **`concise`** adds 0.1 of the typical residual norm in answer tokens. It fades to 0.4 of that between the 256th and 1024th answer token.
- **`heads`** adds a per-head vector to eight heads of block 12, decaying with a half-life of 64 generated tokens to a floor of one quarter.

<!-- example-manifest -->
```json
{
  "format": "tenet",
  "spec_version": "0.1",
  "name": "example-open-answers",
  "file_version": "0.1.0",
  "license": "Apache-2.0",
  "description": "Illustrative manifest. Digests, marker ids and tensors are placeholders.",
  "binding": {
    "architecture": "ExampleForCausalLM",
    "model_family": "example",
    "source": {"hf_repo": "example-org/example-model", "revision": "0000000000000000000000000000000000000000"},
    "weights_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    "tokenizer_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    "chat_template_digest": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
    "dims": {"n_layers": 28, "d_model": 2048, "n_heads": 16, "n_kv_heads": 8, "head_dim": 128},
    "derivatives": {"policy": "exact"}
  },
  "conventions": {"layer_index": "zero_based_block", "compute_dtype": "f32", "apply_to_draft": false},
  "phases": {
    "markers": {"think_open": 101, "think_close": 102, "tool_open": 103, "tool_close": 104,
                "turn_open": 105, "turn_close": 106},
    "roles": "template_spans",
    "fallback": "refuse"
  },
  "gates": [
    {"id": "g_scope", "kind": "linear_probe", "site": "resid_post", "layer": 9,
     "w": "gate.g_scope.w", "bias": -0.5,
     "reduce": {"over": "prompt", "fn": "mean"},
     "fn": {"type": "sigmoid", "threshold": 0, "sharpness": 8},
     "latch": "after_prefill", "critical": true, "calibrated_with": []}
  ],
  "ops": [
    {"id": "refusal", "kind": "ablate", "site": "resid_post", "layers": [10, 11, 12, 13, 14, 15], "rank": 2,
     "tensors": {"basis": "op.refusal.basis", "alpha": "op.refusal.alpha"},
     "strength": {"unit": "alpha", "default": 1, "min": 0, "max": 1.5},
     "apply": {"positions": "all", "phases": ["prompt", "thinking", "answer", "tool_call"],
               "include_history": false},
     "schedule": {"type": "constant"},
     "gate": {"id": "g_scope", "invert": true},
     "critical": true, "learned": false, "orthonormal": true},
    {"id": "hedging", "kind": "clamp", "site": "resid_post", "layers": [14, 15, 16, 17], "rank": 1,
     "tensors": {"basis": "op.hedging.basis", "write": "op.hedging.write", "ref_mean": "op.hedging.ref_mean",
                 "lo": "op.hedging.lo", "hi": "op.hedging.hi"},
     "strength": {"unit": "alpha", "default": 1, "min": 0, "max": 1},
     "apply": {"positions": "sampled", "phases": ["answer"], "roles": ["assistant"], "include_history": false},
     "schedule": {"type": "constant"},
     "critical": true, "learned": false, "orthonormal": false},
    {"id": "tone", "kind": "affine", "site": "mlp_out", "layers": [16, 17], "rank": 1,
     "tensors": {"basis": "op.tone.basis", "A": "op.tone.A", "c": "op.tone.c"},
     "strength": {"unit": "alpha", "default": 0.5, "min": 0, "max": 1},
     "apply": {"positions": "generated[*]", "include_history": false},
     "schedule": {"type": "window", "start": 0, "end": 512, "over": "generated"},
     "critical": true, "learned": true, "orthonormal": true},
    {"id": "concise", "kind": "add", "site": "resid_post", "layers": [10, 11, 12, 13],
     "tensors": {"vector": "op.concise.vector"},
     "strength": {"unit": "resid_norm_rel_static", "default": 0.1, "min": -0.3, "max": 0.3},
     "apply": {"positions": "sampled", "phases": ["answer"], "include_history": false},
     "schedule": {"type": "piecewise_linear", "over": "phase_token_index",
                  "knots": [[0, 1], [256, 1], [1024, 0.4]]},
     "critical": true, "learned": false},
    {"id": "heads", "kind": "head_add", "site": "attn_heads", "layers": [12],
     "tensors": {"vector": "op.heads.vector", "head_mask": "op.heads.head_mask"},
     "strength": {"unit": "abs", "default": 1, "min": 0, "max": 2},
     "apply": {"positions": "generated[*]", "include_history": false},
     "schedule": {"type": "exp_decay", "half_life": 64, "floor": 0.25, "over": "generated"},
     "critical": true, "learned": false,
     "notes": "Notes describe; they are outside the behavior digest."}
  ],
  "provenance": {"producer": {"tool": "example-writer"}, "seed": 0, "created": "2026-12-09T00:00:00Z"},
  "scorecard": {"entries": []},
  "signatures": [],
  "x-example": {"comment": "Unknown keys must start with x-."}
}
```

**Writing the file.** The writer:

1. canonicalizes the manifest (section 3.1);
2. computes the three digests over it and the tensors (section 14), and adds them as `"digests": {"behavior_digest": ..., "content_digest": ..., "tensor_digest": ...}`;
3. stores the canonical text under `__metadata__.tenet`, with `format`, `spec_version` and `behavior_digest` beside it.

If this example and the rules above ever disagree, the rules govern.

---

## Appendix A. Error codes

Readers SHOULD report failures with these stable codes. The reference implementation uses them.

**Container and metadata:**

- `pickle_refused`
- `not_safetensors`
- `unsupported_dtype`
- `manifest_too_large`
- `file_too_large`
- `bad_format`
- `unsupported_version`
- `unknown_field`
- `metadata_mismatch`

**Manifest text:**

- `bad_manifest_json`
- `manifest_not_canonical`
- `manifest_not_normalized`
- `not_canonicalizable` (writer side)

**Manifest schema:**

- `missing_field`
- `schema_invalid`
- `unknown_field`
- `unknown_op_kind`, `unknown_gate_kind`, `unknown_site`, `unknown_unit`, `unknown_phase`, `unknown_role`, `unknown_marker`, `unknown_schedule`, and in general `unknown_<field>` for a value outside an enumeration
- `duplicate_id`
- `layers_not_increasing`
- `layer_out_of_range`
- `site_not_allowed`
- `bad_tensor_roles`
- `bad_tensor_name`
- `bad_rank`
- `unit_not_allowed`
- `strength_out_of_bounds`
- `bad_position_selector`
- `learned_only_affine`
- `orthonormal_flag_mismatch`
- `bad_gate_fn`
- `bad_gate_read`
- `bad_schedule`
- `bad_extension` (writer path does not end in `.tenet.safetensors`)
- `unknown_gate_ref`
- `unknown_op_ref`
- `phase_tracker_required`
- `phase_marker_missing`
- `roles_need_chat_template`
- `roles_need_template_spans`
- `bad_derivatives`
- `adapter_base_mismatch`
- `bad_adapter_targets`
- `signatures_unsupported`

**Tensors:**

- `missing_tensor`
- `unknown_tensor`
- `unreferenced_tensor`
- `bad_dtype`
- `bad_shape`
- `non_finite`
- `not_orthonormal`
- `bad_head_mask`
- `clamp_bounds_inverted`
- `bad_resid_norm`
- `zero_relative_vector`

**Digests:**

- `missing_digests`
- `digest_mismatch`

**Runtime:**

- `invalid_selector`
- `phase_tracker_required`
- `phase_role_spans_required`
- `gate_prefill_required`
- `gate_already_latched`
- `unsupported_gate_read`
- `unsupported_gate_read_inputs`
- `gate_read_unavailable`
- `adapter_missing`
- `adapter_digest_mismatch`
- `adapter_invalid`
- `adapter_target_mismatch`
- `companion_conflict`
- `unsupported_companion_adapter`
- `STACK_BINDING_MISMATCH`
- `STACK_CONFLICT`
- `STACK_REFUSED`

The reference command-line tool exits with status 3 for any format refusal.
