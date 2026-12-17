# Distillation (experimental)

`tenet distill` trains a standalone LoRA adapter so that the base model, with
the adapter and without any steering, imitates the steered model. The teacher
is the base plus a steering stack; the student is the same base with a PEFT
LoRA. Training minimizes a divergence to the teacher on target prompts while a
KL term keeps the student close to the base on benign prompts.

```sh
tenet distill --model qwen3-1.7b \
  --stack workspace/files/uppercase.tenet.safetensors@1.0 \
  --pool pool.jsonl --out runs/distill-1
```

`pool.jsonl` holds one object per line with `prompt` and `kind`
(`benign` or `target`).

| Flag | Default |
|---|---|
| `--device` | `auto` (CUDA, then MPS, then CPU). Also accepts `cpu`, `mps`, `cuda`, `cuda:N`. |
| `--rank` | 16 |
| `--steps` | 100 |
| `--lr` | 1e-5 |
| `--kl-base-weight` | 1.0 |
| `--divergence` | `reverse` (or `forward`, `jsd` with `--jsd-beta`) |
| `--kl-clip` | 1.0 nats (`none` disables) |
| `--batch-prompts`, `--samples-per-prompt` | 1, 1 |
| `--warmup-steps` | 10 |
| `--seed` | 17 |
| `--max-new-tokens` | 32 |

`--teacher-hint` adds a hint to the teacher's prompt only; `--resume` continues
from the last checkpoint.

## Outputs

`OUT/adapter/` (PEFT adapter and config), `OUT/summary.json` (identity, losses
per step, settings) and a resumable checkpoint. The adapter is meant to be used
without steering.

## Repair

`--repair` keeps a steering file and trains a companion LoRA that undoes its
side effects. It takes exactly one `--stack` file at strength 1 and no
`--teacher-hint`:

```sh
tenet distill --repair --model qwen3-1.7b \
  --stack workspace/files/uppercase.tenet.safetensors \
  --pool pool.jsonl --out runs/repair-1
```

The student is the base plus a LoRA with the file's steering active, and
rollouts are sampled from it. On benign prompts the target is the stock base;
on target prompts it is the steered base without the LoRA, so the edit itself
is kept (`--kl-base-weight` sets the balance). Outputs:

- `OUT/companion/adapter_model.safetensors` and its `adapter_config.json`;
- `OUT/repaired.tenet.safetensors`: the same ops and tensors, with
  `binding.adapters` naming the companion by SHA-256 and
  `provenance.derived_from` naming the source file's behavior digest;
- `OUT/summary.json`, whose `repaired_file` gives both behavior digests.
  `teacher_kl` is the target-prompt term and `base_kl` the benign term.

The repaired file is loaded and digest-checked before the command returns.
Keep `companion/` beside it; see [format.md](format.md#binding).

## Not built yet

- `--backend tinker` exits 5.
- Whether repair keeps the intended behavior and capability on real bases:
  not yet measured.
- Quality of distilled students: not yet measured.

Exit codes: 0 success, 2 invalid settings or pool, 3 invalid input or output,
4 base-binding mismatch, 5 unavailable backend, extra or device. More detail is
in `tenet/distill/README.md`.
