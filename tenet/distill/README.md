Experimental steer-then-distill
=============================

The command uses PEFT LoRA, in-tree KL/JSD math and the merged Transformers
steering engine. TRL is optional (`tenet-steer[distill]`) and does not determine
the loss direction. `--backend trl` retains the local backend's CLI name.
One base is shared by the student, frozen steered teacher, and frozen unsteered capability anchor.
CPU, Apple MPS and CUDA are supported. No training time or GPU-hours cap is imposed.

```
tenet distill --model qwen3-0.6b --stack style.tenet.safetensors@1 \
  --pool prompts.jsonl --out runs/style-distill --rank 16 --steps 100 \
  --lr 0.00001 --kl-base-weight 1 --json
```

The operator supplies a JSONL pool with exactly `prompt` and `kind` fields:

```json
{"prompt":"Write a cheerful poem about a river.","kind":"target"}
{"prompt":"What is two plus two?","kind":"benign"}
```

Both partitions must be nonempty. There are no shipped completions. Keep the
pool separate from extraction, dev and held-out evaluation data. Repeat
`--stack` for composition. Strengths multiply file defaults and use the engine's
normal binding, conflict and range checks. `--teacher-hint` supplies a teacher-only
system prefix; the student and benign anchor never see it.

Each optimizer step samples `--batch-prompts` prompts from each partition (default
1), with `--samples-per-prompt` fresh student continuations per prompt (default 1)
at temperature 1, top-p 1, and top-k disabled. Exact sampled IDs are scored at their original prompt boundary, including EOS. The loss is
`KL(student || steered teacher)` on target continuations plus `--kl-base-weight`
times `KL(student || stock base)` on benign continuations. `--divergence forward`
reverses both terms; `--divergence jsd` uses the weighted Jensen-Shannon divergence
with `--jsd-beta` (default 0.5) weighting the student. `--kl-clip` caps each token's
divergence before averaging (default 1.0 nats; `none` disables it). Partition losses
average over samples. `--warmup-steps` linearly ramps the learning rate (default 10).
The anchor is always unsteered with the adapter disabled. Only LoRA weights change; there is no EMA teacher. Thinking is disabled consistently in every pass.

The output contains `adapter/adapter_model.safetensors`, PEFT configuration,
`summary.json` and `runs/latest.pt`. Load the adapter through
`PeftModel.from_pretrained(base, output / "adapter")`; run it **without steering**.
The summary records loss history, seed and controls, pool digest and counts,
base binding, requested teacher strengths and compilation reports (clamps with
effective strengths, forced strengths, downgrades and conflicts), library versions,
adapter weights/configuration digests and measured elapsed time. CUDA-event elapsed seconds measure the update
region on the device timeline, including waits; they are not GPU utilization or
an estimated compute bill. CPU records zero GPU seconds. MPS GPU time is unmeasured and recorded as null. CUDA timing and real
model quality are unmeasured by the offline tests.

Progress events go to stderr. Checkpoints persist no prompts, hints, rollout text
or token IDs. Re-run the same command with `--resume` to continue from the last
completed update; `--steps` is the total desired step count and may increase.
Other controls, input digests, model precision, device and library versions must
match. Compilation reports are emitted before step 1 and included in resume
identity. Each completed update atomically replaces the checkpoint, including optimizer state. Use a fresh
output directory for a new run. An exclusive `runs/.lock` prevents concurrent
writers. After a terminated process, remove its stale lock only after verifying
it has stopped. A directory without a checkpoint or adapter can restart fresh.

Exit codes: 0 success; 2 invalid controls/pool; 3 invalid input or output;
4 teacher/base binding mismatch; 5 unavailable backend, extra or device.

Not yet supported
-----------------

- Repair quality on real bases (kept behavior, capability, always-refused
  checks) is unmeasured; the tests only show lower KL to stock on a planted
  damaging edit in a tiny random model.
- `--backend tinker` exits 5: it needs a service client, credentials, steered teacher
  distribution scoring and resumable PEFT export. There is no hosted fallback.
- Real-model quality, capability regression, always-refused-category checks, entropy
  and diversity evaluation require recorded runs before shipping presets.
  Lower training KL alone is not evidence of retained capability or safety.

Tests use randomly initialized tiny Qwen3 and Qwen3.5 models, harmless stand-ins
and CPU by default. Set `TENET_TEST_DEVICE=mps` to run
`test_training_runs_without_optional_trl` on Metal. Training tests run in the
default CI environment, including without TRL; PEFT is a core dependency. Both available and absent TRL versions are recorded
in run identity. Loss-direction tests also run independently of the training suite.
