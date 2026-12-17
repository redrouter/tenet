# Quantized bases

bf16 is the reference precision. A steering file is extracted and calibrated on the bf16 base.
FP8, AWQ and GGUF Q4 builds of the base are checked for parity with it
by `tenet quant-parity`, which writes a JSON report.

## Binding a quantized base

A quantized checkpoint has different weight bytes, so a file's exact binding refuses it. A file
accepts quantized derivatives only through the load-time probe check. `prepare` adds the
probes and the `fingerprint` derivative policy, with a tolerance that the producer declares:

```sh
tenet quant-parity prepare FILE.tenet.safetensors --out FILE.probed.tenet.safetensors \
  --rel 0.02 --sign-agree 0.95
```

Eight fixed benign prompts are run on the exact bf16 base. The file then stores each op's
coordinates and the residual norms at its layers. On a candidate base, the check reruns the
probes and accepts the base only if every relative error is at most `rel` and the sign
agreement is at least `sign_agree`. The behavior digest does not change.

## Running a parity check

```sh
tenet quant-parity reference FILE --work W                  # bf16 arms, first 64 harmless-en items
tenet quant-parity measure FILE --work W --name fp8 --checkpoint REPO@REVISION
tenet quant-parity ingest FILE --work W --name gguf-q4 --external DIR   # a separate runtime's outputs
tenet quant-parity skip --work W --name awq --reason "exact reason it could not run"
tenet quant-parity report --work W --out report.json [--max-kl64-stock X] [--max-kl64-steered X] [--min-retention X]
```

For each benign item, the check runs a stock arm and a steered arm. It reports:
- **KL64**: KL(bf16 || variant), the mean over the first 64 positions of the bf16 arm's greedy
  continuation, teacher-forced under the variant. KL1 is reported too.
- **The behavior score**: the concept's scorer on each arm's own greedy reply.
- **Retention**: the variant's steering effect divided by the bf16 effect.

Intervals are paired bootstraps over items. The thresholds have no defaults, so an axis
without one reads `not_judged` and never `pass`. A variant that the probe check refuses is
recorded as refused, with its probe errors (exit 4). A variant that could not be produced is
recorded with `skip` and its reason, never with an estimate.

`measure` loads a checkpoint through transformers. For compressed-tensors checkpoints it runs
one forward pass first, which completes the library's lazy decompression. `ingest` reads the
output directory format described in `tenet/eval/quant_parity.py`. This external check
compares probe metrics only. It does not verify tokenizer identity, op-layout fingerprints,
or the binding's tokenizer and chat-template digests.
