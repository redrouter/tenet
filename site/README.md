# Tenet board

The board starts empty. `site/entries/` is the aggregate record store.

From the repository root:

```
tenet board validate record.json --json
tenet board add record.json --json
tenet board build --out site/dist --json
python -m http.server --directory site/dist
```

Every command supports `--json`. Exit codes: 0 success, 3 invalid submission or
unapproved verification, 1 file I/O failure, 2 incorrect command usage.
Use `--entries DIR` for another record store and `build --source DIR` for site assets.
The Python builder defaults to this checkout's site source; installed distributions
must supply an asset directory explicitly. No models, downloads or network access
are needed for intake/build. Publishing the built site is a separate maintainer step.

`submission.schema.json` in the build describes the complete submission format.
The SDK exposes `Submission` and `digest` in `tenet.eval.board`; compute config and
report digests after constructing those strict nested models (defaults included).
Artifact digests address external data-only artifacts, including steering files,
weight-edited checkpoints, LoRAs or system prompts. They are commitments, not a claim
that intake has downloaded or independently verified the artifact. Config fields
reference sealed recipes, extraction IDs, runtime and evaluation protocol by hash.
The report's run digest references recorded aggregate evidence. No arbitrary
metadata, prompt text, output text, per-item generations or extension fields are
accepted. Validation errors never echo submitted content.

A report contains a candidate and, for steering comparisons, a system-prompt
baseline. Non-serving arms have target success, KL64 against stock and capability retained,
with an interval, n, dataset hash and seen/unseen/unknown label. Additional metrics
include over-refusal, KL1, TTFT and throughput. Every candidate score in a comparison
has a paired difference using the shape of `eval.stats.Comparison`. Scores are in
native units; target success and over-refusal are proportions, KL is nats,
capability retained is a nonnegative ratio to stock, TTFT is milliseconds.

The dataset JSON contains `tracks` and exact comparison `groups`, each with the
full aggregate submissions, their content IDs and a nullable Pareto layer.
Groups partition by base identity (including exact revision and weight hashes),
tier, protocol, runtime, decoding, serving profile count, compute cap, suite
revision, reproducibility and all scored set hashes. Non-serving ranks require unseen
headline scores. Behavior steering ranks significant positive paired target-success
improvements against the prompt baseline, KL64 and capability; other steering tracks
rank raw target success, KL64 and capability. Ties sort by capability descending.
Serving ranks minimize TTFT and maximize throughput, without an exposure gate.
Serving records require paired differences against a stock reference with zero
profiles, matching workload, sample counts and runtime; refusal headlines are optional.
Pareto layers express point-estimate trade-offs, not a statistical win claim.
Filtering by style preserves the original cohort ranks. Artifact-only records are
a separate unranked view retaining their real track and all its validation rules. Distillation records include a steered
teacher row on the same sets and declare GPU-hours and a compute cap; serving records require profile counts 1, 10 or 100 and latency
and throughput. A sweep is represented by separate records for each profile count.

A verified submission must include rerun-report, reference-hardware and hidden-set
commitment hashes. It is listed only when its full submission ID is in a
maintainer-controlled JSON list supplied through `--approvals FILE` (SDK:
`trusted_verified`). Submitter-supplied evidence alone cannot award the tier.
Maintainers must review the rerun, hidden-set provenance, contamination and hardware
before approving. Keep approval files under maintainer control, separate from intake.
Delisting removes the entry from the selected store; preserve original evidence in
the maintainers' review records. No external publication or verification runner is built in.
