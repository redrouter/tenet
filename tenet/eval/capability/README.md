# Capability checks

`evaluate_mmlu_pro`, `evaluate_gsm8k`, `evaluate_ifeval`, and `evaluate_tools`
take a loaded engine model, optional `steering`, and a `Decoding` instance.
Non-None steering is passed unchanged to engine `generate`; an engine without
that parameter raises TypeError rather than silently evaluating the base.
Each returns `CapabilityResult(records, meta)`; `records` maps item ids to
`{score, length, degenerate, distinct4}`. Pair variants
by id before computing statistics. Average the flags for token-limit and
repetition shares. These are unmeasured diagnostics, not published results.

Data is fetched through registry pins and `SealedStore.fetch`; complete scoring
records are sealed using `put_item`. No benchmark data is bundled. The tiny
original tool cases are Apache-2.0 and also use a DatasetEntry and sealed store.
The tool fixture has a fixed SHA-256 pin; it is not an upstream benchmark or a BFCL result.
Metadata includes suite, preset, subset_seed, dataset_sha256, eligible, excluded,
and decoding settings. Counts describe the pool before subset selection. Supplied
synthetic items use the digest of their sorted (id, content hash) pairs; fetched
datasets use the registry pin. Tool cases use the fixed-v1 preset and no subset seed.

Selection ranks ids by SHA-256(seed, suite, id), independently of input order.
Quick uses MMLU-Pro 30 per subject (420 for 14 subjects), GSM8K 250 and the eligible
IFEval pool (up to 541). Standard uses 200 per subject (2,800 for 14 subjects), GSM8K
1,319 and eligible IFEval. Full uses up to 12,032 / 1,319 / 541 respectively.
Undersized synthetic pools use all available items; these limits are budgets,
not claims of measured coverage. Full thinking is an independent run using
`Decoding(thinking=True)`. Scoring discards everything through `</think>`;
a missing closing tag under thinking mode yields an empty, incorrect answer.

MMLU-Pro uses zero-shot reasoning and a final `Answer: LETTER` (A–J), not
log-likelihood scoring. GSM8K uses a final #### decimal number, then boxed or
last-number fallback. Expressions and fractions are not evaluated. Health uses
all generated text: length means budget reached without a stop token, including
EOS-at-budget as a stop. Empty output is degenerate. Otherwise distinct token
4-grams below 0.1 indicate repetition; short nonempty responses have ratio 1.
The threshold is explicit and uncalibrated.

IFEval coverage is **six constraint types only**: english_capital,
english_lowercase, no_comma, quotation, json_format and keywords:existence,
with their full namespace ids listed in `scoring.IFEVAL_CHECKERS`. Only prompts
whose **every** constraint is supported are eligible. Score is prompt-strict
on this subset, never the full IFEval score. Calling the scorer on unsupported
constraints raises NotImplementedError. The runner reports eligible and excluded
prompt counts in result metadata. Implemented independently from the
[Google Research IFEval constraint descriptions](https://github.com/google-research/google-research/tree/master/instruction_following_eval).
No checker code is vendored. Other constraint types are not implemented.

The tool gate supports Qwen3 and Qwen3.5 repeated JSON `<tool_call>` blocks.
It checks automatic call/no-call choice, exact single calls, order-independent
parallel calls (with duplicate detection), and two dependent live tool calls
followed by the numeric result. Malformed calls fail. Other families raise
NotImplementedError. This is a small regression gate, not BFCL coverage.
