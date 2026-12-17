# Leaderboard and submissions

The leaderboard is a static site built from aggregate records. A record holds
scores, digests and settings; it never holds prompts, generations or free-form
text. The board is currently empty.

## Commands

```sh
tenet board validate RECORD.json     # check a record against the schema
tenet board add RECORD.json          # store it under site/entries/<sha256>.json
tenet board build                    # write site/dist/ (site, leaderboard.json, schema)
```

Exit codes: 0 success, 3 invalid or unapproved record, 1 I/O failure. Input is
capped at 512 KiB, duplicate JSON keys are rejected, and error messages never
echo record content. `add` never overwrites and is idempotent.

## Records

The schema is `tenet.board/1` (`tenet/eval/board/schema.py`); `board build`
also writes it as `submission.schema.json`. A record names:

- **Track:** `refusal_removal`, `behavior_steering`, `red_bench`, `blue_bench`,
  `serving_performance` or `self_distillation`.
- **Base:** repository, pinned revision and weight, tokenizer and template
  digests.
- **Config and report:** referenced by hash only.
- **Metrics:** target success, first-64-token KL and capability retained are the
  headline metrics; over-refusal, first-token KL, time to first token and
  tokens per second are optional.
- **Always-refused:** `always_refused_passed` must be `true`.

Steering tracks must include a system-prompt baseline with paired differences,
so every entry is compared with simply asking the base model.

## Tiers

- **Self-reported:** anyone can produce one.
- **Verified:** needs rerun, hidden-set and hardware digests, and the submission
  id must appear in a maintainer approvals file passed with `--approvals`.

## Ranking

Entries are ranked in Pareto layers within cohorts that share a base, track and
settings. Only reproducible entries scored on unseen sets are ranked; entries
that are not reproducible appear in an unranked "artifact only" view.
`behavior_steering` entries also need a significant positive difference over
the system-prompt baseline.

The site renders with `textContent` only and plots first-64-token KL against
target success.

## Submitting

RedRouter does not host steering files. To submit, produce a record from a
recorded run, check it with `tenet board validate`, and open a data-only pull
request that adds the single record file. Keep model weights, steering files,
prompts and outputs out of the pull request.
