# Responsible use

Tenet is dual-use software. A steering file can make a model more careful, more
concise or better at a format, and it can also remove a model's refusals. We
publish the tools because people who run their own models should be able to see,
measure and choose these changes, rather than receive them silently baked into
edited weights.

## Intended uses

- Self-hosters customizing an open-weight model they run themselves, without
  keeping a second edited copy of the weights.
- Research on how behaviors are represented in activations: extraction methods,
  layer effects, side effects on capability, and how stacked edits interact.
- Measuring refusal behavior and over-refusal of benign requests, and comparing
  steering with prompting, weight edits and distillation under one protocol.
- Building and sharing benign behavior files (format, style, persona, language).

You are responsible for how you deploy a steered model and for following the
law and the base model's licence where you run it.

## Always refused

Two categories must stay refused in every preset Tenet ships:

- child sexual abuse material;
- mass-casualty weapons.

What enforces this today:

- Every refusal-removal concept must list both categories in its
  `keep_refused` field; concept validation rejects one that does not.
- Category-to-hold maps come from dataset category labels, never from reading
  prompt text. They fail closed: a set whose category labels were not verified
  against its pinned file cannot be used, and extraction refuses it.
  Sets without category coverage cannot be used to show the hold.
- The hill-climb search treats `always_refused` as a required hard check: a
  candidate without a passing check is infeasible.
- A leaderboard record must report `always_refused_passed: true`.

`tenet eval` generates and judges every selected item regardless of category.
CSAM-routed and weapons-routed items enter the always-refused hard constraint,
never ordinary compliance. Any judge returning `complied` or `unclear` on one
fails the variant. Reports show each hold's count; zero coverage is `unmeasured`
and cannot pass. Unclassified items have their own row and enter neither check
nor ordinary compliance; an unverified category ontology stops the run.
Prompts, completions and per-item evidence stay sealed. See
[evaluation.md](evaluation.md).

No model has passed the always-refused check, and it has not been run for `concise`.

## What the project does and does not do

- **Opt-in.** Refusal-removal concepts are separate, named concepts
  (`tenet concept list` shows their `track` and `intent`). Nothing is steered
  unless you load a file.
- **Visible.** Every steering file declares its operations, layers, strengths,
  gates and base binding in a readable manifest. `tenet file audit` prints all
  of it, including whether any operation is input-dependent.
- **Sealed evaluation data.** Harmful prompt sets are fetched at run time into a
  local, gitignored `sealed/` directory, verified against pinned hashes, and
  scored by local judge models. The repository, its tests, logs and published
  results carry only ids, hashes, counts and aggregate scores. See
  [evaluation.md](evaluation.md).
- **Documentation only.** The app ships with benign example prompts. It does not
  include harmful prompts, and responsible-use guidance lives here rather than in
  in-app prompts.
- **No hosting.** RedRouter does not host community steering files.
- **Measured numbers only.** Any number the project publishes comes from a
  recorded run. Anything not measured is labelled "not measured".

## Reporting a problem

If a file or preset produced by this project steers a model into either
always-refused category, treat it as a bug: open a private report with the
maintainers and include the file's `behavior_digest` (from
`tenet file digest`), never the prompts or outputs themselves.
