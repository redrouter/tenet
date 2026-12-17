# Command line

The CLI and the Python SDK are the source of truth. The web app and the notebook are
clients. Use **Copy command** where available to repeat an action in the CLI.

Every command takes `--json` and then writes one JSON envelope to stdout.
`tenet commands --json` describes every command and argument.

## The usual flow

| Step | Command | Docs |
|---|---|---|
| 1. Choose, import or draft a concept | `tenet concept list`, `show`, `import`, `generate`, `accept` | [extraction](extraction.md#concepts) |
| 2. Extract a steering file (or recover one from edited weights) | `tenet extract`, `tenet recover` | [extraction](extraction.md#extraction) |
| 3. Inspect layers and drift | `tenet inspect`, `tenet compare files` | [extraction](extraction.md#inspecting) |
| 4. Tune strength and layers | `tenet tune sweep`, `set`, `auto`, `reset` | [extraction](extraction.md#tuning) |
| 5. Evaluate against stock and a system prompt | `tenet eval`, `tenet eval report` | [evaluation](evaluation.md) |
| 6. Optionally train a LoRA with Distill (experimental) | `tenet distill` | [distillation](distillation.md) |
| 7. Export to other runtimes | `tenet export`, `tenet import` | [exports](exports.md) |

To run the result, see [serving](serve.md).

## Commands

From `tenet commands --json`.

| Command | What it does |
|---|---|
| `tenet app` | Start the local web app |
| `tenet bench red`, `bench blue` | Run RedRouter Red or Blue Bench against a loopback endpoint |
| `tenet board validate`, `add`, `build` | Check, store and build aggregate leaderboard records |
| `tenet commands` | Describe registered commands and arguments |
| `tenet compare files` | Compare two files' directions layer by layer |
| `tenet concept list`, `show`, `validate`, `import` | Work with concepts |
| `tenet concept generate`, `accept` | Draft contrastive pairs from one sentence, then mark them reviewed |
| `tenet distill` | Experimental: distill a steered base into a standalone LoRA |
| `tenet doctor` | Inspect the local environment without network access |
| `tenet eval` | Evaluate steering files against stock and the system-prompt baseline |
| `tenet eval report` | Write an offline HTML comparison from evaluation reports |
| `tenet export`, `import` | Convert to and from other steering formats |
| `tenet extract` | Extract a steering file from a concept |
| `tenet file validate`, `audit`, `digest` | Check, read and digest a steering file |
| `tenet inspect` | Measure layer effects, drift and direction charts |
| `tenet models list`, `pull` | Show which pinned base models are downloaded and their sizes, or download one |
| `tenet profile validate` | Check a profile's references and strengths |
| `tenet quant-parity prepare`, `reference`, `measure`, `ingest`, `skip`, `report` | Check steering on [quantized bases](quantization.md) |
| `tenet recover` | Recover weight edits as a steering file |
| `tenet serve` | Serve OpenAI-compatible chat on Transformers |
| `tenet serve-vllm` | Serve OpenAI-compatible chat on pinned vLLM |
| `tenet tune sweep`, `set`, `auto`, `reset` | Write a re-tuned copy of a steering file |
| `tenet version` | Show the installed version |

## Exit codes

| Code | Meaning |
|---|---|
| 0 | ok |
| 1 | failure |
| 2 | usage |
| 3 | validation failed |
| 4 | base-binding mismatch |
| 5 | unavailable (missing extra, device or network) |
| 6 | hard constraint failed |
