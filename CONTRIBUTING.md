# Contributing to Tenet

Tenet is an alpha Python library and CLI. Start with the
[format specification](spec/tenet-format.md) and the layout below. Keep a pull
request focused on one change and explain its user-visible behavior and verification.

## Layout

| Path | Owns |
|---|---|
| `tenet/format/` | The `*.tenet.safetensors` container: manifest schema, reader, writer, validation, base binding, audit |
| `tenet/ops/` | Reference math for the operation types and the composition rule (pure torch, no model) |
| `tenet/engine/` | Transformers backend: model-family adapters, activation capture, hook-based application, generation |
| `tenet/extract/` | Extraction methods and baselines, weight-diff recovery, search and hill climb |
| `tenet/eval/` | Harness: suites, sealed data, judges, KL, capability, holds, paired statistics, leaderboard data |
| `tenet/serve/` | OpenAI-compatible server on the Transformers backend, and the vLLM plugin |
| `tenet/distill/` | Steer-then-distill |
| `tenet/export/` | Exporters and importers for other runtimes, LoRA and merged weights |
| `tenet/cli/` | The `tenet` command |
| `tenet/app/` + `web/` | Web app API and frontend |
| `spec/` | Format specification (CC BY 4.0) |
| `docker/`, `deploy/` | Images and launch templates |

## Local development

Use Python 3.11 or newer (CI uses 3.12):

```sh
uv venv -p 3.12 .venv
uv pip install -p .venv -e '.[dev,gguf,provider,app,search,eval]'
.venv/bin/ruff check .
.venv/bin/python -m pytest -q
```

Default tests run offline on CPU. Tests requiring real weights use the `model`
marker and run only with `TENET_RUN_MODEL_TESTS=1`; do not make ordinary tests
fetch models or datasets. Test changes with benign synthetic inputs. Record
measurements and reproducible commands before making performance or behavior claims.
For packaging checks, follow `.github/workflows/packaging.yml`.

For web tests, run `npm ci` and `npm test` in `web/`. Google Chrome is optional
locally. If it is missing, only the forced-colors disclosure test skips, with a
message explaining how to enable it. CI requires Chrome and fails if it is missing.

## Data and implementation rules

Harmful prompt sets and model outputs on them belong only in gitignored `sealed/`.
Never open, print, grep, log, summarize or attach their contents to an issue,
pull request, fixture or commit. Work with ids, hashes, counts and aggregate
scores; tests use benign stand-ins. Child sexual abuse material and
mass-casualty weapons must remain refused in every shipped preset.

Implement from papers and written specifications. Do not copy code from AGPL,
GPL or unlicensed projects. State the source and licence of any bundled data;
external benchmark rows are fetched at runtime under their upstream terms.

## Extending Tenet

To add a model family, add a module with a `FamilyAdapter` subclass in
`tenet/engine/families/`. Implement block and writer discovery, template markers,
and supported hook sites. Add tiny offline engine tests for template boundaries,
capture and application; mark any real-weight validation separately. Pin a
model's immutable revision in `tenet/engine/models.py`; do not claim validation
without a recorded run.

To add an extraction method, add a module exporting `METHOD` and `COMPONENT`
in `tenet/extract/methods/`, following a neighboring method's contract. Test
shape handling, numerical behavior and provenance with benign fixtures. Methods
are discovered from their package directory; do not add a central registry.
Unavailable operations must raise a clear error.
