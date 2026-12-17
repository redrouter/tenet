<p align="center">
  <a href="https://github.com/redrouter"><img src="https://raw.githubusercontent.com/redrouter/tenet/main/docs/assets/redrouter-logo.svg" alt="RedRouter logo" width="96" height="96"></a>
</p>

<h1 align="center">Tenet</h1>

<p align="center">One model, many behaviors. Build them as small steering files and compare them side by side.</p>

<p align="center">
  <a href="https://github.com/redrouter/tenet/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://github.com/redrouter/tenet/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://github.com/redrouter/tenet/blob/main/LICENSE"><img src="https://img.shields.io/badge/licence-Apache--2.0-blue" alt="Licence: Apache-2.0"></a>
  <a href="https://github.com/redrouter/tenet/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-blue" alt="Python 3.11 or newer"></a>
  <a href="https://github.com/redrouter/tenet/blob/main/README.md#status"><img src="https://img.shields.io/badge/status-alpha-orange" alt="Status: alpha"></a>
</p>

A **steering file** (`*.tenet.safetensors`) holds operations on a model's
activations. Tenet applies them at run time and never edits the weights. You can
extract, inspect, tune, evaluate, serve and export these files from a CLI, a
Python SDK or a local web app. Tenet is maintained by RedRouter.

## Why Tenet

- **Many behaviors, one model.** Keep one copy of the weights and a library of small
  files. Pick, stack or adjust them on each request.
- **Compare side by side.** Put one prompt to the stock model, a system prompt and several
  steering files at once, in the web app.
- **Benchmark post-training methods together.** `tenet eval` runs the stock model, system
  prompts, steering files, LoRA adapters and weight-edited checkpoints through the same tests.
- **Files you can read.** A steering file is data only. It names the one base model
  it fits, lists every operation and records how it was made.
- **Your hardware.** Run on NVIDIA CUDA, Apple MPS or CPU.

## Compare checkpoints

[Compare checkpoint changes](https://github.com/redrouter/tenet/blob/main/docs/diff.md) with `tenet diff`. Inspect sampled
weight differences across public derivatives of the same base without loading a model.

## Install

Use Python 3.11 or newer. The package is `tenet-steer`. The command and
Python import are both `tenet`.

```sh
pip install tenet-steer
tenet doctor
tenet concept list
tenet models list
```

## Quick start

For the web app and `tenet serve`, install the `app` extra. The release
includes the browser UI.

```sh
pip install 'tenet-steer[app]'
tenet app
```

Open `http://127.0.0.1:8000`. Load a model in **Compute**, build a steering
file in **Create**, then compare replies in **Try**. **Library** lists saved
files. Check jobs in **Activity** and open **Advanced** for more tools.

See the [install guide](https://github.com/redrouter/tenet/blob/main/docs/install.md)
for other extras and development from source.

### Serve the example files

Stop the app to free port 8000. The example files come from the repository.

```sh
git clone https://github.com/redrouter/tenet && cd tenet
tenet file audit examples/files/push.tenet.safetensors
```

Now serve a real model with three example files. The first start downloads
Qwen3-1.7B, about 4.1 GB:

```sh
tenet serve --model qwen3-1.7b --files examples/files/qwen3-1.7b
```

In a second terminal, ask the stock model and the steered model the same question:

```sh
for model in qwen3-1.7b qwen3-1.7b+uppercase@1.5; do
  curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d "{\"model\": \"$model\",
         \"messages\": [{\"role\": \"user\", \"content\": \"Name three planets.\"}]}"
done
```

The model name picks the file and its strength, so any OpenAI client works. These
are small example files.

Stop the server before extracting your own file from a bundled concept. The file is written to
`workspace/files/`, and you then choose its strength with `tenet tune sweep`:

```sh
tenet extract --concept uppercase --method easysteer_diffmean \
  --model qwen3-1.7b --out uppercase.tenet.safetensors
```

## What it can do

| Task | Command | Guide |
|---|---|---|
| Extract a file from contrasting prompts, or recover one from an edited checkpoint | `tenet extract`, `tenet recover` | [Extraction](https://github.com/redrouter/tenet/blob/main/docs/extraction.md) |
| Inspect layers and tune strength | `tenet inspect`, `tenet tune` | [Tuning](https://github.com/redrouter/tenet/blob/main/docs/extraction.md#tuning) |
| Evaluate behavior, drift and capability | `tenet eval` | [Evaluation](https://github.com/redrouter/tenet/blob/main/docs/evaluation.md) |
| Serve an OpenAI-compatible API on Transformers or vLLM | `tenet serve`, `tenet serve-vllm` | [Serving](https://github.com/redrouter/tenet/blob/main/docs/serve.md) |
| Convert to and from llama.cpp, EasySteer and other formats | `tenet export`, `tenet import` | [Exports](https://github.com/redrouter/tenet/blob/main/docs/exports.md) |
| Distill a steered model into a LoRA (experimental) | `tenet distill` | [Distillation](https://github.com/redrouter/tenet/blob/main/docs/distillation.md) |

`tenet models list` shows `qwen3.5-4b`, `qwen3-1.7b`, `qwen3-0.6b` and
`ministral-3-3b` at [pinned revisions](https://github.com/redrouter/tenet/blob/main/docs/models.md).

## Status

Tenet 0.1.0 is an alpha, and the file format is a 0.1 draft. Both can change.

## Documentation

- [Changelog](https://github.com/redrouter/tenet/blob/main/CHANGELOG.md)
- [Install](https://github.com/redrouter/tenet/blob/main/docs/install.md), [commands and exit codes](https://github.com/redrouter/tenet/blob/main/docs/cli.md), [hardware and Docker](https://github.com/redrouter/tenet/blob/main/docs/compute.md)
- [File format](https://github.com/redrouter/tenet/blob/main/docs/format.md) and its [specification](https://github.com/redrouter/tenet/blob/main/spec/tenet-format.md)
- [Presets](https://github.com/redrouter/tenet/blob/main/docs/presets.md), [quantized models](https://github.com/redrouter/tenet/blob/main/docs/quantization.md), [leaderboard](https://github.com/redrouter/tenet/blob/main/docs/leaderboard.md)
- [Tenet's extraction method](https://github.com/redrouter/tenet/blob/main/docs/method.md)
- [Quickstart notebook](https://github.com/redrouter/tenet/blob/main/examples/notebooks/quickstart.ipynb) (offline, CPU) and [in-browser demo](https://github.com/redrouter/tenet/blob/main/docs/webgpu-demo.md) (run it locally)

## Responsible use

Tenet is dual-use: the same tools can remove a model's refusals. The project's rule is
that presets it ships keep refusing child sexual abuse material and mass-casualty
weapons. Harmful evaluation data is never stored in this repository. Read
[responsible use](https://github.com/redrouter/tenet/blob/main/docs/responsible-use.md)
before you deploy a steered model.

## Contributing and security

Contributions are welcome. [CONTRIBUTING.md](https://github.com/redrouter/tenet/blob/main/CONTRIBUTING.md)
covers setup, tests and data rules. Report security problems privately, as described
in [SECURITY.md](https://github.com/redrouter/tenet/blob/main/SECURITY.md).

## Licence

Code is [Apache-2.0](https://github.com/redrouter/tenet/blob/main/LICENSE). The file
format specification is [CC BY 4.0](https://github.com/redrouter/tenet/blob/main/spec/LICENSE).
