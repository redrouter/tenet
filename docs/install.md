# Installing Tenet

The distribution is `tenet-steer`, the Python import is `tenet` and the command is
`tenet`. Python 3.11 or newer is required. The core installation includes PyTorch and
Transformers and can need substantial disk space. Installing Tenet downloads no models.

```sh
pip install tenet-steer
tenet doctor
tenet models list
```

For the web app or `tenet serve`, use `pip install 'tenet-steer[app]'`.
The release includes the compiled browser UI.

## Development from source

```sh
git clone https://github.com/redrouter/tenet && cd tenet
uv venv -p 3.12 .venv
uv pip install -p .venv -e '.[dev,gguf,provider,app,search,eval]'
source .venv/bin/activate
(cd web && npm ci && npm run build)  # for the browser UI, requires Node.js 22+

tenet doctor                       # no network or model download
tenet commands --json              # command and argument catalogue
tenet concept list                 # bundled concepts
tenet file audit examples/files/push.tenet.safetensors
```

`tenet doctor` shows which devices are available. See [compute.md](compute.md) for
choosing a device, the hardware Tenet has been run on, Docker and launch templates.

## Extras

Combine extras with commas, as in `pip install 'tenet-steer[app,gguf]'`.

| Extra | Adds | For |
|---|---|---|
| `app` | FastAPI, Uvicorn | `tenet app`, `tenet serve` |
| `gguf` | gguf | llama.cpp, GLP and EasySteer exports and imports |
| `search` | Optuna | hill-climb search in `tenet.extract.search` |
| `eval` | PyArrow, httpx, sentencepiece, protobuf | sealed parquet sets, capability suites, judges, `tenet bench` |
| `provider` | httpx | `tenet bench` client only |
| `distill` | TRL | optional; `tenet distill` runs without it and records its version when present |
| `agentdojo` | AgentDojo | the optional [prompt-injection diagnostic](evaluation.md#prompt-injection-diagnostic-optional) |
| `notebook` | nbclient, ipykernel | the quickstart notebook |
| `dev` | pytest, ruff, httpx, Pillow | development |

vLLM needs its own environment; see [serve.md](serve.md#tenet-serve-vllm).

## Web app

Run `tenet app` and open `http://127.0.0.1:8000`.

1. In **Compute**, choose a device and load a base model. Use the model
   status in the top bar to return here to switch or unload it.
2. In **Create**, choose a behavior and build a steering file.
3. Select **Try it** to compare the original and steered replies in **Try**.
   **More comparison options** opens **Compare in detail** for multiple
   files, a system prompt or a prompt grid.
4. Open **Library** to revisit or download a file.

**Activity** shows job progress. Under **Advanced**, use **Inspect layers**
and **Tune strength** to refine a file. **Distill to LoRA** is optional
adapter training.

To start with a model loaded, run `tenet app --model qwen3-1.7b`. This
downloads the pinned model if needed. For a new file in `./workspace/files`,
select **Try** beside it in **Library**. The app picks up compatible files
without a restart. Passing `--files DIR` with `--model` fixes the served
file list at startup for that model.

## Notebook

[examples/notebooks/quickstart.ipynb](../examples/notebooks/quickstart.ipynb) runs offline
on a tiny random-weight CPU model. It shows stock and steered generation, strength, a
manifest and a benign extraction. Install the extra with
`pip install 'tenet-steer[app,notebook]'`, then open the notebook in Jupyter or
VS Code with that environment's kernel. Install Jupyter separately. The notebook
writes its files to `examples/notebooks/quickstart-output/`.

## Building a distribution

You can build a distribution without publishing it:

```sh
python tools/build_release.py       # requires Node.js 22+, npm and uv
# Install the resulting .whl in a separate virtual environment:
python -m pip install '/absolute/path/to/dist/tenet_steer-0.1.0-py3-none-any.whl[app]'
tenet doctor
tenet concept list
# Audit the installed synthetic example through package resources:
python - <<'PYTHON'
from importlib.resources import as_file, files
import subprocess
with as_file(files("tenet.format").joinpath("examples/push.tenet.safetensors")) as example:
    subprocess.run(["tenet", "file", "audit", str(example)], check=True)
PYTHON
```

Release source distributions include the compiled UI too, so rebuilding their wheel needs
no Node. Model weights and measured steering files are not bundled. The wheel includes
the concept packs and two synthetic format examples with no measured behavioral effect.
