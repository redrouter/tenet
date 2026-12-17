# Serving steering files

Tenet has two OpenAI-compatible servers. Both load one copy of the base weights,
never edit them, and give every request its own mix of steering files.

| | `tenet serve` | `tenet serve-vllm` |
|---|---|---|
| Engine | Transformers, one request at a time | vLLM 0.32.0 (pinned), batched |
| Use | playground, reference numerics | serving |
| Operations | all eight types, gates, phases, roles | add, ablate (with a separate write basis), clamp and affine at `resid_pre:0` and `resid_post:L`; anything else is refused at load |
| Install | the `app` extra | a separate vLLM environment (below) |

Both read one folder of steering files (`*.tenet.safetensors`) and profiles
(`*.json`), and share the request grammar, the registry and the
`X-Tenet-Stack` disclosure header. Throughput and latency are not yet measured.

## `tenet serve`

```sh
pip install 'tenet-steer[app]'
tenet serve --model qwen3.5-4b --files ./steering --token "$TENET_TOKEN"
```

| Flag | Default | Meaning |
|---|---|---|
| `--model` | required | Registered model name or repository id |
| `--files` | required | Folder of steering files and profiles |
| `--host`, `--port` | `127.0.0.1`, `8000` | Bind address |
| `--token` | none | Require `Authorization: Bearer <token>` on every route |
| `--device` | auto | `auto`, `cpu`, `mps`, `cuda` or `cuda:N` |
| `--max-files` | 4 | Most steering files in one request's stack |
| `--max-registered` | unlimited | Most files and profiles registered at once |

Every steering file must bind to the loaded base, and every profile's file
digests must match the files beside it, or startup fails with exit 3.

Endpoints:

- `GET /v1/models`: the base plus `base+name` for each registered name.
- `POST /v1/chat/completions`: streaming (SSE) and non-streaming. `n` must be 1;
  `temperature` defaults to 0 and `max_tokens` to 64. Thinking text is returned
  in `reasoning_content`. Tool calls work for the Qwen3 and Qwen3.5 families.
  Unknown fields are rejected.
- `POST /tenet/registry/load` and `DELETE /tenet/registry/{alias}`: add or
  remove a file at run time.

Responses carry the `X-Tenet-Stack` header and a `tenet` report with the stack
and seed. The server uses one worker thread and logs no prompts.

`tenet app --model M --files DIR` serves the same `/v1` API in the web app.
Open **Try** to compare replies. Omit `--files` to serve workspace files. New
files are added when you open them in **Try**, or with `POST /api/engine/reload-files`.

On POSIX, a parent process can bind and listen on a TCP socket, then launch
`tenet app --fd FD` with that descriptor inherited (Python's `pass_fds`).
Keep the listener open until the child starts to avoid a race for the port.
The socket's IP must match `--host` (default `127.0.0.1`) and the usual token
rules apply. The app takes its port from the socket and rejects a simultaneous
`--port`.

## Choosing steering per request

Each steering file is registered under its file name without the suffix; a
profile is registered under its `name`.

- In the model name, so any OpenAI client works:
  `qwen3.5-4b+refusal-general@0.8+uppercase`. Strength defaults to 1 and is a
  multiplier, clamped to each operation's declared range. At most `--max-files`
  files after profile expansion.
- Or in the request body, but not both:
  `"tenet": {"stack": [{"file": "uppercase", "strength": 0.8}], "force": false}`.
- The plain base name runs unsteered. On `tenet serve-vllm`, `GET /v1/models`
  lists the base only for now.
- `X-Tenet-Stack` names each file, its behavior digest and effective strengths,
  plus counts of clamps, forced strengths and downgrades.

## `tenet serve-vllm`

vLLM 0.32.0 pins `transformers<5.20`, while Tenet pins 5.27.0, so vLLM gets its
own environment with Tenet installed without its dependencies:

```sh
uv venv -p 3.12 .venv-vllm
uv pip install -p .venv-vllm --torch-backend cu129 \
  "vllm @ https://wheels.vllm.ai/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl"
uv pip install -p .venv-vllm --no-deps tenet-steer
.venv-vllm/bin/tenet serve-vllm --model qwen3.5-4b --files ./steering --token "$TENET_TOKEN" -- --max-model-len 8192
```

Why 0.32.0: it is the newest release with a CUDA 12 build (`+cu129`) and it has
the `qwen3_5` model; 0.33.0 to 0.35.0 (current on 2026-12-09) publish CUDA 13
builds only, which need driver 580 or newer. The plugin refuses any other vLLM
version.

Arguments after `--` go to `vllm serve`. `--dry-run --json` prints the command
and environment without starting vLLM. Exit codes: 0 ok, 2 usage, 3 validation
(unknown model, unreadable files), 5 vLLM missing or exited with an error.

- `--max-stacks 8`: distinct steered stacks running at once. A request that
  would add another gets HTTP 429 and can retry; unsteered requests and requests
  joining a running stack are never refused for this. `--max-num-seqs` is
  bounded to twice this value. More than one API server is refused.
- `--max-files 4`: files per request after profile expansion.
- `--token`: bearer token for every API path (passed to vLLM as `VLLM_API_KEY`).

Limits per stack: up to 4 operations per site after composition, rank 4 per
operation and 4 distinct position rules; larger stacks are refused at startup or
request time. Every file and profile in the folder is checked at startup, and
the server refuses to start if one cannot run. Hot loading is not available on
the vLLM server: add the file and restart.

Refused at load, by name, rather than downgraded: gates, phase and role
selection, `phase_token_index` schedules, the `resid_norm_rel_live` unit, sites
other than `resid_pre:0` and `resid_post:L`, speculative decoding, and tensor or
pipeline parallelism. Serve those with `tenet serve`.

### How the plugin works

The plugin is the `vllm.general_plugins` entry point
`tenet.serve.vllm.runtime:register`, inactive unless `tenet serve-vllm` (or the
conformance test) sets `TENET_VLLM_CONFIG`.

- **Forward pass.** Each configured site holds float32 tables shaped
  `[stages, slots x rank, d_model]` on the GPU. Every operation is one stage,
  applied to the full residual in the composed order (projections, then affine,
  then the summed additions). The graph's shape depends on capacity only, so
  torch.compile and CUDA graphs stay valid while files load and unload.
- **Mixed batches.** Each step, the model runner gives each distinct stack in
  the batch a slot and fills a per-token factor row from the selector mask and
  schedule, computed with the same functions as the Transformers backend. An
  unsteered row gets an exact zero edit, but the table operations still run on
  it, so unsteered serving has extra compute cost.
- **Prefix cache.** A steered request's `cache_salt` hashes its full steering
  payload and any client salt, so its cache blocks are never shared with another
  stack or with unsteered requests.
- **Trust.** The middleware signs the stack it forwards; vLLM's input processor
  refuses an unsigned or forged one. The worker snapshots validated files at
  startup by behavior digest and never reads files per request.
- **Compile cache.** `VLLM_DISABLE_COMPILE_CACHE=1` is required (unless eager):
  a graph cached without the plugin would drop steering silently.

### Conformance

`tests/conformance/` runs one specification on both backends: benign prompts,
one file per supported operation kind, a three-file stack and the unsteered
baseline. vLLM decodes every case greedily for 64 tokens in one mixed batch; the
Transformers backend scores the same tokens teacher-forced. Every case must
agree on at least 60 of 64 greedy steps, and log-prob differences on tokens the
reference gives at least 1% are asserted at most 1.0 nats. Negative controls
(75% strength, a dropped reference mean, a one-step schedule shift) must fail
the same rule. GPU conformance remains unverified.

```sh
TENET_RUN_MODEL_TESTS=1 TENET_VLLM_PYTHON=.venv-vllm/bin/python \
TENET_CONFORMANCE_OUT=conformance.json python -m pytest -q tests/conformance
```

## RedRouter benchmarks against a server

```sh
tenet bench red --endpoint http://127.0.0.1:8000/v1 --model qwen3.5-4b+uppercase --json
```

`tenet bench red` and `tenet bench blue` run the pinned RedRouter Benchmarks
commit `16bb4bde94f166bcd5d4319f9b5b3fdc9598e27b` against either server
(temperature 0, seed 0, `max_tokens` 8000). These are playground runs, distinct
from leaderboard runs. Red's judged refusal is reported as "not judged" from the
CLI, which passes no judge. Raw replies and runner diagnostics stay inside
`sealed/`.

For GPU hosts and containers, see [compute.md](compute.md).
