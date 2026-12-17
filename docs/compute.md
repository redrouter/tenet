# Compute

Tenet runs on your own hardware, in your own account. The project never holds
your cloud API keys.

## Choosing a device

`--device auto` (the default) selects the first visible CUDA GPU, then Apple
MPS, then CPU. Select `cpu`, `mps`, `cuda` (the current CUDA GPU), or `cuda:N`
for a specific zero-based visible GPU index. An explicit device must exist or
the command exits 5. You can also set `CUDA_VISIBLE_DEVICES` before launch to
limit or reorder the GPUs PyTorch sees. GPU precision defaults to bf16 and CPU
to fp32. Tenet never silently falls back to fp16.

In **Compute**, load, switch or unload a model while the app runs.
Switching frees the previous model first. To load one at startup, use
`tenet app --model MODEL --device DEVICE`. At run time, `POST /api/engine/load`
requires `confirm_download` for uncached models.

`tenet models list` works offline. It checks the files and byte sizes in the
[pinned runtime file list](../tenet/engine/runtime_files.py). A missing tokenizer
or weight shard makes the snapshot incomplete. Repository documentation and
alternate weight formats do not count toward the download size.

`tenet models pull NAME` downloads those files and reports progress on stderr.
Commands that would download a base print its size to stderr first.
The memory estimate uses the pinned parameter count at the auto device's default
precision, multiplied by 1.2. Fit compares that estimate with total device memory.
Other processes and long contexts can still exhaust memory.

Run one model process at a time. Inspect device names and memory in `tenet doctor` or `GET /api/devices`.
The doctor JSON includes these readings under `device_inventory`. MPS reports
the recommended working-set limit. Unknown counters are null.

The configuration the templates target is a 24 GB NVIDIA GPU for chat and
extraction, and 48 to 80 GB for hill climbs and distillation. These are
requirements, not measured capacity.

## Connecting from another machine

Run `tenet app` on the GPU host. On your computer, run
`ssh -N -L 8001:127.0.0.1:8000 USER@GPU-HOST` and open `http://127.0.0.1:8001`.
The default loopback listener allows this without a token.

A non-loopback `--host` requires a nonempty token. Set `TENET_TOKEN` on
the server or pass `--token`, which takes precedence. A configured token
also applies on loopback.

The browser UI loads first. Select **Enter API token** or go to
**Advanced → Settings**, paste the same value and select **Save token**.
The browser saves it in local storage for that origin and sends it as
`Authorization: Bearer <token>`. Missing or incorrect tokens return 401
on `/api` and mounted `/v1` routes.

## Docker

Install Docker, Compose and the NVIDIA Container Toolkit on an NVIDIA Linux
host. The default CUDA 13 image needs driver 580 or newer; a CUDA 12.9 variant
is available as a build argument. From a checkout:

```sh
docker build -f docker/Dockerfile -t tenet:0.1.0-cu13 .
# Alternative: --build-arg CUDA_FLAVOR=129 -t tenet:0.1.0-cu129
export TENET_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export TENET_APP_INFERENCE=1
export TENET_MODEL=Qwen/Qwen3.5-4B
export TENET_MODEL_REVISION=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
docker compose -f docker/compose.yaml up -d
# Open http://localhost:8080 and enter TENET_TOKEN in Advanced > Settings.
# For a remote GPU host, first forward its loopback port over SSH.
```

For CUDA 12.9, export `CUDA_FLAVOR=129` and Compose selects
`tenet:0.1.0-cu129`. For authenticated chat, set `TENET_APP_INFERENCE=1` and use the app endpoint.
Stock and steered requests share one base. Copy a compatible steering
file into `/workspace/runs/workspace/files` in the runs volume. The separate
`--profile inference` service runs without a token on the Docker network;
Compose does not publish its port. Run one model process. Weights
download at first inference start into the `model-cache` volume; `runs` keeps
jobs and artifacts. Both volumes are local to the host: back them up before
deleting the machine or running `down -v`. No image is published. Build notes
are in [docker/README.md](../docker/README.md).

## Launch templates

The cloud templates have not been launched.

| Target | Quick start from the repository root |
| --- | --- |
| Brev | Use [Compose mode and Secure Link on port 8080](../deploy/brev/README.md) |
| SkyPilot | `sky launch -c tenet deploy/skypilot/tenet.yaml --env TENET_IMAGE --env TENET_MODEL_REVISION --env TENET_TOKEN --env TENET_APP_INFERENCE=1`; use a private image and SSH forward 8080; static checks only, launch untested |
| dstack | Configure image, secrets and volumes in the [task YAML](../deploy/dstack/tenet.dstack.yml); `dstack apply -f deploy/dstack/tenet.dstack.yml` |
| RunPod | Copy the [template fields](../deploy/runpod/template.json) into your own template; set the image and token |
| Lambda | Create a VM; follow the [SSH and Compose steps](../deploy/lambda/README.md) |
| Modal | Set a private image and secret; `modal deploy deploy/modal/app.py`; [proxy auth required](../deploy/modal/README.md) |
| Hugging Face Space | Copy the [Docker Space files](../deploy/hf/README.md) into your own private GPU Space |
| Colab | Open the [notebook](../deploy/colab/quickstart.ipynb); installation and device checks only |
| DGX Spark | [Native arm64 build](../deploy/dgx-spark/README.md), then Compose |
| DigitalOcean | [GPU VM recipe and terms warning](../deploy/digitalocean/README.md) |
| Paperspace | [GPU machine recipe and terms warning](../deploy/paperspace/README.md) |

Single-process RunPod, Modal, dstack and Space templates start the UI and API
only; use the Compose inference profile on a VM for the separate inference
process. Replace local image names with your own private registry reference.
DigitalOcean's and Paperspace's terms may forbid this use: review them before
launch.

## Security and offline use

Compose binds the UI and API to `127.0.0.1:8080` and does not publish
inference. For a remote VM, use `ssh -L 8080:127.0.0.1:8080 <user>@<host>` and
open localhost. `TENET_TOKEN` is required for every app container, including
loopback host publication: the app listens on 0.0.0.0 inside the container.
Set the token in your provider's secrets. RunPod exposes a
public proxy, so fill its token field before launch.

The image disables Hugging Face and vLLM usage telemetry. After the model and
every asset a job needs are downloaded, set `HF_HUB_OFFLINE=1`; missing assets
then fail locally. Kernel Hub assets are fetched on the first online inference
start. A cached checkpoint alone is insufficient. Full offline workflows
and outbound-traffic checks remain untested.
