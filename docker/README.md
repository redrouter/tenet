# Container build and runtime contract

No Tenet image has been published. Tags below are local tags, not registry claims.
Run from the repository root (Docker + BuildKit, NVIDIA Container Toolkit on host):

```sh
docker build -f docker/Dockerfile --build-arg CUDA_FLAVOR=13 -t tenet:0.1.0-cu13 .
docker build -f docker/Dockerfile --build-arg CUDA_FLAVOR=129 -t tenet:0.1.0-cu129 .
export TENET_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
export TENET_MODEL_REVISION=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
docker compose -f docker/compose.yaml up -d
```

For CUDA 12.9, set `CUDA_FLAVOR=129`; Compose derives the matching local tag.
Default CUDA 13 requires host driver 580 or newer. CUDA 12.9 still requires a
compatible NVIDIA driver; check the provider's driver before selecting it.
Build multi-architecture variants with `docker buildx build --platform
linux/amd64,linux/arm64 ...` when qualifying a private release. Push both tags
only to your own private registry, then set `TENET_IMAGE` to its
exact tag or digest in each template. The project publishes no images.

The `package` target ends after package installation for CPU-host build checks
(`docker build --target package ...`); it still downloads the CUDA base, but
executes no GPU work and loads no weights. Upstream digests are multiarch indexes,
verified via the Docker Registry API on 2026-12-09; see Dockerfile. vLLM is 0.29.0
in both flavors. The Node build image is also digest-pinned. No EasySteer code is
included. The package installer constrains torch to the base's installed CUDA
version and rejects dependency errors introduced by installation. Existing
upstream dependency warnings are recorded and printed explicitly. GPU execution on arm64 remains untested.

## CLI and model startup

The entrypoint supports `app`, `serve` and `doctor` (for example,
`docker run --rm --gpus all tenet:0.1.0-cu13 doctor --json`). Additional arguments pass to the
CLI. `app` starts UI/API without weights by default. For the first-chat path,
copy a compatible benign steering file into the runs volume at
`/workspace/runs/workspace/files/`, then start **one** model process:

```sh
export TENET_APP_INFERENCE=1
docker compose -f docker/compose.yaml up -d app
# From the client machine:
ssh -N -L 8080:127.0.0.1:8080 <user>@<gpu-host>
```

Open localhost:8080, enter TENET_TOKEN in Settings, then choose the base and a
file in Workbench. The app mounts the Transformers server at `/v1` on the same
origin and shares one base across stock and steered chat. There is no second
inference service to connect. Keep the token out of URLs, logs and shell tracing.
`TENET_APP_INFERENCE` accepts only `0` (disabled) or `1` (enabled). Do not enable app inference and
the separate inference profile together on a memory-constrained GPU.

For standalone OpenAI serving, the optional `inference` profile starts
`tenet serve --model <registered-name> --files <directory>` internally on 8080.
Compose never publishes that port. The serve CLI currently has no environment
token support, so keep this service private. Clients on that Docker network can
reach it without a token; the app uses its own mounted server instead. The
shipped `--profile inference` service runs without a token.

Both modes validate TENET_MODEL and TENET_MODEL_REVISION against the model
registry before loading. Neither CLI accepts `--revision`; the engine itself
loads the registry's exact revision. The adapter prefetches a complete
checkpoint snapshot with HF progress because binding requires complete local
resolution with recent Hugging Face Hub versions. For standalone `serve` only,
`TENET_FILES_DIR` can override the default persistent runs/workspace/files
registry directory. App inference uses the shared workspace (including
`TENET_WORKSPACE_DIR` overrides), skipping incompatible files independently.
`HF_HUB_OFFLINE=1` keeps model resolution local.

Both processes see `/workspace/runs` and `/workspace/cache`. Named volumes
initialize from directories owned by uid 1000. Bind mounts/provider volumes must
be writable by uid/gid 1000; startup checks this before downloading. Initialize
provider volumes from a root maintenance shell with
`mkdir -p /workspace/runs /workspace/cache && chown -R 1000:1000 /workspace/runs /workspace/cache`.
Back up runs before deleting volumes or instances.

TENET_TOKEN is required for the app, including loopback host publications:
the container itself listens on 0.0.0.0 and the CLI requires a token there.
TENET_ALLOW_NO_TOKEN cannot bypass this. The app token stays in the environment.
Keep host publication on localhost and use SSH forwarding or a login-protected
provider proxy. API and mounted inference requests without the token return 401;
the static UI can load before the token is entered. Verify provider hostnames
before using a cloud proxy.

## Choosing a runtime

The Compose inference service runs without a token. For authenticated chat,
set `TENET_APP_INFERENCE=1` and use the app endpoint. vLLM inference remains untested.
The full images retain the pinned upstream vLLM environment and CUDA compiler.

For app/Transformers serving without vLLM, an optional CUDA 13 runtime is smaller:

```sh
docker build -f docker/Dockerfile.transformers -t tenet:0.1.0-transformers-cu13 .
export TENET_IMAGE=tenet:0.1.0-transformers-cu13
# Set the token/revision and TENET_APP_INFERENCE=1 as above.
docker compose -f docker/compose.yaml up --no-build -d app
```

Compose always builds `docker/Dockerfile`. Build this optional runtime with
`docker build` as above and always start it with `--no-build`; otherwise Compose
can tag the full vLLM image with the optional runtime name.

Its pinned NVIDIA runtime base and CUDA torch retain GPU inference. It includes
the same Tenet extras but omits vLLM, FlashInfer bundles and the CUDA compiler;
use the full Dockerfile for vLLM or CUDA development. No smaller CUDA 12.9 image
or arm64 GPU variant was qualified.

After caching all required model, tokenizer, judge and dataset assets, set
`HF_HUB_OFFLINE=1` and use the same volumes/revision. Missing assets fail rather
than reaching out to download. Kernel Hub assets are fetched on the first online
inference start; a cached checkpoint alone is not enough, and offline
startup may print publisher-trust warnings. Disable network
egress at the host for a strict isolation check; telemetry is disabled through the image's HF/vLLM opt-out envs.
Optional remote providers and leaderboard submission require a network and
explicit configuration. Offline job coverage and absence of outbound traffic
still require runtime qualification.
