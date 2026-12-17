# syntax=docker/dockerfile:1
ARG CUDA_FLAVOR=13
# Multi-architecture index digests verified against Docker Hub on 2026-12-09.
FROM node:22-bookworm-slim@sha256:bb1bfa8eeb0ecbb463fc52f1b689d147b73f53cc57ab6cf0d22eb27504e27070 AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM vllm/vllm-openai:v0.29.0@sha256:c2914767605584b6d8f45686b82de173ecc99e781897aa3d0a66dacd72c51ae1 AS cuda13
FROM vllm/vllm-openai:v0.29.0-cu129@sha256:7ef5a35d1ef8ce2cf9d671dd91eec6e367c5849262e0362b4d3d4a26be0d87d2 AS cuda129
FROM cuda${CUDA_FLAVOR} AS package
WORKDIR /opt/tenet
COPY pyproject.toml README.md LICENSE ./
COPY tenet/ ./tenet/
COPY docker/check_dependencies.py /opt/tenet/docker/check_dependencies.py
# Keep the CUDA torch build and vLLM ABI from upstream. Resolve package extras
# normally; dependency incompatibility must fail the build, never replace CUDA.
RUN python3 docker/check_dependencies.py record /tmp/base-dependencies.json \
    && python3 -c 'import importlib.metadata as m; print("torch==" + m.version("torch")); print("vllm==0.29.0")' > /tmp/constraints.txt \
    && python3 -m pip install --no-cache-dir -c /tmp/constraints.txt '.[gguf,provider,app,search,eval,distill]' \
    && python3 docker/check_dependencies.py verify /tmp/base-dependencies.json \
    && rm /tmp/constraints.txt /tmp/base-dependencies.json

FROM package AS runtime
RUN mkdir -p /home/tenet /workspace/runs /workspace/cache \
    && chown -R 1000:1000 /home/tenet /workspace
COPY --from=web /web/dist/ /opt/tenet/web/dist/
# The installed app resolves web/dist next to the installed tenet package.
RUN python3 -P -c 'import shutil, tenet; from pathlib import Path; shutil.copytree("/opt/tenet/web/dist", Path(tenet.__file__).resolve().parent.parent / "web/dist", dirs_exist_ok=True)'
COPY docker/entrypoint.py /opt/tenet/docker/entrypoint.py
ENV HOME=/home/tenet \
    HF_HOME=/workspace/cache \
    TENET_RUNS_DIR=/workspace/runs \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DO_NOT_TRACK=1 \
    VLLM_NO_USAGE_STATS=1 \
    SCARF_NO_ANALYTICS=true \
    PYTHONUNBUFFERED=1
USER 1000:1000
WORKDIR /workspace
EXPOSE 8080
ENTRYPOINT ["python3", "/opt/tenet/docker/entrypoint.py"]
CMD ["app"]
