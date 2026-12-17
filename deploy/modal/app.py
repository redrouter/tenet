"""Template only: deploy using your own Modal account and private registry image."""

import os
import subprocess

import modal

# No default registry name: fail clearly until the operator supplies a real image.
image = modal.Image.from_registry(os.environ["TENET_IMAGE"]) if modal.is_local() else None
app = modal.App("tenet", image=image)
runs = modal.Volume.from_name("tenet-runs", create_if_missing=True)
cache = modal.Volume.from_name("tenet-model-cache", create_if_missing=True)


@app.function(
    gpu="L4",
    volumes={"/workspace/runs": runs, "/workspace/cache": cache},
    secrets=[modal.Secret.from_name("tenet")],
    max_containers=1,
    scaledown_window=300,
    timeout=3600,
)
@modal.web_server(8080, startup_timeout=300, requires_proxy_auth=True)
def web():
    subprocess.Popen(["python3", "/opt/tenet/docker/entrypoint.py", "app"])
