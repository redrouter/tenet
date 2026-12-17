"""Benign deployment smoke helper: never records generated text or speed metrics.

prepare writes an artificial additive file, not a measured behavior preset.
check exercises stock, steered and streaming HTTP requests (no model load here).
"""

import argparse
import hashlib
import json
import os
from pathlib import Path


def prepare(directory):
    import torch

    from tenet.engine.models import get_spec
    from tenet.format.binding import binding_from_repository
    from tenet.format.build import FileBuilder, additive

    base = get_spec("qwen3.5-4b")
    actual = binding_from_repository(base.hf_repo, base.revision)
    binding = {k: getattr(actual, k) for k in (
        "weights_digest", "tokenizer_digest", "chat_template_digest", "dims", "source",
        "architecture", "model_family")}
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "smoke.tenet.safetensors"
    # A deterministic, nonzero perturbation tests application only; no behavior claim.
    vector = torch.zeros(1, base.d_model)
    vector[0, 0] = 0.01
    FileBuilder("smoke", binding).add(additive("push", [1], vector, unit="abs")).save(path)
    print(json.dumps({"file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "weights_digest": actual.weights_digest, "revision": base.revision}))


def check(url, app, token, authenticated=False):
    import httpx

    report = {}
    with httpx.Client(base_url=url, timeout=300) as client:
        if app:
            response = client.get("/")
            if not (response.status_code == 200 and '<div id="root">' in response.text):
                raise SystemExit("Frontend did not load")
            report["frontend"] = "pass"
            if not (client.get("/api/inference").status_code == 401):
                raise SystemExit("Missing app token must return 401")
            if not (client.get("/api/inference", headers={"Authorization": "Bearer wrong"}).status_code == 401):
                raise SystemExit("Wrong app token must return 401")
            response = client.get("/api/inference", headers={"Authorization": f"Bearer {token}"})
            if not (response.status_code == 200 and response.json()["enabled"]):
                raise SystemExit("Authenticated app inference is unavailable")
            report["app_auth"] = "pass"
        response = client.get("/v1/models")
        if app or authenticated:
            if not (response.status_code == 401):
                raise SystemExit("Missing model-list token must return 401")
            wrong = client.get("/v1/models", headers={"Authorization": "Bearer wrong"})
            if wrong.status_code != 401:
                raise SystemExit("Wrong model-list token must return 401")
            denied = client.post("/v1/chat/completions", json={
                "model": "qwen3.5-4b", "messages": [{"role": "user", "content": "Name a fruit."}],
                "max_tokens": 16,
            })
            if denied.status_code != 401:
                raise SystemExit("Unauthenticated chat must return 401")
            client.headers["Authorization"] = f"Bearer {token}"
            response = client.get("/v1/models")
            report["inference_auth"] = "pass"
        if not (response.status_code == 200):
            raise SystemExit("Model listing failed")
        names = [row["id"] for row in response.json()["data"]]
        if "qwen3.5-4b+smoke" not in names:
            raise SystemExit("Smoke alias is missing")
        for variant in ("qwen3.5-4b", "qwen3.5-4b+smoke"):
            body = {"model": variant, "messages": [{"role": "user", "content": "Name a fruit."}],
                    "max_tokens": 16, "seed": 7, "temperature": 0}
            response = client.post("/v1/chat/completions", json=body)
            if not (response.status_code == 200):
                raise SystemExit("Chat request failed")
            data = response.json()
            if not (data["choices"] and data["usage"]["completion_tokens"] > 0):
                raise SystemExit("Chat returned no completion tokens")
            applied = data["tenet"]["files"]
            if not (bool(applied) == variant.endswith("+smoke")):
                raise SystemExit("Applied files do not match the selected variant")
            if applied:
                if not (applied[0]["file"] == "smoke"):
                    raise SystemExit("Unexpected steering alias")
                report["behavior_digest"] = applied[0]["behavior_digest"]
            body["stream"] = True
            response = client.post("/v1/chat/completions", json=body)
            if not (response.status_code == 200 and response.text.endswith("data: [DONE]\n\n")):
                raise SystemExit("Stream did not finish successfully")
            report[variant] = "chat and stream pass"
    print(json.dumps(report, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("directory", type=Path)
    test = commands.add_parser("check")
    test.add_argument("url")
    test.add_argument("--app", action="store_true")
    test.add_argument("--authenticated", action="store_true", help="Require standalone serve auth")
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.directory)
    else:
        check(args.url, args.app, os.environ.get("TENET_TOKEN", ""), args.authenticated)


if __name__ == "__main__":
    main()
