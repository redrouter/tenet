"""Read pinned Docker Hub manifest sizes without downloading image layers.

Exits 2 when an amd64 base's compressed layer total exceeds --limit-bytes.
These totals are lower bounds for a built image, not unpacked/final sizes.
"""

import argparse
import json
import re
import urllib.request
from pathlib import Path


def inspect(repository, digest):
    token_url = ("https://auth.docker.io/token?service=registry.docker.io&scope=repository:"
                 + repository + ":pull")
    with urllib.request.urlopen(token_url, timeout=30) as response:
        token = json.load(response)["token"]

    def manifest(reference):
        request = urllib.request.Request(
            f"https://registry-1.docker.io/v2/{repository}/manifests/{reference}",
            headers={"Authorization": "Bearer " + token, "Accept": ", ".join((
                "application/vnd.oci.image.index.v1+json",
                "application/vnd.docker.distribution.manifest.list.v2+json",
                "application/vnd.oci.image.manifest.v1+json",
                "application/vnd.docker.distribution.manifest.v2+json"))})
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)

    index = manifest(digest)
    platform = next(m for m in index["manifests"]
                    if m.get("platform") == {"architecture": "amd64", "os": "linux"})
    layers = manifest(platform["digest"])["layers"]
    return {"repository": repository, "index_digest": digest,
            "amd64_digest": platform["digest"],
            "compressed_layer_bytes": sum(layer["size"] for layer in layers),
            "largest_compressed_layer_bytes": max(layer["size"] for layer in layers)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-bytes", type=int, default=2_000_000_000)
    args = parser.parse_args()
    dockerfile = Path(__file__).with_name("Dockerfile").read_text()
    bases = re.findall(r"^FROM (vllm/vllm-openai):[^@]+@(sha256:[0-9a-f]{64})", dockerfile, re.M)
    if not bases:
        raise ValueError("No pinned vLLM bases found in Dockerfile")
    records = [inspect(repo, digest) for repo, digest in bases]
    exceeded = any(row["compressed_layer_bytes"] > args.limit_bytes for row in records)
    print(json.dumps({"limit_bytes": args.limit_bytes, "limit_exceeded": exceeded,
                      "bases": records}, indent=2))
    return 2 if exceeded else 0


if __name__ == "__main__":
    raise SystemExit(main())
