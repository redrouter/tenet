"""Build release archives with the compiled UI. Requires Node/npm and uv.

The sdist carries the staged assets too, so rebuilding its wheel needs no Node.
Run from any directory with: python tools/build_release.py
"""

import json
import shutil
import subprocess
from pathlib import Path


def write_licences(web, staged):
    """Include full notices for every installed production dependency, including nested ones."""
    result = subprocess.run(
        ["npm", "ls", "--omit=dev", "--all", "--json", "--long"],
        cwd=web, check=True, capture_output=True, text=True,
    )
    notices, seen = [], set()

    def visit(tree):
        for name, package in sorted(tree.get("dependencies", {}).items()):
            directory = Path(package["path"]).resolve()
            if not directory.is_relative_to((web / "node_modules").resolve()):
                raise SystemExit(f"Dependency outside node_modules: {name}")
            identity = (name, package["version"], directory)
            if identity not in seen:
                seen.add(identity)
                licences = sorted(p for p in directory.iterdir() if p.is_file()
                                  and p.name.lower().startswith(("license", "licence")))
                if not licences:
                    raise SystemExit(f"Missing licence text for {name}@{package['version']}")
                notices.append(f"{name}@{package['version']}\n" + "\n".join(
                    p.read_text(encoding="utf-8") for p in licences))
                visit(package)

    visit(json.loads(result.stdout))
    if not notices:
        raise SystemExit("No production dependency licences found")
    (staged / "THIRD_PARTY_LICENSES.txt").write_text(
        "Bundled web UI dependency notices\n\n" + "\n\n".join(notices), encoding="utf-8")


def main():
    root = Path(__file__).resolve().parents[1]
    web = root / "web"
    staged = root / "tenet" / "app" / "dist"
    # Never let an unsuccessful build leave old assets available for packaging.
    shutil.rmtree(staged, ignore_errors=True)
    subprocess.run(["npm", "ci"], cwd=web, check=True)
    subprocess.run(["npm", "run", "build"], cwd=web, check=True)
    dist = web / "dist"
    if not (dist / "index.html").is_file():
        raise SystemExit("Frontend build did not produce web/dist/index.html")
    if any(p.suffix == ".map" or "node_modules" in p.parts for p in dist.rglob("*")):
        raise SystemExit("Frontend build must not contain source maps or node_modules")
    shutil.copytree(dist, staged)
    write_licences(web, staged)
    subprocess.run(["uv", "build"], cwd=root, check=True)


if __name__ == "__main__":
    main()
