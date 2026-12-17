"""Run with the installed environment's Python, from outside the source tree."""

import http.client
import importlib.metadata
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from importlib.resources import as_file, files
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def smoke_app(cli, env):
    """Exercise the actual installed launcher, without loading any model."""
    with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryFile(mode="w+") as log:
        with socket.create_server(("127.0.0.1", 0)) as listener:
            port = listener.getsockname()[1]
            fd = listener.fileno()
            process = subprocess.Popen(
                [str(cli), "app", "--fd", str(fd)], pass_fds=(fd,), cwd=folder, env=env,
                stdout=log, stderr=log,
            )
        try:
            url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 60
            while True:
                try:
                    with urlopen(url + "/", timeout=2) as response:
                        assert response.status == 200
                        assert response.headers.get_content_type() == "text/html"
                        html = response.read().decode()
                    break
                except (URLError, TimeoutError, ConnectionError, http.client.HTTPException):
                    if process.poll() is not None or time.monotonic() >= deadline:
                        log.seek(0)
                        raise AssertionError(f"Installed app did not start: {log.read()}") from None
                    time.sleep(0.1)
            asset = re.search(r'src="(/assets/[^"/]+-[\w-]+\.js)"', html)
            assert asset, "index.html has no hashed JavaScript asset"
            with urlopen(url + asset[1], timeout=5) as response:
                assert response.status == 200
                assert response.headers.get_content_type() in {
                    "text/javascript", "application/javascript",
                }
                assert response.read(), "empty JavaScript asset"
            print("passed: tenet app HTML and hashed JavaScript (inference off)")
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


def main():
    import tenet

    source = Path(__file__).resolve().parents[2]
    assert not Path(tenet.__file__).resolve().is_relative_to(source), "source import leaked"
    assert not Path.cwd().resolve().is_relative_to(source), "run outside the checkout"
    dist = importlib.metadata.distribution("tenet-steer")
    assert dist.version == tenet.__version__
    cli = Path(sys.executable).parent / "tenet"
    if not cli.is_file():
        cli = shutil.which("tenet")
    assert cli, "installed CLI is absent"
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    env.pop("PYTHONPATH", None)

    def run(*args):
        result = subprocess.run(
            [str(cli), *args, "--json"], env=env, capture_output=True, text=True,
            check=True, timeout=90,
        )
        envelope = json.loads(result.stdout)
        assert envelope["ok"], args
        print(f"passed: tenet {' '.join(args[:2])}")
        return envelope["data"]

    doctor = run("doctor")
    assert doctor["torch"]["version"] and doctor["torch"]["error"] is None
    assert doctor["extras"]["app"]["available"]
    # Check the extra actually imports, rather than only existing as metadata.
    import fastapi
    import uvicorn

    assert fastapi.__version__ and uvicorn.__version__
    commands = run("commands")
    assert {"doctor", "concept list", "file audit"} <= {c["command"] for c in commands}
    concepts = run("concept", "list")
    assert concepts, "bundled concept data is absent"
    from tenet.concepts.registry import list_concepts, list_sets, load_concept, load_set

    assert "uppercase" in list_concepts() and "harmless-en" in list_sets()
    for name in list_concepts():
        load_concept(name)
    for name in list_sets():
        load_set(name)
    examples = files("tenet.format").joinpath("examples")
    for name in ("push.tenet.safetensors", "conditional-cap.tenet.safetensors"):
        with as_file(examples.joinpath(name)) as example:
            assert example.is_file(), "bundled example is absent"
            run("file", "audit", str(example))
    with as_file(examples) as directory:
        run("profile", "validate", str(directory / "profile.json"))
    smoke_app(cli, env)


if __name__ == "__main__":
    main()
