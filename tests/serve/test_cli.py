import json
import socket

import pytest

from tenet.cli.main import main
from tenet.testing import tiny_loaded


@pytest.mark.parametrize("busy", [False, True])
def test_startup_json_after_bind_and_failure(monkeypatch, tmp_path, capfd, busy):
    import uvicorn

    from tenet.engine import load

    loaded = tiny_loaded()
    monkeypatch.setattr(load, "load_model", lambda *a, **kw: loaded)
    calls = []
    # Keep the real startup/bind path; end the server immediately after startup.
    async def main_loop(server):
        calls.append((server.config.host, server.config.port))
        assert server.started
    monkeypatch.setattr(uvicorn.Server, "main_loop", main_loop)
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        port = occupied.getsockname()[1]
        if busy:
            occupied.listen()
        else:
            occupied.close()
        code = main(["serve", "--model", "tiny-qwen3", "--files", str(tmp_path),
                     "--port", str(port), "--token", "private-token", "--json"])
    output = capfd.readouterr()
    assert "private-token" not in output.out + output.err
    if busy:
        assert code == 5 and '"event": "startup"' not in output.err
        assert json.loads(output.out)["error"]["code"] == "unavailable"
        assert not calls
    else:
        assert code == 0
        startup = next(json.loads(line) for line in output.err.splitlines() if line.startswith("{"))
        assert startup["event"] == "startup" and startup["authenticated"] is True
        assert startup["host"] == "127.0.0.1"
        assert json.loads(output.out)["data"]["model"] == loaded.spec.name
        assert calls == [("127.0.0.1", port)]
