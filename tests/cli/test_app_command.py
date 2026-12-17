import json
import socket

import pytest

from tenet.cli.main import main


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.2", "example.test"])
def test_nonlocal_requires_token(host, capsys):
    assert main(["app", "--host", host, "--json"]) == 2
    assert "token" in json.loads(capsys.readouterr().out)["error"]["message"]


@pytest.mark.parametrize("port", ["0", "-1", "65536"])
def test_invalid_ports(port, capsys):
    assert main(["app", "--port", port, "--json"]) == 2
    assert not json.loads(capsys.readouterr().out)["ok"]


def test_launcher(tmp_path, monkeypatch, capsys):
    import uvicorn

    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    assert main(["app", "--workspace", str(tmp_path / "workspace"),
                 "--runs", str(tmp_path / "runs"), "--port", "8123"]) == 0
    assert capsys.readouterr().out.strip() == "http://127.0.0.1:8123"
    app, kwargs = calls.pop()
    assert kwargs == {"host": "127.0.0.1", "port": 8123}
    assert app.state.workspace.root == tmp_path / "workspace"
    assert not app.state.workspace.root.exists()
    assert main(["app", "--host", "0.0.0.0", "--token", "secret", "--workspace",
                 str(tmp_path / "workspace"), "--quiet"]) == 0
    assert capsys.readouterr().out == ""
    assert calls[-1][1]["host"] == "0.0.0.0"


def test_json_startup_is_explicitly_unavailable(capsys):
    assert main(["app", "--json"]) == 5
    document = json.loads(capsys.readouterr().out)
    assert document["error"]["code"] == "unavailable"
    assert "startup" in document["error"]["message"]


def test_container_environment(tmp_path, monkeypatch, capsys):
    import uvicorn

    monkeypatch.setenv('TENET_RUNS_DIR', str(tmp_path / 'persistent'))
    monkeypatch.setenv('TENET_TOKEN', 'private-env-token')
    apps = []
    monkeypatch.setattr(uvicorn, 'run', lambda app, **kwargs: apps.append(app))
    assert main(['app', '--host', '0.0.0.0', '--workers', '2', '--quiet']) == 0
    assert apps[0].state.workspace.root == tmp_path / 'persistent' / 'workspace'
    assert apps[0].state.jobs.workers == 2
    assert main(['commands', '--json']) == 0
    assert 'private-env-token' not in capsys.readouterr().out


@pytest.mark.parametrize("host", ["0.0.0.0", "::"])
def test_wildcard_browser_url(host, tmp_path, monkeypatch, capsys):
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: None)
    assert main(["app", "--host", host, "--token", "test", "--runs", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "http://127.0.0.1:8000"


def test_inherited_listener_stays_bound_through_startup(tmp_path, monkeypatch, capsys):
    import uvicorn

    observed = []

    async def main_loop(server):
        assert server.started
        observed.append(server.servers[0].sockets[0].getsockname())

    monkeypatch.setattr(uvicorn.Server, "main_loop", main_loop)
    with socket.create_server(("127.0.0.1", 0)) as parent:
        address = parent.getsockname()
        # Keep the parent's listener open so a close-and-rebind cannot work.
        fd = parent.dup().detach()
        assert main(["app", "--fd", str(fd), "--runs", str(tmp_path)]) == 0
        assert observed == [address]
        assert parent.getsockname() == address
        assert capsys.readouterr().out.strip() == f"http://127.0.0.1:{address[1]}"


def test_inherited_listener_return_before_startup(tmp_path, monkeypatch, capsys):
    import uvicorn

    monkeypatch.setattr(uvicorn.Server, "run", lambda self, sockets: None)
    with socket.create_server(("127.0.0.1", 0)) as parent:
        fd = parent.dup().detach()
        assert main(["app", "--fd", str(fd), "--runs", str(tmp_path)]) == 5
    assert "server could not start" in capsys.readouterr().err


def test_inherited_listener_locked_runs_directory(tmp_path, monkeypatch, capsys):
    import fcntl

    import uvicorn

    async def unexpected_loop(server):
        pytest.fail("server started despite the runs directory lock")

    monkeypatch.setattr(uvicorn.Server, "main_loop", unexpected_loop)
    with (tmp_path / ".app.lock").open("a") as lock, socket.create_server(("127.0.0.1", 0)) as parent:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd = parent.dup().detach()
        assert main(["app", "--fd", str(fd), "--runs", str(tmp_path)]) == 5
    assert "server could not start" in capsys.readouterr().err


def test_socket_must_be_bound_and_match_host(capsys, monkeypatch):
    import uvicorn

    def unexpected_start(*args, **kwargs):
        pytest.fail("invalid socket reached Uvicorn")

    monkeypatch.setattr(uvicorn.Server, "run", unexpected_start)
    with socket.socket() as listener:
        args = ["app", "--fd", str(listener.fileno())]
        assert main(args) == 2
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        assert main([*args, "--host", "127.0.0.2"]) == 2
        assert main([*args, "--port", "8123"]) == 2
    assert main(["app", "--fd", "-1"]) == 2
    assert "--fd" in capsys.readouterr().err
