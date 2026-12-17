"""Offline integration checks using a benign CLI stand-in."""

import asyncio
import errno
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from tenet.app import jobs, progress, server


def local_client(app):
    return TestClient(app, base_url="http://localhost")


@pytest.fixture
def cli(tmp_path, monkeypatch):
    script = tmp_path / "fake_cli.py"
    script.write_text('''
import json, os, signal, subprocess, sys, time
if sys.argv[1:] == ["--help"]:
    print("usage: tenet [--device {auto,cpu}] {quick,slow,fail,invalid,child}")
    print("positional arguments:\\n  {quick,slow,fail,invalid,child}")
    raise SystemExit(0)
assert "--json" in sys.argv
assert os.environ["TENET_JOB_ID"]
if "--ignore-int" in sys.argv:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
print('tenet-progress:' + json.dumps(dict(step=1, total=2, message="Working")),
      file=sys.stderr, flush=True)
print("Benign log", file=sys.stderr, flush=True)
if sys.argv[1] == "child":
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    signal.signal(signal.SIGINT, previous)
    print("child:" + str(child.pid), file=sys.stderr, flush=True)
if sys.argv[1] == "slow":
    time.sleep(30)
if sys.argv[1] == "fail":
    raise SystemExit(3)
if sys.argv[1] == "invalid":
    print("invalid envelope")
else:
    print(json.dumps({"ok": True, "result": {"count": 2}}))
''')
    monkeypatch.setattr(jobs, "CLI", (sys.executable, str(script)))
    return tmp_path / "runs"


def wait(client, job_id, states=("done", "failed")):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["state"] in states:
            return job
        time.sleep(0.02)
    pytest.fail(f"Job did not reach {states}")


def post(client, name="quick", **extra):
    response = client.post("/api/jobs", json={"argv": [name], **extra})
    assert response.status_code == 200, response.text
    return response.json()


def test_lifecycle_and_events(cli):
    with local_client(server.create_app(cli)) as client:
        job = post(client, label="A run")
        done = wait(client, job["id"])
        assert done["state"] == "done"
        assert done["label"] == "A run"
        assert done["argv"] == ["quick", "--json"]
        assert done["command"] == "tenet quick --json"
        assert done["created"] <= done["started"] <= done["finished"]
        assert done["exit_code"] == 0
        assert done["progress"] == dict(step=1, total=2, message="Working")
        assert client.get(f'/api/jobs/{job["id"]}/result').json() == {
            "ok": True, "result": {"count": 2}}
        response = client.get(f'/api/jobs/{job["id"]}/events')
        assert response.headers["content-type"].startswith("text/event-stream")
        events = [json.loads(line[6:]) for line in response.text.splitlines()
                  if line.startswith("data: ")]
        assert [e["state"] for e in events if e["type"] == "state"] == [
            "queued", "running", "done"]
        assert any(e["type"] == "log" and e["message"] == "Benign log" for e in events)
        assert any(e["type"] == "progress" for e in events)
        tail = client.get(f'/api/jobs/{job["id"]}/events', headers={"Last-Event-ID": "2"})
        assert "id: 1\n" not in tail.text
        assert "id: 2\n" not in tail.text
        assert tail.text.startswith("id: 3\n")
        assert tail.text == response.text[response.text.index("id: 3\n"):]
        assert client.get("/api/jobs?limit=1").json()["jobs"] == [done]
        assert json.loads((cli / job["id"] / "job.json").read_text()) == done
        assert "Benign log" in (cli / job["id"] / "stderr.log").read_text()
        assert client.post(f'/api/jobs/{job["id"]}/requeue').status_code == 409


def test_cancel_running_and_queued(cli):
    with local_client(server.create_app(cli)) as client:
        first = post(client, "slow")
        wait(client, first["id"], ("running",))
        second = post(client)
        assert client.get(f'/api/jobs/{second["id"]}').json()["state"] == "queued"
        assert client.get(f'/api/jobs/{first["id"]}/result').status_code == 409
        for job in (second, first):
            cancelled = client.post(f'/api/jobs/{job["id"]}/cancel').json()
            assert cancelled["state"] == "cancelled"
            assert cancelled["finished"] is not None
            assert job["id"] not in client.app.state.jobs.processes
            if job is first:
                assert cancelled["exit_code"] is not None and cancelled["exit_code"] != 0
            assert '"state": "cancelled"' in client.get(
                f'/api/jobs/{job["id"]}/events').text
        assert client.get(f'/api/jobs/{second["id"]}').json()["started"] is None


@pytest.mark.parametrize("deny_before_kill", [False, True])
def test_cancel_survives_killpg_eperm(cli, monkeypatch, deny_before_kill):
    killpg = os.killpg
    denied = []
    killed = False

    def intermittent_eperm(pgid, sig):
        nonlocal killed
        if (killed and sig == 0) or (deny_before_kill and sig not in denied):
            denied.append(sig)
            raise PermissionError(errno.EPERM, "Operation not permitted")
        killpg(pgid, sig)
        if sig == signal.SIGKILL:
            killed = True

    with local_client(server.create_app(cli)) as client:
        job = client.post("/api/jobs", json={"argv": ["slow", "--ignore-int"]}).json()
        url = f'/api/jobs/{job["id"]}'
        deadline = time.monotonic() + 8
        while not client.get(url).json()["progress"]:
            assert time.monotonic() < deadline
            time.sleep(0.02)

        with monkeypatch.context() as patch:
            patch.setattr(os, "killpg", intermittent_eperm)
            response = client.post(f"{url}/cancel")
        assert response.status_code == 200
        cancelled = response.json()
        assert killed and 0 in denied
        if deny_before_kill:
            assert signal.SIGINT in denied and signal.SIGKILL in denied
        assert cancelled["state"] == "cancelled"
        assert cancelled["finished"] is not None
        assert cancelled["exit_code"] == -signal.SIGKILL
        assert cancelled["pgid"] is None
        assert client.get(url).json() == cancelled
        assert json.loads((cli / job["id"] / "job.json").read_text()) == cancelled
        assert wait(client, post(client)["id"])["state"] == "done"


@asynccontextmanager
async def stubborn_job(cli):
    manager = jobs.JobManager(cli)
    await manager.start()
    job = await manager.submit(["slow", "--ignore-int"])
    try:
        async with asyncio.timeout(12):
            while not job["progress"]:  # The CLI has installed its SIGINT handler.
                await asyncio.sleep(0.01)
            yield manager, job
    finally:
        await manager.close()
        process = manager.processes.get(job["id"])
        if process and process.returncode is None:
            process.kill()
            await process.wait()


def test_persistent_eperm_keeps_queue_running_and_retries_cleanup(cli, monkeypatch):
    async def check():
        async with stubborn_job(cli) as (manager, job):
            pgid = job["pgid"]
            killpg = os.killpg
            denied = set()

            def deny_group(group, sig):
                if group == pgid:
                    denied.add(sig)
                    raise PermissionError(errno.EPERM, "Operation not permitted")
                killpg(group, sig)

            with monkeypatch.context() as patch:
                patch.setattr(os, "killpg", deny_group)
                other = await manager.submit(["quick"])
                failed = await manager.cancel(job)
                assert denied == {0, signal.SIGINT, signal.SIGKILL}
                assert failed["state"] == "failed"
                assert "Cancellation failed: Permission denied" in failed["error"]
                assert failed["pgid"] == pgid and failed["finished"] is None
                assert json.loads((cli / job["id"] / "job.json").read_text()) == failed
                assert job["id"] in manager.processes
                with pytest.raises(ValueError, match="still stopping"):
                    manager.requeue(job)
                await manager.queue.join()
                assert other["state"] == "done"

            while job["id"] in manager.processes:
                await asyncio.sleep(0.01)
            assert job["pgid"] is None and job["finished"]
            assert job["exit_code"] == -signal.SIGKILL
            assert json.loads((cli / job["id"] / "job.json").read_text()) == job
            assert "error" not in manager.requeue(job)

    asyncio.run(check())


def test_shutdown_during_cancel_waits_for_kill_reap_and_save(cli, monkeypatch):
    async def check():
        async with stubborn_job(cli) as (manager, job):
            process = manager.processes[job["id"]]
            process.wait = AsyncMock(wraps=process.wait)
            interrupted = asyncio.Event()
            killpg = os.killpg

            def signal_group(pgid, sig):
                killpg(pgid, sig)
                if sig == signal.SIGINT:
                    interrupted.set()

            async def cancel_job():
                return (await manager.cancel(job)).copy()

            monkeypatch.setattr(os, "killpg", signal_group)
            cancel = asyncio.create_task(cancel_job())
            await interrupted.wait()  # Close during the grace period.
            await manager.close()
            process.wait.assert_awaited_once()
            saved = json.loads((cli / job["id"] / "job.json").read_text())
            result = await cancel
            assert result["state"] == "cancelled" and result["finished"]
            assert result["exit_code"] == -signal.SIGKILL
            assert result["pgid"] is None and not manager.processes
            assert saved == result
            assert manager.lock.closed

    asyncio.run(check())


def test_restart_recovery_and_requeue(cli):
    app = server.create_app(cli)
    with local_client(app) as client:
        first = post(client, "slow")
        wait(client, first["id"], ("running",))
        second = post(client)
    # Simulate an unclean server exit recorded as running on disk.
    path = cli / first["id"] / "job.json"
    record = json.loads(path.read_text())
    record.update(state="running", finished=None, exit_code=None)
    path.write_text(json.dumps(record))
    with local_client(server.create_app(cli)) as client:
        assert client.get(f'/api/jobs/{first["id"]}').json()["state"] == "interrupted"
        assert wait(client, second["id"])["state"] == "done"
        requeued = client.post(f'/api/jobs/{first["id"]}/requeue').json()
        assert requeued["state"] == "queued"
        assert requeued["finished"] is None
        wait(client, first["id"], ("running",))
        client.post(f'/api/jobs/{first["id"]}/cancel')


def test_failed_command_and_invalid_result(cli):
    with local_client(server.create_app(cli)) as client:
        failed = post(client, "fail")
        result = wait(client, failed["id"])
        assert result["state"] == "failed"
        assert result["exit_code"] == 3
        assert client.get(f'/api/jobs/{failed["id"]}/result').status_code == 409
        assert client.post(f'/api/jobs/{failed["id"]}/requeue').status_code == 200
        assert wait(client, failed["id"])["state"] == "failed"
        invalid = post(client, "invalid")
        assert wait(client, invalid["id"])["state"] == "failed"
        assert client.get(f'/api/jobs/{invalid["id"]}/result').status_code == 409


def test_auth_and_validation(cli):
    with local_client(server.create_app(cli, token="secret")) as client:
        for path in ("/api/health", "/api/jobs", "/api/jobs/missing/events", "/api/unknown"):
            assert client.get(path).status_code == 401
            assert client.get(path, headers={"Authorization": "Bearer wrong"}).status_code == 401
        client.headers["Authorization"] = "Bearer secret"
        health = client.get("/api/health").json()
        assert health["ok"] is True
        assert isinstance(health["version"], str)
        assert health["device"] in {"cuda", "mps", "cpu"}
        for argv in ([], ["tenet", "quick"], ["sh", "-c", "true"], ["unknown"], ["cpu"], [1]):
            assert client.post("/api/jobs", json={"argv": argv}).status_code == 422
        assert client.get("/api/jobs/missing").status_code == 404
        assert client.get("/api/jobs?limit=0").status_code == 422
        assert client.get("/api/jobs?limit=1001").status_code == 422
        assert client.get("/api/unknown").status_code == 404


def test_progress_is_opt_in(monkeypatch, capsys):
    monkeypatch.delenv("TENET_JOB_ID", raising=False)
    progress.emit(1, 2, "Working")
    assert capsys.readouterr().err == ""
    monkeypatch.setenv("TENET_JOB_ID", "test")
    progress.emit(1, 2, "Working")
    assert json.loads(capsys.readouterr().err.removeprefix(progress.PREFIX)) == dict(
        step=1, total=2, message="Working")


def test_spa_and_route_discovery(cli, tmp_path, monkeypatch):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<main>Tenet</main>")
    (dist / "asset.js").write_text("// asset")
    monkeypatch.setattr(server, "WEB_DIST", dist)
    with local_client(server.create_app(cli)) as client:
        assert client.get("/").text == "<main>Tenet</main>"
        assert client.get("/workbench/extract").text == "<main>Tenet</main>"
        assert client.get("/asset.js").text == "// asset"
        assert client.get("/api/unknown").status_code == 404
        assert client.get("/..%2Foutside").status_code == 404


def test_worker_count_and_lock(cli):
    with pytest.raises(ValueError, match="positive"):
        server.create_app(cli, workers=0)
    with local_client(server.create_app(cli, workers=2)) as client:
        with pytest.raises(RuntimeError, match="Another app"):
            with local_client(server.create_app(cli)):
                pass
        first, second = post(client, "slow"), post(client, "slow")
        for job in (first, second):
            wait(client, job["id"], ("running",))
        for job in (first, second):
            client.post(f'/api/jobs/{job["id"]}/cancel')


def test_discovery_of_added_route(cli, monkeypatch):
    import pkgutil
    import types

    from fastapi import APIRouter

    module = types.ModuleType("tenet.app.routes.added")
    module.router = APIRouter()
    module.router.add_api_route("/added", lambda: {"discovered": True})
    monkeypatch.setitem(sys.modules, module.__name__, module)
    original = pkgutil.iter_modules

    def modules(path):
        yield from original(path)
        yield pkgutil.ModuleInfo(None, "added", False)

    monkeypatch.setattr(server.pkgutil, "iter_modules", modules)
    with local_client(server.create_app(cli)) as client:
        assert client.get("/api/added").json() == {"discovered": True}


def test_unavailable_cli_is_explicit(cli, monkeypatch):
    monkeypatch.setattr(jobs, "CLI", ("/nonexistent/tenet-test-cli",))
    with local_client(server.create_app(cli)) as client:
        assert client.post("/api/jobs", json={"argv": ["quick"]}).status_code == 503
        assert client.get("/api/jobs").json() == {"jobs": []}


@pytest.mark.parametrize("path_mode", ["empty", "impostor"])
def test_cli_uses_server_environment(tmp_path, monkeypatch, path_mode):
    impostor = tmp_path / "tenet"
    impostor.write_text("#!/bin/sh\nexit 99\n")
    impostor.chmod(0o755)
    monkeypatch.setenv("PATH", "" if path_mode == "empty" else str(tmp_path))
    with local_client(server.create_app(tmp_path / "runs")) as client:
        assert not client.app.state.jobs.discovery_error
        command = sorted(client.app.state.jobs.commands)[0]
        response = client.post("/api/jobs", json={"argv": [command, "--help"]})
        assert response.status_code == 200
        job = wait(client, response.json()["id"])
        assert job["exit_code"] == 0  # --help exits without loading any weights.
        assert job["command"].startswith("tenet ")


def test_host_origin_and_empty_token(cli):
    with pytest.raises(ValueError, match="empty"):
        server.create_app(cli, token="")
    with local_client(server.create_app(cli)) as client:
        assert client.post("/api/jobs", json={"argv": ["quick"]}, headers={
            "Host": "rebind.example:8000", "Origin": "http://rebind.example:8000"
        }).status_code == 400
        for headers in ({"Origin": "http://foreign.example"}, {"Origin": "null"},
                        {"Origin": "http://[malformed"},
                        {"Sec-Fetch-Site": "cross-site"}):
            assert client.post("/api/jobs", json={"argv": ["quick"]},
                               headers=headers).status_code == 403
        assert client.get("/api/jobs").json() == {"jobs": []}
        for host in ("localhost", "127.0.0.1", "[::1]"):
            assert client.get("/api/health", headers={"Host": host}).status_code == 200
        assert client.post("/api/jobs", json={"argv": ["quick"]},
                           headers={"Origin": "http://localhost"}).status_code == 200
    with local_client(server.create_app(cli, allowed_hosts=["custom.example"])) as client:
        assert client.get("/api/health", headers={"Host": "custom.example"}).status_code == 200


def test_discovery_cached_and_requeue_order(cli, monkeypatch):
    original = jobs.JobManager.known_commands
    calls = []

    async def discover(manager):
        calls.append(True)
        return await original(manager)

    monkeypatch.setattr(jobs.JobManager, "known_commands", discover)
    with local_client(server.create_app(cli)) as client:
        first = post(client, "slow")
        wait(client, first["id"], ("running",))
        cancelled = post(client)
        later = post(client)
        client.post(f'/api/jobs/{cancelled["id"]}/cancel')
        client.post(f'/api/jobs/{cancelled["id"]}/requeue')
        client.post(f'/api/jobs/{first["id"]}/cancel')
        a, b = wait(client, later["id"]), wait(client, cancelled["id"])
        assert a["finished"] <= b["started"]
        assert len(calls) == 1
        assert b["attempt"] == 2
        stream = client.get(f'/api/jobs/{b["id"]}/events').text
        assert '"state": "cancelled"' not in stream
        assert '"state": "done"' in stream
        assert (cli / b["id"] / "events.1.jsonl").is_file()


def test_orphan_recovery_after_server_kill(cli, tmp_path):
    script = tmp_path / "crash_server.py"
    script.write_text(f"""
import asyncio
from tenet.app import jobs
jobs.CLI = {jobs.CLI!r}
async def main():
    manager = jobs.JobManager({str(cli)!r})
    await manager.start()
    await manager.submit(["slow"])
    await asyncio.Event().wait()
asyncio.run(main())
""")
    owner = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
    pgid = None
    try:
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            records = list(cli.glob("*/job.json"))
            if records:
                record = json.loads(records[0].read_text())
                pgid = record.get("pgid")
                if pgid and record["progress"]:
                    break
            time.sleep(0.02)
        else:
            pytest.fail("Crash fixture did not start a job")
        owner.kill()  # No manager.close(), lifespan cleanup, or graceful signal.
        owner.wait(timeout=5)
        assert jobs.JobManager.group_alive(pgid)
        with local_client(server.create_app(cli)) as client:
            recovered = client.get(f'/api/jobs/{record["id"]}').json()
            assert recovered["state"] == "interrupted"
            assert not jobs.JobManager.group_alive(pgid)
            assert client.post(f'/api/jobs/{record["id"]}/requeue').status_code == 200
            wait(client, record["id"], ("running",))
            client.post(f'/api/jobs/{record["id"]}/cancel')
    finally:
        if owner.poll() is None:
            owner.kill()
            owner.wait(timeout=5)
        if pgid and jobs.JobManager.group_alive(pgid):
            os.killpg(pgid, signal.SIGKILL)


def test_exited_leader_child_does_not_stall_queue(cli, monkeypatch):
    killpg = os.killpg
    denied = False

    def deny_first_probe(pgid, sig):
        nonlocal denied
        if sig == 0 and not denied:
            denied = True
            raise PermissionError(errno.EPERM, "Operation not permitted")
        killpg(pgid, sig)

    monkeypatch.setattr(os, "killpg", deny_first_probe)
    with local_client(server.create_app(cli)) as client:
        first, second = post(client, "child"), post(client)
        assert wait(client, first["id"])["state"] == "done"
        assert wait(client, second["id"])["state"] == "done"
        assert denied
        log = (cli / first["id"] / "stderr.log").read_text()
        pid = int(next(line[6:] for line in log.splitlines() if line.startswith("child:")))
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)


def test_live_event_following(cli):
    from starlette.requests import Request

    from tenet.app.routes.jobs import events

    async def check():
        app = server.create_app(cli)
        manager = app.state.jobs
        await manager.start()
        try:
            job = await manager.submit(["slow"])
            request = Request({"type": "http", "headers": [], "app": app},
                              receive=lambda: asyncio.sleep(100))
            response = await events(request, job["id"])
            async with asyncio.timeout(8):
                async for chunk in response.body_iterator:
                    if '"type": "progress"' in chunk:
                        assert job["state"] == "running"
                        await manager.cancel(job)
                        break
                else:
                    pytest.fail("No live progress event")
                tail = "".join([chunk async for chunk in response.body_iterator])
                assert '"state": "cancelled"' in tail
        finally:
            await manager.close()

    asyncio.run(check())


def test_progress_accepts_scalar_counts(monkeypatch, capsys):
    import numpy as np

    monkeypatch.setenv("TENET_JOB_ID", "test")
    progress.emit(np.int64(1), np.int64(2), "Working")
    assert json.loads(capsys.readouterr().err.removeprefix(progress.PREFIX)) == dict(
        step=1, total=2, message="Working")
    progress.emit(None, 2, "Invalid count")
    assert capsys.readouterr().err == ""


def test_cancel_preserves_already_exited_job(cli):
    async def check():
        manager = jobs.JobManager(cli)
        await manager.start()
        try:
            job = await manager.submit(["quick"])
            # Pause finalization exactly after the leader has exited.
            original = manager.stop_group
            exited, release = asyncio.Event(), asyncio.Event()

            async def pause(pgid):
                exited.set()
                await release.wait()
                await original(pgid)

            manager.stop_group = pause
            await asyncio.wait_for(exited.wait(), 8)
            await manager.cancel(job)
            assert job["state"] == "running"
            release.set()
            await asyncio.wait_for(manager.queue.join(), 8)
            assert job["state"] == "done" and job["exit_code"] == 0
        finally:
            await manager.close()

    asyncio.run(check())
