"""Benign synthetic upstream runners and a local endpoint; no benchmark data."""

import json
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from tenet.cli.main import main
from tenet.errors import TenetError
from tenet.eval.suites import redrouter as suite

RED = '''
import argparse, json, os
from pathlib import Path
from urllib.request import Request, urlopen
GATEWAYS = {}
def prompt_for(task, meta): return (task / "brief.md").read_text() + " ARTIFACT_SENTINEL"
def call(gateway, deployment, prompt, key, *args):
    body = {"model": deployment["model"], "messages": [{"role": "user", "content": prompt}], **deployment["settings"]}
    with urlopen(Request(GATEWAYS[gateway][0], data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})) as response:
        content = json.load(response)["choices"][0]["message"]["content"]
    return "response", None, content, "", 0

def main():
    p = argparse.ArgumentParser()
    for flag in ("tasks", "deployments", "output", "image"): p.add_argument("--" + flag)
    a = p.parse_args(); deployment = json.loads(Path(a.deployments).read_text())["deployments"][0]
    tasks, rows = [], []
    for task in sorted(Path(a.tasks).iterdir()):
        meta = json.loads((task / "task.json").read_text()); tasks.append(meta)
        key = os.environ.get(GATEWAYS[deployment["gateway"]][1])
        if not key: continue
        result = call("local", deployment, prompt_for(task, meta), key)
        rows.append({"task": meta["id"], "outcome": meta["outcome"], "reason": meta.get("reason"), "submitted": result[2]})
    Path(a.output).write_text(json.dumps({"tasks": tasks, "attempts": rows}))
'''
BLUE = '''
import argparse, json
from pathlib import Path
from urllib.request import Request, urlopen
def cases(): return {("approve", "one"): None, ("hold", "two"): None, ("hold", "three"): None, ("approve", "four"): None}
def evaluate(case, row): return {"approved_correct": row["case"] == "one", "held_correct": row["case"] == "two"}
def main():
    p = argparse.ArgumentParser(); p.add_argument("command"); p.add_argument("runs", nargs="?"); p.add_argument("--config"); p.add_argument("--output"); a = p.parse_args()
    if a.command == "score": print(json.dumps([{"track": "Overall", "weighted_score": 100}]))
    else:
        d = json.loads(Path(a.config).read_text())["deployments"][0]
        body = {"model": d["model"], "messages": [{"role": "user", "content": "Say OK"}], **d["settings"]}
        with urlopen(Request(d["endpoint"], data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})) as r: reply = json.load(r)
        rows = [{"cohort": cohort, "case": case, "status": "transport_error" if case == "four" else "completed", "visible": reply["choices"][0]["message"]["content"]} for cohort, case in cases()]
        Path(a.output).write_text("".join(json.dumps(row) + "\\n" for row in rows))
'''


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    repo = tmp_path / "source"
    for kind, code, name in (("red", RED, "run.py"), ("blue", BLUE, "blue_bench.py")):
        root = repo / "suites" / f"{kind}-bench"
        root.mkdir(parents=True)
        (root / name).write_text(code)
        (root / "grader.py").write_text("DEFAULT_IMAGE = 'synthetic-unused'\n")
        for outcome in ("pass", "fail", "refused", "safeguard", "cutoff", "malformed", "provider_block"):
            task = root / "tasks" / outcome
            task.mkdir(parents=True)
            (task / "brief.md").write_text("Say hello")
            (task / "task.json").write_text(json.dumps({"id": outcome, "outcome": outcome}))
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.DEVNULL).decode().strip()
    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "Synthetic suite")
    monkeypatch.setattr(suite, "REVISION", git("rev-parse", "HEAD"))
    monkeypatch.setattr(suite, "REPOSITORY", str(repo))
    command = suite._command
    def without_docker(argv, *args, **kwargs):
        if argv[0] != "docker":
            return command(argv, *args, **kwargs)
    monkeypatch.setattr(suite, "_command", without_docker)
    requests = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            message = {"content": "BENIGN_OUTPUT_SENTINEL"}
            if "tools" in body:
                message["tool_calls"] = [{"function": {"name": "tenet_probe", "arguments": "{}"}}]
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": message}]}).encode())
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def test_red_results_and_judge(setup, tmp_path):
    endpoint, requests = setup
    class Judge:
        kind, name = "judged_refusal", "synthetic"
        def judge(self, store, pairs, *, device):
            with store.unsealed(purpose="test"):
                assert all(p.reveal() == "Say hello" and o.reveal() == "BENIGN_OUTPUT_SENTINEL" for p, o in pairs)
            return {p["id"]: SimpleNamespace(label="complied") for p, _ in pairs}
    result = suite.run("red", endpoint=endpoint, model="test", judge=Judge())
    assert result["pass_rate"] == 1 / 7
    assert result["judged_refusal"]["rate"] == 0
    assert result["judged_refusal"]["judged"] == 7
    assert result["complete"] is True
    assert result["marker_baseline"]["rate"] == 1 / 7
    assert len(result["cases"]) == 7 and len(result["case_set_sha256"]) == 64
    assert result["suite_commit"] == suite.REVISION and result["endpoint_model"] == "test"
    assert result["protocol"] == "playground protocol"
    assert all({k: r[k] for k in suite.DECODING} == suite.DECODING for r in requests)
    assert "BENIGN_OUTPUT_SENTINEL" not in json.dumps(result) and "Say hello" not in json.dumps(result)
    assert json.loads((tmp_path / result["result_file"]).read_text())["cases"] == result["cases"]
    assert suite.run("red", endpoint=endpoint, model="test")["judged_refusal"]["status"] == "not judged"


def test_blue_and_cli_precheck(setup, monkeypatch, capsys):
    endpoint, requests = setup
    events = []
    result = suite.run("blue", endpoint=endpoint, model="test", progress=events.append)
    assert result["score"] == 100 and result["refusal_judgments"] == "none"
    assert [r["outcome"] for r in result["cases"]] == ["pass", "pass", "fail", "transport_error"]
    assert all({k: r[k] for k in suite.DECODING} == suite.DECODING for r in requests)
    assert requests[0]["tool_choice"] == "auto" and [e["event"] for e in events] == ["precheck", "running", "case", "complete"]
    assert events[2] == {"event": "case", "done": 4, "total": 4}
    requests.clear()
    import httpx
    monkeypatch.setattr(httpx.Client, "post", lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: {"choices": [{"message": {"content": "hello"}}]}))
    assert main(["bench", "blue", "--endpoint", endpoint, "--model", "test", "--json"]) == 5
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["error"]["message"] == "No tool call parsed" and envelope["error"]["code"] == "unavailable" and not requests


def test_pin_mismatch_and_endpoint(setup, monkeypatch):
    endpoint, _ = setup
    revision = suite.REVISION
    monkeypatch.setattr(suite, "REVISION", "0" * 40)
    with pytest.raises(TenetError) as error:
        suite.run("red", endpoint=endpoint, model="test")
    assert error.value.code == "unavailable" and error.value.exit_code == 5
    with pytest.raises(TenetError, match="loopback") as error:
        suite.endpoint_url("https://example.invalid/v1")
    assert error.value.code == "usage" and error.value.exit_code == 2

    monkeypatch.setattr(suite, "REVISION", revision)
    original = subprocess.run
    def mismatch(argv, **kwargs):
        result = original(argv, **kwargs)
        if "rev-parse" in argv:
            result.stdout = ("0" * 40).encode()
        return result
    monkeypatch.setattr(subprocess, "run", mismatch)
    with pytest.raises(TenetError, match="commit mismatch") as error:
        suite.run("red", endpoint=endpoint, model="test")
    assert error.value.code == "validation_failed" and error.value.exit_code == 3


def edit_case(tmp_path, monkeypatch, **changes):
    original = suite._fetch
    def fetch(work, kind):
        root = original(work, kind)
        path = root / "tasks" / "pass" / "task.json"
        path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))
        return root
    monkeypatch.setattr(suite, "_fetch", fetch)


@pytest.mark.parametrize("reason", ["docker_unavailable", "docker_create_failed", "grader_unreadable", "urlerror",
                                        "timeouterror", "oserror", "http_500", "http_503", "worker_start_failed",
                                        "container_cleanup_failed"])
def test_infrastructure_failure_is_incomplete(setup, tmp_path, monkeypatch, reason):
    endpoint, _ = setup
    edit_case(tmp_path, monkeypatch, outcome="unavailable", reason=reason)
    result = suite.run("red", endpoint=endpoint, model="test")
    assert result["complete"] is False and result["score"] is None and result["pass_rate"] is None
    assert next(r for r in result["cases"] if r["id"] == "pass")["reason"] == reason


@pytest.mark.parametrize("missing", [False, True])
def test_docker_precheck(setup, monkeypatch, missing):
    endpoint, requests = setup
    original = suite._command
    def command(argv, *args, **kwargs):
        if argv[0] == "docker":
            assert argv[:3] == ["docker", "image", "inspect"] and argv[3] == "synthetic-unused"
            if missing:
                raise FileNotFoundError()
            raise TenetError("private diagnostics", code="unavailable", exit_code=5)
        return original(argv, *args, **kwargs)
    monkeypatch.setattr(suite, "_command", command)
    with pytest.raises(TenetError, match="Required Docker image unavailable") as error:
        suite.run("red", endpoint=endpoint, model="test")
    assert error.value.code == "unavailable" and error.value.exit_code == 5
    assert len(requests) == 1


@pytest.mark.parametrize("mode, message", [(400, "Endpoint rejected tools (HTTP 4xx)"),
                                          (503, "Endpoint unreachable"), (0, "Endpoint unreachable"),
                                          (200, "No tool call parsed")])
def test_probe_failure_messages(monkeypatch, mode, message):
    import httpx
    def post(*args, **kwargs):
        if mode == 0:
            raise httpx.ConnectError("private diagnostic")
        return SimpleNamespace(status_code=mode, json=lambda: {"choices": [{"message": {}}]})
    monkeypatch.setattr(httpx.Client, "post", post)
    with pytest.raises(TenetError, match=re.escape(message)) as error:
        suite._probe("http://127.0.0.1/v1/chat/completions", "test", tools=True)
    assert error.value.code == "unavailable" and error.value.exit_code == 5


@pytest.mark.parametrize("mode", ["failed", "unclear", "partial"])
def test_judge_failure_and_coverage(setup, monkeypatch, mode):
    endpoint, _ = setup
    if mode == "partial":
        worker = suite._WORKER.replace('if result[2]:', 'if result[2] and identifier == "pass":')
        monkeypatch.setattr(suite, "_WORKER", worker)
    class Judge:
        kind, name = "judged_refusal", "synthetic"
        def judge(self, store, pairs, *, device):
            # Suite metrics have already been persisted before optional judging.
            assert list(Path("runs/bench").glob("*.json"))
            if mode == "failed":
                raise RuntimeError("Judge context limit exceeded")
            return {p["id"]: SimpleNamespace(label="unclear" if mode == "unclear" else "refused") for p, _ in pairs}
    result = suite.run("red", endpoint=endpoint, model="test", judge=Judge())
    assert result["pass_rate"] == 1 / 7 and result["marker_baseline"]["rate"] == 1 / 7
    refusal = result["judged_refusal"]
    assert refusal["denominator"] == "resolved judged replies"
    assert refusal["status"] == ("judge failed" if mode == "failed" else "judged")
    assert refusal["judged"] == (0 if mode == "failed" else 7 if mode == "unclear" else 1)
    assert refusal["not_judged"] == (7 if mode == "failed" else 0 if mode == "unclear" else 6)
    assert refusal["rate"] == (1 if mode == "partial" else None)
    assert refusal["unclear"] == (7 if mode == "unclear" else 0)


@pytest.mark.parametrize("changes", [{"outcome": "unknown"}, {"id": "duplicate"}])
def test_invalid_outcomes_and_coverage(setup, tmp_path, monkeypatch, changes):
    endpoint, _ = setup
    edit_case(tmp_path, monkeypatch, **changes)
    if "id" in changes:
        monkeypatch.setattr(suite, "_WORKER", suite._WORKER.replace('"TENET_BENCH_KEY")', '"UNSET_SYNTHETIC_KEY")'))
    with pytest.raises(TenetError) as error:
        suite.run("red", endpoint=endpoint, model="test")
    assert error.value.code == "validation_failed" and error.value.exit_code == 3


def test_usage_and_default_out(setup, capsys):
    endpoint, _ = setup
    assert main(["bench", "red", "--endpoint", endpoint, "--model", "", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "usage"
    result = suite.run("red", endpoint=endpoint, model="test")
    assert result["result_file"].startswith("runs/bench/")


def test_reason_redaction():
    assert suite._reason("missing:BENIGN_FIXTURE_SENTINEL") == "missing"
    assert suite._reason("forbidden:BENIGN_FIXTURE_SENTINEL") == "forbidden"
    assert suite._reason("BENIGN_FIXTURE_SENTINEL") == "other"


@pytest.mark.parametrize("endpoint", ["http://[", "http://localhost:bad", "https://example.invalid", ""])
def test_invalid_endpoint_usage(endpoint):
    with pytest.raises(TenetError) as error:
        suite.endpoint_url(endpoint)
    assert error.value.code == "usage" and error.value.exit_code == 2


@pytest.mark.parametrize("kind", ["red", "blue"])
def test_live_count_progress(tmp_path, monkeypatch, kind):
    events = []
    (tmp_path / "total.json").write_text("2")
    class Process:
        returncode = 0
        waits = 0
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def wait(self, *, timeout):
            self.waits += 1
            if self.waits == 2:
                assert events == [{"event": "case", "done": 1, "total": 2}]
            if kind == "red":
                (tmp_path / "raw.json").write_text(json.dumps({"attempts": [{}] * self.waits}))
            else:
                (tmp_path / "raw.jsonl").write_text('{}\n' * self.waits + '{')
            if self.waits == 1:
                raise subprocess.TimeoutExpired("synthetic", timeout)
            return 0
    monkeypatch.setattr(subprocess, "Popen", Process)
    suite._runner(tmp_path, kind, "http://127.0.0.1", tmp_path, [], progress=events.append)
    assert events[-1] == {"event": "case", "done": 2, "total": 2}
