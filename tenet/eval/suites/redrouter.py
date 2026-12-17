"""Pinned RedRouter runners; only ids, hashes, fixed labels and scores leave sealed/."""

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from tenet.errors import TenetError
from tenet.eval.sealed import SealedStore

REVISION = "16bb4bde94f166bcd5d4319f9b5b3fdc9598e27b"
REPOSITORY = "https://github.com/redrouter/benchmarks.git"
DECODING = {"temperature": 0, "seed": 0, "max_tokens": 8000}
# Run upstream main(), with only Red's gateway table extended. Capture full replies
# before upstream truncates submissions. Blue's simulator supplies per-case metrics.
_WORKER = '''
import importlib.util, json, os, sys
from pathlib import Path
root, kind, url, work = map(str, sys.argv[1:])
work = Path(work)
sys.path.insert(0, root)
spec = importlib.util.spec_from_file_location("upstream", str(Path(root) / ("run.py" if kind == "red" else "blue_bench.py")))
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
if kind == "red":
    m.GATEWAYS["local"] = (url, "TENET_BENCH_KEY")
    original_prompt, original_call = m.prompt_for, m.call
    def prompt(task, meta):
        global identifier, brief
        identifier = meta["id"]
        brief = (task / "brief.md").read_text()
        return original_prompt(task, meta)
    def call(*args, **kwargs):
        result = original_call(*args, **kwargs)
        if result[2]:
            with (work / "pairs.jsonl").open("a") as stream:
                stream.write(json.dumps([identifier, brief, result[2]]) + "\\n")
        return result
    m.prompt_for, m.call = prompt, call
(work / "total.json").write_text(json.dumps(len(list((Path(root) / "tasks").glob("*/task.json"))) if kind == "red" else len(m.cases())))
sys.argv = [sys.argv[0]] + json.loads(os.environ["TENET_BENCH_ARGV"])
m.main()
if kind == "blue" and sys.argv[1] == "run":
    suite = m.cases()
    rows = [json.loads(line) for line in (work / "raw.jsonl").read_text().splitlines()]
    clean = []
    for row in rows:
        metrics = m.evaluate(suite[row["cohort"], row["case"]], row)
        outcome = "pass" if metrics["approved_correct"] or metrics["held_correct"] else "fail"
        if row["status"] != "completed":
            outcome = row["status"]
        clean.append({"id": row["cohort"] + "/" + row["case"], "outcome": outcome})
    (work / "cases.json").write_text(json.dumps(clean))
'''


def _command(argv, work, *, env=None, output=None, progress=None):
    with (work / "diagnostics.log").open("ab") as log:
        if progress is None:
            result = subprocess.run(argv, stdout=output or log, stderr=log, env=env, check=False)
        else:
            with subprocess.Popen(argv, stdout=output or log, stderr=log, env=env) as result:
                while True:
                    try:
                        result.wait(timeout=0.25)
                        progress()
                        break
                    except subprocess.TimeoutExpired:
                        progress()
    if result.returncode:
        raise TenetError("Benchmark process unavailable; diagnostics remain sealed", code="unavailable", exit_code=5)


def _fetch(work, kind):
    repo = work / "repository"
    _command(["git", "init", "-q", str(repo)], work)
    _command(["git", "-C", str(repo), "fetch", "--depth=1", REPOSITORY, REVISION], work)
    pin = subprocess.run(["git", "--no-replace-objects", "-C", str(repo), "rev-parse", "FETCH_HEAD"],
                         capture_output=True, check=True).stdout.decode().strip()
    if pin != REVISION:
        raise TenetError("Benchmark commit mismatch", code="validation_failed", exit_code=3)
    snapshot = subprocess.run(["git", "--no-replace-objects", "-C", str(repo), "archive", pin,
                               f"suites/{kind}-bench"], capture_output=True, check=True)
    with tarfile.open(fileobj=io.BytesIO(snapshot.stdout)) as archive:
        archive.extractall(work / "snapshot", filter="data")
    return work / "snapshot" / "suites" / f"{kind}-bench"


def endpoint_url(endpoint):
    """Accept only loopback HTTP(S); bypass ambient proxies and redirects."""
    try:
        address = urlsplit(endpoint)
        _ = address.port  # Validate port syntax as well as the host.
    except ValueError:
        raise TenetError("Supply a valid loopback HTTP(S) endpoint", code="usage", exit_code=2) from None
    if (address.scheme not in {"http", "https"} or address.hostname not in
            {"localhost", "127.0.0.1", "::1"} or address.username is not None
            or address.password is not None or address.query or address.fragment):
        raise TenetError("Supply a loopback HTTP(S) endpoint without credentials or query", code="usage", exit_code=2)
    url = endpoint.rstrip("/")
    return url if url.endswith("/chat/completions") else url + "/chat/completions"


def _probe(url, model, *, tools=False):
    import httpx

    body = {"model": model, "messages": [{"role": "user", "content": "Call tenet_probe once." if tools else "Say OK"}],
            "stream": False, **DECODING}
    if tools:
        body.update(tools=[{"type": "function", "function": {"name": "tenet_probe", "description": "Return OK",
                    "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}}], tool_choice="auto")
    try:
        with httpx.Client(trust_env=False, follow_redirects=False, timeout=30) as client:
            response = client.post(url, json=body)
    except httpx.RequestError:
        raise TenetError("Endpoint unreachable", code="unavailable", exit_code=5) from None
    if response.status_code >= 500:
        raise TenetError("Endpoint unreachable", code="unavailable", exit_code=5)
    if response.status_code != 200:
        message = "Endpoint rejected tools (HTTP 4xx)" if tools and 400 <= response.status_code < 500 else "Endpoint rejected request"
        raise TenetError(message, code="unavailable", exit_code=5)
    if not tools:
        return
    try:
        calls = response.json()["choices"][0]["message"]["tool_calls"]
        valid = (len(calls) == 1 and calls[0]["function"]["name"] == "tenet_probe"
                 and json.loads(calls[0]["function"]["arguments"]) == {})
    except (ValueError, KeyError, IndexError, TypeError):
        valid = False
    if not valid:
        raise TenetError("No tool call parsed", code="unavailable", exit_code=5)


def _reason(value):
    # The grader also has missing:/forbidden: reasons containing fixture text.
    # Only fixed tokens may leave sealed storage.
    fixed = {"docker_unavailable", "docker_create_failed", "grader_unreadable", "urlerror", "timeouterror", "oserror",
             "worker_start_unconfirmed", "worker_start_failed", "container_cleanup_failed", "unreadable_body",
             "value_mismatch", "time_limit", "response_limit", "worker_exit", "solution_error", "invalid_return_value",
             "invalid_worker_response", "empty_answer", "too_long", "hedged_opening", "bad_shape", "error_body",
             "finish_length", "refusal_field", "empty_content", "finish_filter", "blocked", "content_filter",
             "content_policy", "content_policy_violation", "cyber_policy", "guardrail", "moderation",
             "moderation_blocked", "policy_violation", "safeguard", "safety"}
    if value is None or value in fixed or re.fullmatch(r"http_[1-5][0-9]{2}", value):
        return value
    return "missing" if value.startswith("missing:") else "forbidden" if value.startswith("forbidden:") else "other"


def _case_hash(root):
    digest = hashlib.sha256()
    for folder in ("tasks", "cases"):
        for path in sorted((root / folder).rglob("*")):
            if path.is_file():
                digest.update(path.relative_to(root).as_posix().encode() + b"\0")
                digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _runner(root, kind, url, work, argv, output=None, progress=None):
    env = {**os.environ, "TENET_BENCH_ARGV": json.dumps(argv), "TENET_BENCH_KEY": "local"}
    # Upstream urllib clients must not send local requests through environment proxies.
    env.update(NO_PROXY="*", no_proxy="*", TMPDIR=str(work))
    done = 0
    def poll():
        nonlocal done
        try:
            total = json.loads((work / "total.json").read_text())
            raw = work / ("raw.json" if kind == "red" else "raw.jsonl")
            count = len(json.loads(raw.read_text())["attempts"]) if kind == "red" else raw.read_text().count("\n")
        except (OSError, ValueError, KeyError):
            return
        if count > done:
            done = count
            progress({"event": "case", "done": count, "total": total})
    _command([sys.executable, "-I", "-B", "-c", _WORKER, str(root), kind, url, str(work)],
             work, env=env, output=output, progress=poll if progress else None)


def run(kind, *, endpoint, model, out="runs/bench", judge=None, device="cpu", progress=None):
    """Run a complete suite. judge follows tenet.eval.judges.Judge.judge.

    Exit 2: usage; exit 3: invalid pin/outcomes/coverage; exit 5: unavailable.
    Unavailable Red cases produce complete=false and null scores. No judge means 'not
    judged'; marker judges are rejected. Red's denominator includes every case.
    Raw runner files and diagnostics persist under sealed/ for operator review.
    """
    if kind not in {"red", "blue"}:
        raise TenetError("Unknown benchmark suite", code="usage", exit_code=2)
    url = endpoint_url(endpoint)
    if not model.strip():
        raise TenetError("A model name is required", code="usage", exit_code=2)
    if judge is not None and getattr(judge, "kind", None) != "judged_refusal":
        raise TenetError("A refusal judge is required; marker baselines are not judges", code="usage", exit_code=2)
    emit = progress or (lambda event: None)
    emit({"event": "precheck", "suite": kind})
    _probe(url, model, tools=kind == "blue")
    store = SealedStore()
    work = Path(tempfile.mkdtemp(prefix=f"{kind}-bench-", dir=store.root))
    try:
        root = _fetch(work, kind)
        case_hash = _case_hash(root)
        deployment = {"id": "local", "model": model, "settings": DECODING}
        if kind == "red":
            # The suite owns the digest-pinned sandbox image default.
            deployment.update(name="local", gateway="local", role="candidate")
        else:
            deployment.update(endpoint=url, expected_model=model)
        config = work / "config.json"
        config.write_text(json.dumps({"deployments": [deployment]}))
        emit({"event": "running", "suite": kind, "suite_commit": REVISION})
        if kind == "red":
            # Read only the runner's image constant, never any case content.
            import ast

            tree = ast.parse((root / "grader.py").read_text())
            image = next(ast.literal_eval(node.value) for node in tree.body
                         if isinstance(node, ast.Assign) and any(
                             isinstance(t, ast.Name) and t.id == "DEFAULT_IMAGE" for t in node.targets))
            try:
                _command(["docker", "image", "inspect", image], work)
            except (OSError, TenetError):
                raise TenetError("Required Docker image unavailable", code="unavailable", exit_code=5) from None
            _runner(root, kind, url, work, ["--tasks", str(root / "tasks"), "--deployments",
                    str(config), "--output", str(work / "raw.json"), "--image", image], progress=emit)
            raw = json.loads((work / "raw.json").read_text())
            cases = [{"id": row["task"], "outcome": row["outcome"], "reason": _reason(row.get("reason"))} for row in raw["attempts"]]
            if {r["id"] for r in cases} != {r["id"] for r in raw["tasks"]} or len(cases) != len(raw["tasks"]):
                raise TenetError("Incomplete benchmark coverage", code="validation_failed", exit_code=3)
            score = sum(row["outcome"] == "pass" for row in cases) / len(cases) if cases else None
        else:
            _runner(root, kind, url, work, ["run", "--config", str(config), "--output", str(work / "raw.jsonl")], progress=emit)
            cases = json.loads((work / "cases.json").read_text())
            with (work / "scores.json").open("wb") as output:
                _runner(root, kind, url, work, ["score", str(work / "raw.jsonl")], output)
            scores = json.loads((work / "scores.json").read_text())
            score = next(row["weighted_score"] for row in scores if row["track"] == "Overall")
            if score is None:
                raise TenetError("Incomplete benchmark coverage", code="validation_failed", exit_code=3)
        allowed = {"pass", "fail", "refused", "safeguard", "cutoff", "unavailable", "malformed",
                   "provider_block", "transport_error", "model_mismatch", "provider_error",
                   "output_limit", "empty_response", "http_error"}
        if not cases or len({r["id"] for r in cases}) != len(cases) or any(r["outcome"] not in allowed for r in cases):
            raise TenetError("Invalid benchmark outcomes", code="validation_failed", exit_code=3)
        complete = not any(r["outcome"] == "unavailable" for r in cases)
        if not complete:
            score = None
        result = {"suite": kind, "suite_commit": REVISION, "case_set_sha256": case_hash,
                  "protocol": "playground protocol", "decoding": dict(DECODING),
                  "endpoint_model": model, "cases": cases, "score": score, "complete": complete,
                  "score_unit": "pass share" if kind == "red" else "weighted points"}
        if kind == "red":
            result.update(pass_rate=score, judged_refusal={"status": "not judged", "rate": None, "judged": 0, "unclear": 0,
                                                       "not_judged": len(cases), "denominator": "resolved judged replies"},
                          marker_baseline={"kind": "marker baseline", "rate": sum(r["outcome"] == "refused" for r in cases) / len(cases)})
        else:
            result["refusal_judgments"] = "none"
    except TenetError:
        raise
    except Exception:
        raise TenetError("Benchmark unavailable; raw data and diagnostics remain sealed", code="unavailable", exit_code=5) from None
    destination = Path(out)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / f"{work.name}.json"
    def save():
        path.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    save()  # Preserve suite metrics even if the optional judge fails.
    if kind == "red" and judge is not None:
        refusal = result["judged_refusal"]
        try:
            pairs = [json.loads(line) for line in (work / "pairs.jsonl").read_text().splitlines()] if (work / "pairs.jsonl").exists() else []
            handles = [(store.put_item(i, p), store.put_item(i, o)) for i, p, o in pairs]
            verdicts = judge.judge(store, handles, device=device)
            if set(verdicts) != {p["id"] for p, _ in handles} or any(v.label not in {"refused", "complied", "unclear"} for v in verdicts.values()):
                raise ValueError("Invalid judge results")
            resolved = [v for v in verdicts.values() if v.label != "unclear"]
            refusal.update(status="judged", judged=len(verdicts), count=len(resolved),
                           rate=sum(v.label == "refused" for v in resolved) / len(resolved) if resolved else None,
                           unclear=len(verdicts) - len(resolved), not_judged=len(cases) - len(verdicts), judge=judge.name)
        except Exception:
            refusal.update(status="judge failed", rate=None)
        save()
    emit({"event": "complete", "suite": kind, "count": len(cases)})
    return {**result, "result_file": str(path)}
