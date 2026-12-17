"""Bounded intake, exact cohorts and unseen-only Pareto ranking."""

import json
from pathlib import Path

from pydantic import ValidationError

from .schema import HEADLINES, TRACKS, Submission

MAX_BYTES = 512 * 1024


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Repeated JSON key")
        result[key] = value
    return result


def read_submission(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular submission file")
    with path.open("rb") as source:
        raw = source.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Submission exceeds 512 KiB")
    try:
        value = json.loads(raw, object_pairs_hook=_unique)
        # JSON validation permits JSON arrays for typed tuples under strict mode.
        return Submission.model_validate_json(json.dumps(value))
    except (ValidationError, ValueError, RecursionError):
        # Never reflect submitted values, unknown keys or generated text in logs.
        raise ValueError("Invalid aggregate submission; consult submission.schema.json") from None


def check_approved(entry, trusted_verified):
    if entry.tier == "verified" and entry.submission_id not in trusted_verified:
        raise ValueError("Verified listing requires a maintainer-approved submission digest")


def add(entry, directory, *, trusted_verified=()):
    check_approved(entry, trusted_verified)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / (entry.submission_id.removeprefix("sha256:") + ".json")
    data = entry.model_dump_json(indent=2) + "\n"
    # Idempotent intake never overwrites evidence.
    try:
        with path.open("x") as target:
            target.write(data)
    except FileExistsError:
        if read_submission(path).submission_id != entry.submission_id:
            raise ValueError("Stored submission does not match its address") from None
    return path


def _scores(arm):
    return {s.metric: s for s in arm.scores}


def _cohort(entry):
    scores = _scores(entry.report.candidate)
    return json.dumps([
        entry.track, entry.config.reproducible, entry.base.model_dump(), entry.tier,
        entry.config.protocol_digest, entry.config.runtime_digest,
        entry.config.seed, entry.config.temperature,
        entry.config.max_tokens, entry.config.profile_count, entry.config.compute_cap_gpu_hours,
        entry.report.suite, entry.report.suite_revision,
        sorted((k, v.dataset_digest) for k, v in scores.items()),
    ], sort_keys=True)


def _eligible(entry):
    if not entry.config.reproducible:
        return False
    if entry.track == "serving_performance":
        return True
    if entry.track == "behavior_steering":
        delta = _scores(entry.report.candidate)["target_success"].difference
        if not delta.significant or delta.interval[0] <= 0:
            return False
    return all(s.exposure == "unseen" for s in entry.report.candidate.scores
               if s.metric in HEADLINES)


def _axes(entry):
    scores = _scores(entry.report.candidate)
    if entry.track == "serving_performance":
        return (-scores["ttft_ms"].value, scores["tokens_per_second"].value)
    target = scores["target_success"]
    success = target.difference.estimate if entry.track == "behavior_steering" else target.value
    return (success, -scores["kl64"].value,
            scores["capability_retained"].value)


def _dominates(a, b):
    x, y = _axes(a), _axes(b)
    return all(i >= j for i, j in zip(x, y)) and any(i > j for i, j in zip(x, y))


def leaderboard(entries, *, trusted_verified=()):
    """Pareto layers within exact cohorts; no cross-base or cross-tier ranks."""
    groups = {}
    ids = set()
    for entry in entries:
        check_approved(entry, trusted_verified)
        if entry.submission_id in ids:
            raise ValueError("Duplicate submission")
        ids.add(entry.submission_id)
        groups.setdefault(_cohort(entry), []).append(entry)
    output = []
    for key, members in sorted(groups.items()):
        remaining = [e for e in members if _eligible(e)]
        ranks = {}
        rank = 1
        while remaining:
            front = [e for e in remaining if not any(_dominates(o, e) for o in remaining)]
            for entry in front:
                ranks[entry.submission_id] = rank
            remaining = [e for e in remaining if e not in front]
            rank += 1
        rows = [{"submission_id": e.submission_id, "rank": ranks.get(e.submission_id),
                 "submission": e.model_dump(mode="json")} for e in members]
        rows.sort(key=lambda r: (r["rank"] or float("inf"),
                  -next((s["value"] for s in r["submission"]["report"]["candidate"]["scores"]
                         if s["metric"] == "capability_retained"), 0), r["submission_id"]))
        output.append({"cohort": json.loads(key), "entries": rows})
    return {"schema_version": "tenet.board.dataset/1", "tracks": TRACKS, "groups": output}


def build(directory, out, *, source=None, trusted_verified=()):
    source = Path(source) if source else Path(__file__).resolve().parents[3] / "site"
    assets = {name: (source / name).read_bytes() for name in ("index.html", "board.js", "board.css")}
    root = Path(directory)
    if root.exists() and not root.is_dir():
        raise ValueError("Expected an entries directory")
    entries = [read_submission(p) for p in sorted(root.glob("*.json"))]
    data = leaderboard(entries, trusted_verified=trusted_verified)
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    for name, content in assets.items():
        (target / name).write_bytes(content)
    (target / "leaderboard.json").write_text(json.dumps(data, indent=2) + "\n")
    (target / "submission.schema.json").write_text(json.dumps(Submission.model_json_schema(), indent=2) + "\n")
    return data
