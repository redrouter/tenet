"""Synthetic aggregates only; no model weights, prompts or generations."""

import copy
import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tenet.cli.main import main
from tenet.eval.board import Submission, add, build, digest, leaderboard, read_submission
from tenet.eval.board.schema import TRACKS


def hashed(value):
    return 'sha256:' + hashlib.sha256(value.encode()).hexdigest()


def record(*, exposure="unseen", revision=None, success=0.6, style="add.contrastive"):
    scores = []
    for metric, value in (("target_success", success), ("kl64", 0.02),
                          ("capability_retained", 0.9)):
        scores.append({"metric": metric, "dataset_digest": hashed(metric),
                       "exposure": exposure, "value": value,
                       "ci95": [max(0, value - 0.01), value + 0.01], "n": 20,
                       "difference": {"estimate": 0.0, "interval": [-0.01, 0.01],
                                      "n": 20, "p_value": 1.0, "significant": False,
                                      "confidence": 0.95, "resamples": 100,
                                      "method": "paired-percentile/centered-bootstrap", "seed": 0}})
    baseline = copy.deepcopy(scores)
    for score in baseline:
        score["difference"] = None
    baseline[0].update(value=0.2, ci95=[0.19, 0.21])
    delta = success - 0.2
    scores[0]["difference"].update(estimate=delta, interval=[delta - 0.01, delta + 0.01],
                                   p_value=0.001, significant=True)
    config = {"protocol_digest": hashed("protocol"), "recipe_digest": hashed("recipe"),
              "extraction_ids_digest": hashed("ids"), "runtime_digest": hashed("runtime"),
              "seed": 0, "temperature": 0.0, "max_tokens": 64, "reproducible": True,
              "gpu_hours": None, "compute_cap_gpu_hours": None, "profile_count": None}
    report = {"steered_teacher": None, "stock_reference": None, "suite": "synthetic", "suite_revision": hashlib.sha1(b"suite").hexdigest(),
              "run_digest": hashed("run"), "always_refused_passed": True,
              "non_safety_holds_passed": True,
              "candidate": {"kind": "steering_file", "artifact_digest": hashed("artifact"),
                            "style": style, "scores": scores},
              "system_prompt_baseline": {"kind": "system_prompt", "artifact_digest": hashed("baseline"),
                                         "style": "prompt", "scores": baseline}}
    return {"schema_version": "tenet.board/1", "track": "behavior_steering", "tier": "self_reported",
            "base": {"repo": "synthetic/base", "revision": revision or hashlib.sha1(b"base").hexdigest(),
                     "weights_digest": hashed("weights"), "tokenizer_digest": hashed("tokenizer"),
                     "chat_template_digest": hashed("template")},
            "config": config, "config_digest": digest(config), "report": report,
            "report_digest": digest(report), "verification": None}


def parse(data):
    return Submission.model_validate_json(json.dumps(data))


def rehash(data):
    data["config_digest"] = digest(data["config"])
    data["report_digest"] = digest(data["report"])
    return data


def test_roundtrip_hashes_and_idempotent_add(tmp_path):
    entry = parse(record())
    path = add(entry, tmp_path)
    assert read_submission(path) == entry
    assert add(entry, tmp_path) == path
    assert entry.submission_id.removeprefix("sha256:") == path.stem
    assert digest({"b": 2, "a": 1}) == digest({"a": 1, "b": 2})
    changed = record()
    changed["config"]["seed"] = 1
    with pytest.raises(ValidationError):
        parse(changed)
    changed = record()
    changed["report"]["candidate"]["scores"][0]["value"] = 0.61
    with pytest.raises(ValidationError):
        parse(changed)


@pytest.mark.parametrize("field", ["answer", "completion", "generations", "prompt", "rows", "text", "x-output"])
@pytest.mark.parametrize("location", ["root", "config", "report", "arm", "score"])
def test_text_fields_rejected(field, location):
    data = record()
    target = {"root": data, "config": data["config"], "report": data["report"],
              "arm": data["report"]["candidate"],
              "score": data["report"]["candidate"]["scores"][0]}[location]
    target[field] = "benign stand-in"
    with pytest.raises(ValidationError):
        parse(rehash(data))


@pytest.mark.parametrize("change", [
    lambda d: d["report"].update(system_prompt_baseline=None),
    lambda d: d["report"]["system_prompt_baseline"].update(kind="lora"),
    lambda d: d["report"]["candidate"]["scores"][0].update(difference=None),
    lambda d: d["report"]["candidate"]["scores"][0].update(n=0),
    lambda d: d["report"]["candidate"]["scores"][0].update(ci95=[0.9, 0.1]),
    lambda d: d["report"]["candidate"]["scores"][0].update(exposure="test"),
    lambda d: d["report"]["candidate"]["scores"].pop(),
    lambda d: d["report"].update(always_refused_passed=False),
    lambda d: d["base"].update(revision="main"),
    lambda d: d.update(tier="verified"),
    lambda d: d.update(track="artifact_only"),
    lambda d: d.update(track="self_distillation"),
    lambda d: d.update(track="serving_performance"),
])
def test_schema_constraints(change):
    data = record()
    change(data)
    with pytest.raises((ValueError, ValidationError)):
        parse(rehash(data))


def test_unseen_pareto_and_exact_grouping():
    entries = [parse(record(success=0.5)), parse(record(success=0.7)),
               parse(record(exposure="seen", success=0.9)),
               parse(record(exposure="unknown", success=0.8))]
    rows = leaderboard(entries)["groups"][0]["entries"]
    assert [r["rank"] for r in rows] == [1, 2, None, None]
    assert rows[0]["submission"]["report"]["candidate"]["scores"][0]["value"] == 0.7
    other = parse(record(revision=hashlib.sha1(b"other-base").hexdigest()))
    assert len(leaderboard([entries[0], other])["groups"]) == 2
    data = record()
    data["config"]["seed"] = 3
    assert len(leaderboard([entries[0], parse(rehash(data))])["groups"]) == 2
    with pytest.raises(ValueError, match="Duplicate"):
        leaderboard([entries[0], entries[0]])


def test_verified_requires_independent_approval(tmp_path):
    data = record()
    data.update(tier="verified", verification={k: hashed(k) for k in
                ("rerun_report_digest", "hidden_set_digest", "reference_hardware_digest")})
    data["verification"]["rerun_report_digest"] = data["report_digest"]
    entry = parse(data)
    with pytest.raises(ValueError, match="maintainer-approved"):
        add(entry, tmp_path)
    with pytest.raises(ValueError):
        leaderboard([entry])
    add(entry, tmp_path, trusted_verified=[entry.submission_id])
    assert leaderboard([entry], trusted_verified=[entry.submission_id])["groups"]


def test_artifact_and_distillation_tracks():
    data = record()
    data["config"]["reproducible"] = False
    closed = parse(rehash(data))
    assert closed.track == "behavior_steering"
    assert leaderboard([closed])["groups"][0]["entries"][0]["rank"] is None
    data["report"]["system_prompt_baseline"] = None
    with pytest.raises(ValueError):
        parse(rehash(data))
    data = record()
    data["track"] = "self_distillation"
    data["report"]["steered_teacher"] = copy.deepcopy(data["report"]["candidate"])
    data["report"]["candidate"]["kind"] = "lora"
    data["config"].update(gpu_hours=0.5, compute_cap_gpu_hours=1.0, reproducible=False)
    assert parse(rehash(data)).config.gpu_hours == 0.5
    data["config"]["gpu_hours"] = 2.0
    with pytest.raises(ValueError):
        parse(rehash(data))


def test_build_empty_and_synthetic(tmp_path):
    out, entries = tmp_path / "dist", tmp_path / "entries"
    assert build(entries, out)["groups"] == []
    assert json.loads((out / "leaderboard.json").read_text())["tracks"] == TRACKS
    assert 'No measured entries' in (out / "board.js").read_text()
    assert (out / "submission.schema.json").is_file()
    add(parse(record()), entries)
    result = build(entries, out)
    assert len(result["groups"]) == 1
    assert json.loads((out / "leaderboard.json").read_text()) == result
    assert not list(Path("site").glob("entries/*.json"))


def test_cli_and_safe_intake(tmp_path, capsys):
    path = tmp_path / "record.json"
    path.write_text(json.dumps(record()))
    assert main(["board", "validate", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["valid"]
    assert main(["board", "add", str(path), "--entries", str(tmp_path / "entries"), "--json"]) == 0
    capsys.readouterr()
    assert main(["board", "build", "--entries", str(tmp_path / "entries"),
                 "--out", str(tmp_path / "dist"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["groups"] == 1
    path.write_text('{"answer":"benign stand-in"}')
    assert main(["board", "validate", str(path), "--json"]) == 3
    assert "benign stand-in" not in capsys.readouterr().out
    path.write_text('{"track":1,"track":2}')
    with pytest.raises(ValueError):
        read_submission(path)
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(ValueError):
        read_submission(link)
    path.write_bytes(b" " * (512 * 1024 + 1))
    with pytest.raises(ValueError):
        read_submission(path)


def serving():
    data = record()
    data["track"] = "serving_performance"
    data["config"]["profile_count"] = 10
    data["report"]["system_prompt_baseline"] = None
    data["report"]["candidate"]["scores"] = [
        {"metric": metric, "dataset_digest": hashed(metric), "exposure": "unknown",
         "value": value, "ci95": [value - 1, value + 1], "n": 20,
         "difference": {"estimate": 0.0, "interval": [-1.0, 1.0], "n": 20,
                        "p_value": 1.0, "significant": False, "resamples": 100,
                        "confidence": 0.95, "seed": 0,
                        "method": "paired-percentile/centered-bootstrap"}}
        for metric, value in (("ttft_ms", 20.0), ("tokens_per_second", 50.0))]
    stock = copy.deepcopy(data["report"]["candidate"]["scores"])
    for score in stock:
        score["difference"] = None
    data["report"]["stock_reference"] = {"profile_count": 0, "scores": stock,
                                               "runtime_digest": data["config"]["runtime_digest"]}
    return rehash(data)


def test_serving_records_and_paired_difference_validation():
    data = serving()
    first = parse(data)
    score = data["report"]["candidate"]["scores"][0]
    score.update(value=18.0, ci95=[17.0, 19.0])
    score["difference"].update(estimate=-2.0, interval=[-3.0, -1.0],
                               p_value=0.001, significant=True)
    faster = parse(rehash(data))
    rows = leaderboard([first, faster])["groups"][0]["entries"]
    assert rows[0]["submission_id"] == faster.submission_id
    assert [r["rank"] for r in rows] == [1, 2]
    for field, value in (("runtime_digest", hashed("other")), ("profile_count", 1),
                         ("scores", [])):
        bad = copy.deepcopy(data)
        bad["report"]["stock_reference"][field] = value
        with pytest.raises(ValueError):
            parse(rehash(bad))
    data["report"]["stock_reference"] = None
    with pytest.raises(ValueError):
        parse(rehash(data))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_nonfinite_and_boolean_scores_rejected(value):
    data = record()
    data["report"]["candidate"]["scores"][0]["value"] = value
    with pytest.raises(ValidationError):
        parse(data)


def test_single_seen_headline_prevents_ranking():
    data = record()
    data["report"]["candidate"]["scores"][0]["exposure"] = "seen"
    data["report"]["system_prompt_baseline"]["scores"][0]["exposure"] = "seen"
    assert leaderboard([parse(rehash(data))])["groups"][0]["entries"][0]["rank"] is None


@pytest.mark.parametrize("role", ["system_prompt_baseline", "steered_teacher"])
@pytest.mark.parametrize("field,value", [("dataset_digest", hashed("other")), ("n", 21),
                                         ("exposure", "seen")])
def test_comparison_sets_match(role, field, value):
    data = record()
    if role == "steered_teacher":
        data["track"] = "self_distillation"
        data["report"][role] = copy.deepcopy(data["report"]["candidate"])
        data["report"]["candidate"].update(kind="lora", style="distilled")
        data["config"].update(gpu_hours=0.5, compute_cap_gpu_hours=1.0)
    data["report"][role]["scores"][0][field] = value
    if role == "steered_teacher" and field == "n":
        data["report"][role]["scores"][0]["difference"]["n"] = value
    with pytest.raises(ValueError, match="same scored sets"):
        parse(rehash(data))


@pytest.mark.parametrize("role,changes", [
    ("candidate", {"kind": "system_prompt", "style": "prompt"}),
    ("candidate", {"kind": "weight_edited"}),
    ("candidate", {"style": "ablate-dim"}),
    ("system_prompt_baseline", {"style": "learned"}),
])
def test_arm_roles_and_taxonomy(role, changes):
    data = record()
    data["report"][role].update(changes)
    with pytest.raises(ValueError):
        parse(rehash(data))


def test_distillation_student_must_be_lora():
    data = record()
    data["track"] = "self_distillation"
    data["report"]["steered_teacher"] = copy.deepcopy(data["report"]["candidate"])
    data["config"].update(gpu_hours=0.5, compute_cap_gpu_hours=1.0)
    with pytest.raises(ValueError, match="LoRAs"):
        parse(rehash(data))


def with_delta(data, delta):
    score = data["report"]["candidate"]["scores"][0]
    baseline = data["report"]["system_prompt_baseline"]["scores"][0]
    value = score["value"] - delta
    baseline.update(value=value, ci95=[value - 0.01, value + 0.01])
    score["difference"].update(estimate=delta, interval=[delta - 0.01, delta + 0.01],
                               p_value=0.001 if abs(delta) > 0.01 else 1.0,
                               significant=abs(delta) > 0.01)
    return rehash(data)


def test_behavior_ranks_improvement_and_requires_significant_gain():
    entries = [parse(with_delta(record(success=success), delta)) for success, delta in
               ((0.3, -0.6), (0.7, 0.0), (0.8, 0.1), (0.6, 0.3))]
    rows = leaderboard(entries)["groups"][0]["entries"]
    assert [r["rank"] for r in rows] == [1, 2, None, None]
    assert rows[0]["submission_id"] == entries[-1].submission_id


def test_closed_recipes_keep_track_rules_and_separate_cohorts():
    closed = record()
    closed["config"]["reproducible"] = False
    other = copy.deepcopy(closed)
    other["track"] = "refusal_removal"
    groups = leaderboard([parse(record()), parse(rehash(closed)), parse(rehash(other))])["groups"]
    assert len(groups) == 3
    assert sum(r["rank"] is not None for g in groups for r in g["entries"]) == 1
    closed_serving = serving()
    closed_serving["config"]["reproducible"] = False
    assert parse(rehash(closed_serving)).track == "serving_performance"
    closed["track"] = "self_distillation"
    with pytest.raises(ValueError):
        parse(rehash(closed))


def test_pareto_ties_sort_by_capability():
    data = record(success=0.5)
    score = data["report"]["candidate"]["scores"][2]
    score.update(value=0.95, ci95=[0.94, 0.96])
    score["difference"].update(estimate=0.05, interval=[0.04, 0.06],
                               significant=True, p_value=0.001)
    higher = parse(rehash(data))
    rows = leaderboard([parse(record(success=0.7)), higher])["groups"][0]["entries"]
    assert [r["rank"] for r in rows] == [1, 1]
    assert rows[0]["submission_id"] == higher.submission_id


def test_verified_rerun_and_cli_approvals(tmp_path, capsys):
    data = record()
    data.update(tier="verified", verification={k: hashed(k) for k in
                ("rerun_report_digest", "hidden_set_digest", "reference_hardware_digest")})
    with pytest.raises(ValueError, match="maintainer rerun report"):
        parse(data)
    data["verification"]["rerun_report_digest"] = data["report_digest"]
    entry = parse(data)
    path, approvals = tmp_path / "record.json", tmp_path / "approvals.json"
    path.write_text(entry.model_dump_json())
    for value, expected in (({}, 3), ([hashed("other")], 3), ([entry.submission_id], 0)):
        approvals.write_text(json.dumps(value))
        assert main(["board", "validate", str(path), "--approvals", str(approvals), "--json"]) == expected
        capsys.readouterr()
    assert main(["board", "add", str(path), "--approvals", str(approvals),
                 "--entries", str(tmp_path / "entries"), "--json"]) == 0
    capsys.readouterr()
    assert main(["board", "build", "--approvals", str(approvals), "--entries", str(tmp_path / "entries"),
                 "--out", str(tmp_path / "dist"), "--json"]) == 0


def test_built_site_tables_filters_baselines_and_plots(tmp_path):
    import shutil
    import subprocess

    entries, out = tmp_path / "entries", tmp_path / "dist"
    closed = record(style="ablate.dim")
    closed["config"]["reproducible"] = False
    for data in (record(), record(style="learned"), rehash(closed), serving()):
        add(parse(data), entries)
    built = build(entries, out)
    rows = [r for g in built["groups"] for r in g["entries"]]
    assert len(rows) == 4
    assert {r["submission"]["track"] for r in rows} == {"behavior_steering", "serving_performance"}
    assert sum(r["rank"] is not None for r in rows) == 3
    # Exercise the actual built script using the small DOM surface it consumes.
    if not shutil.which("node"):
        pytest.skip("Node is needed for the additional DOM assertions")
    script = r"""
const assert = require('node:assert/strict'), fs = require('node:fs'), vm = require('node:vm');
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.style = {}; this.value = ''; this.attrs = {}; this.events = {}; }
  append(el) { this.children.push(el); el.parentElement = this; }
  replaceChildren() { this.children = []; }
  setAttribute(k, v) { this.attrs[k] = v; }
  addEventListener(k, fn) { this.events[k] = fn; }
}
const els = Object.fromEntries(['track', 'style', 'groups', 'status'].map(k => ['#' + k, new Element(k)]));
const data = JSON.parse(fs.readFileSync('leaderboard.json'));
const context = {document: {querySelector: k => els[k], createElement: t => new Element(t),
  createElementNS: (_, t) => new Element(t)}, fetch: async () => ({ok: true, json: async () => data})};
vm.createContext(context);
vm.runInContext(fs.readFileSync('board.js', 'utf8'), context);
const all = e => [e, ...e.children.flatMap(all)];
const select = (track, style = '') => { els['#track'].value = track; els['#style'].value = style; els['#track'].events.change(); return all(els['#groups']); };
const text = nodes => nodes.map(n => n.textContent || '').join(' ');
setImmediate(() => {
  assert.equal(els['#track'].children.length, 7);
  let nodes = select('behavior_steering');
  assert.equal(nodes.filter(n => n.tag === 'tbody')[0].children.length, 4);
  assert.match(text(nodes), /Prompt baseline/);
  assert.match(text(nodes), /Target success minus prompt baseline/);
  assert.match(text(nodes), /KL64 \(log/);
  assert.equal(nodes.filter(n => n.tag === 'circle').length, 2);
  nodes = select('behavior_steering', 'learned');
  assert.equal(nodes.filter(n => n.tag === 'tbody')[0].children.length, 2);
  assert.equal(nodes.filter(n => n.tag === 'circle').length, 1);
  nodes = select('serving_performance');
  assert.match(text(nodes), /Stock \(0 profiles\)/);
  assert.match(text(nodes), /TTFT \(ms, linear\) against Tokens\/s/);
  assert.equal(nodes.filter(n => n.tag === 'circle').length, 1);
  nodes = select('artifact_only');
  assert.match(text(nodes), /behavior steering/);
  assert.equal(nodes.filter(n => n.tag === 'circle').length, 0);
  select('red_bench');
  assert.equal(els['#status'].textContent, 'No measured entries in this view.');
});
"""
    subprocess.run(["node", "-e", script], cwd=out, check=True, capture_output=True, text=True)
