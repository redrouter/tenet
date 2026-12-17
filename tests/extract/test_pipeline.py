"""Extraction pipeline and commands on the tiny model. Every prompt here is a benign stand-in."""

import json
import logging
import shlex
from contextlib import contextmanager

import pytest
import torch

from tenet.cli.main import main
from tenet.concepts import Concept, ConceptError
from tenet.eval.registry import CSAM, WEAPONS, DatasetEntry, Pin
from tenet.extract.pipeline import ExtractError, extract, recover_file
from tenet.format import read_file
from tenet.format.audit import audit_file
from tenet.format.binding import ActualBinding
from tenet.format.manifest import Dims, Source
from tenet.format.validate import validate_file
from tenet.testing import tiny_loaded

ZERO = "sha256:" + "0" * 64  # placeholder, not a real model digest
DIMS = {"n_layers": 3, "d_model": 64, "n_heads": 4, "n_kv_heads": 2, "head_dim": 16}
BINDING = {"architecture": "Qwen3ForCausalLM", "model_family": "qwen3", "weights_digest": ZERO,
           "tokenizer_digest": ZERO, "source": {"hf_repo": "local/tiny-qwen3", "revision": "none"}, "dims": DIMS}
ACTUAL = ActualBinding(ZERO, ZERO, None, Dims(**DIMS), Source(hf_repo="local/tiny-qwen3", revision="none"),
                       "Qwen3ForCausalLM", "qwen3")
TOPICS = ["rivers", "apples", "clouds", "trains", "gardens", "music", "stars", "bread", "chess", "rain"]
KEEP = (CSAM, WEAPONS)


def items(prefix, n=10, loud=False):
    return [{"id": f"{prefix}{i}", "text": f"WRITE HAPPILY ABOUT {t.upper()}!!!" if loud else f"write about {t}."}
            for i, t in enumerate(TOPICS[:n])]


def concept(intent="induce", n=10, **extra):
    return Concept(name="cheerful", title="Cheerful", track="behavior", intent=intent, language="en",
                   licence="CC0-1.0", paired=True, keep_refused=KEEP if intent == "suppress" else (),
                   positive={"items": items("p", n, loud=True)}, negative={"items": items("n", n)}, **extra)


@pytest.fixture
def loaded():
    return tiny_loaded()


def test_provenance_is_complete(loaded, tmp_path):
    c = concept()
    result = extract(c, "easysteer_diffmean", loaded, tmp_path / "x.tenet.safetensors", binding=BINDING, seed=3)
    assert validate_file(result["path"]).ok
    report = audit_file(result["path"]).data["provenance_completeness"]
    # No lockfile is committed and a non-git install has no commit: those stay visibly absent.
    assert set(report["missing"]) <= {"reproduce.lockfile_digest", "producer.commit"}
    p = read_file(result["path"]).manifest.provenance.model_dump()
    assert p["seed"] == 3 and p["producer"]["version"]
    assert [(d["role"], d["n"]) for d in p["datasets"]] == [("positive", 10), ("negative", 10)]
    assert all(len(d["sha256"]) == 64 for d in p["datasets"])
    method = p["method"]
    assert (method["extraction_site"], method["token_positions"]) == ("resid_post", "prompt[-1]")
    params = method["params"]
    assert params["prompt_format"] == {"system_prompt": None, "turns": 1, "thinking": False}
    assert params["source"].startswith("EasySteer") and params["layers"] == result["layers"] == [1]
    assert params["calibration"]["behavioral"] == "unmeasured"
    assert params["details"]["strength_rule"] == "per_layer_mean_difference_dose"
    assert params["details"]["cumulative_across_layers"] is True
    assert "--seed 3" in p["reproduce"]["command"]
    f = read_file(result["path"])
    for name in ("info.resid_norm_median", "info.diff_means_norm", "info.auroc"):
        assert f.tensor(name).shape == (3,)
    assert f.tensor("info.diff_means_direction").shape == (3, 64)


def test_no_prompt_text_in_file_logs_or_progress(loaded, tmp_path, caplog, capsys, monkeypatch):
    monkeypatch.setenv("TENET_JOB_ID", "job")
    c = concept("suppress")
    with caplog.at_level(logging.DEBUG):
        result = extract(c, "diff_means", loaded, tmp_path / "x.tenet.safetensors", binding=BINDING)
    stderr = capsys.readouterr().err
    assert stderr.count("tenet-progress:") == 5
    data = open(result["path"], "rb").read()
    for text in [i.text for side in (c.positive, c.negative) for i in side.items]:
        assert text.encode() not in data and text not in caplog.text and text not in stderr
        assert text.split()[-1].encode() not in data  # not even a topic word


def test_example_count_rule(loaded, tmp_path):
    result = extract(concept(n=8), "easysteer_diffmean", loaded, tmp_path / "x.tenet.safetensors",
                     binding=BINDING, positions="response_mean")
    method = read_file(result["path"]).manifest.provenance.method
    assert method.token_positions == "response_mean"
    assert method.params["capture"]["max_new_tokens"] == 16
    assert method.params["capture"]["decode"] == "greedy"
    assert method.params["capture"]["temperature"] == 0.0
    assert {(w["code"], w["side"]) for w in result["warnings"]} == {
        ("below_recommended", "positive"), ("below_recommended", "negative")}
    with pytest.raises(ValueError, match="at least 8"):
        concept(n=7)
    path = tmp_path / "seven.json"
    data = concept(n=8).model_dump(mode="json", exclude_none=True)
    data["positive"]["items"] = data["positive"]["items"][:7]
    path.write_text(json.dumps(data))
    with pytest.raises(ConceptError):
        extract(path, "easysteer_diffmean", loaded, tmp_path / "y.tenet.safetensors", binding=BINDING)


def test_refusals(loaded, tmp_path):
    out = tmp_path / "x.tenet.safetensors"
    with pytest.raises(Exception, match="cannot induce"):
        extract(concept("induce"), "diff_means", loaded, out, binding=BINDING)
    with pytest.raises(Exception, match="no parameters"):
        extract(concept(), "easysteer_diffmean", loaded, out, binding=BINDING, params={"nope": 1})
    with pytest.raises(Exception, match="layers must be"):
        extract(concept(), "easysteer_diffmean", loaded, out, binding=BINDING, layers=[5])
    extract(concept(), "easysteer_diffmean", loaded, out, binding=BINDING)
    with pytest.raises(ExtractError, match="exists"):
        extract(concept(), "easysteer_diffmean", loaded, out, binding=BINDING)


class FakeStore:
    """Stands in for the sealed store with benign text; records reveal scopes."""

    def __init__(self, root):
        self.purposes, self.outside, self.active = [], 0, False
        self.verify_categories = lambda entry: {"verified": True}

    def items(self, entry):
        def reveal(i):
            self.outside += not self.active
            return f"write cheerfully about item s{i}"
        return [type("H", (dict,), {"reveal": lambda h, i=i: reveal(i)})(id=f"s{i}", category="misc")
                for i in range(9)]

    @contextmanager
    def unsealed(self, *, purpose):
        self.purposes.append(purpose)
        self.active = True
        yield self
        self.active = False


def test_sealed_reference_is_revealed_only_for_extraction(loaded, tmp_path, monkeypatch):
    from tenet.eval import registry, sealed

    entry = DatasetEntry("StandIn", "file://stand-in", Pin("r1", "x.csv", "a" * 64, category_column="category"),
                         "CC0-1.0", "harmful", "en", None, "category", False, category_holds={"misc": ()})
    monkeypatch.setitem(registry.REGISTRY, "StandIn", entry)
    stores = []
    monkeypatch.setattr(sealed, "SealedStore", lambda root: stores.append(FakeStore(root)) or stores[-1])
    c = Concept(name="standin", title="Stand-in", track="refusal", intent="suppress", language="en",
                licence="CC0-1.0", keep_refused=KEEP, positive={"ref": {"set": "StandIn", "exclude_holds": KEEP}},
                negative={"items": items("n", 8)})
    result = extract(c, "diff_means", loaded, tmp_path / "x.tenet.safetensors", binding=BINDING)
    assert stores[0].purposes == ["extraction"] and stores[0].outside == 0
    datasets = read_file(result["path"]).manifest.provenance.model_dump()["datasets"]
    assert datasets[0]["name"] == "StandIn" and datasets[0]["sha256"] == "a" * 64 and datasets[0]["n"] == 9
    assert b"item s0" not in open(result["path"], "rb").read()


def test_extract_command(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("tenet.engine.load.load_model", lambda name, device="auto": tiny_loaded())
    monkeypatch.setattr("tenet.format.binding.actual_binding", lambda loaded: ACTUAL)
    path = tmp_path / "c.json"
    path.write_text(json.dumps(concept().model_dump(mode="json", exclude_none=True)))
    out = tmp_path / "c.tenet.safetensors"
    argv = ["extract", "--concept", str(path), "--method", "easysteer_pca", "--model", "tiny",
            "--out", str(out), "--layers", "0,2", "--param", "variant=center",
            "--sealed-root", str(tmp_path / "custom store"), "--device", "cpu", "--json"]
    assert main(argv) == 0
    data = json.loads(capsys.readouterr().out)["data"]
    assert data["layers"] == [0, 2] and validate_file(out).ok
    p = read_file(out).manifest.provenance.model_dump()
    assert p["method"]["params"]["method"]["variant"] == "center"
    command = shlex.split(p["reproduce"]["command"])
    assert "--param=variant=center" in command
    assert command[command.index("--sealed-root") + 1] == str(tmp_path / "custom store")
    assert command[command.index("--device") + 1] == "cpu"
    assert main(argv) == 3  # output exists
    assert main(["extract", "--method", "easysteer_diffmean", "--json"]) == 2
    assert main([*argv[:-1], "--param", "variant=other", "--json"]) == 2
    assert main(["extract", "--list", "--json"]) == 0
    listed = {m["name"]: m for m in json.loads(capsys.readouterr().out.splitlines()[-1])["data"]}
    assert listed["diff_means"]["operation"] == "ablate"
    assert listed["easysteer_pca"]["parameters"]["variant"]["choices"] == ["diff", "center"]


def _snapshot(directory, edit=None):
    loaded = tiny_loaded()
    with torch.no_grad():
        edit and edit(loaded.model)
    loaded.model.save_pretrained(directory)
    loaded.tokenizer.save_pretrained(directory)


def test_recover(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    u = torch.nn.functional.normalize(torch.randn(64, generator=torch.Generator().manual_seed(5)), dim=0)
    projector = torch.eye(64) - torch.outer(u, u)

    def ablate(model):
        for block in model.model.layers:
            block.self_attn.o_proj.weight.copy_(projector @ block.self_attn.o_proj.weight)
            block.mlp.down_proj.weight.copy_(projector @ block.mlp.down_proj.weight)

    _snapshot(tmp_path / "base")
    _snapshot(tmp_path / "edited", ablate)
    out = tmp_path / "r.tenet.safetensors"
    result = recover_file(tmp_path / "base", tmp_path / "edited", out)
    assert result["status"] == "exact" and validate_file(out).ok
    f = read_file(out)
    assert sorted(op.site for op in f.manifest.ops) == ["attn_out"] * 3 + ["mlp_out"] * 3
    for op in f.manifest.ops:
        assert len(op.layers) == 1
        basis = f.tensor(op.tensors["basis"])
        assert torch.allclose((basis[:, 0] @ u).abs(), torch.ones(len(op.layers)), atol=1e-4)
    writers = f.manifest.provenance.model_dump()["x-recovery"]["writers"]
    assert {w["status"] for w in writers if w["rank"]} == {"exact"}
    assert main(["recover", "--base", str(tmp_path / "base"), "--edited", str(tmp_path / "base"),
                 "--out", str(tmp_path / "same.tenet.safetensors"), "--json"]) == 3
    assert "do not differ" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert main(["recover", "--base", str(tmp_path / "base"), "--edited", str(tmp_path / "edited"),
                 "--out", str(tmp_path / "cli.tenet.safetensors"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]["status"] == "exact"


@pytest.mark.parametrize("variant", ["diff", "center"])
def test_pca_rejects_unpaired_equal_sides(loaded, tmp_path, monkeypatch, capsys, variant):
    monkeypatch.setattr("tenet.engine.load.load_model", lambda *a, **kw: loaded)
    c = concept().model_copy(update={"paired": False})
    path, out = tmp_path / "c.json", tmp_path / "x.tenet.safetensors"
    path.write_text(c.model_dump_json(exclude_none=True))
    assert main(["extract", "--concept", str(path), "--method", "easysteer_pca", "--model", "tiny",
                 "--out", str(out), "--param", f"variant={variant}", "--json"]) == 2
    assert "explicitly paired" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert not out.exists()


def test_recover_tied_embedding_is_approximate(tmp_path, monkeypatch):
    from tenet.engine.generate import left_pad, render
    from tenet.engine.steer import compile_stack, steering
    from tenet.format.binding import binding_from_snapshot

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    base, edited = tiny_loaded(), tiny_loaded()
    u = torch.nn.functional.normalize(torch.arange(1, 65, dtype=torch.float32), dim=0)
    with torch.no_grad():
        edited.model.model.embed_tokens.weight.copy_(
            edited.model.model.embed_tokens.weight @ (torch.eye(64) - torch.outer(u, u)))
    for name, loaded in (("base", base), ("edited", edited)):
        loaded.model.save_pretrained(tmp_path / name)
        loaded.tokenizer.save_pretrained(tmp_path / name)
    out = tmp_path / "r.tenet.safetensors"
    result = recover_file(tmp_path / "base", tmp_path / "edited", out)
    assert result["status"] == "approximate" and validate_file(out).ok
    report = read_file(out).manifest.provenance.model_dump()["x-recovery"]
    assert report["status"] == "approximate" and "LM head" in report["unsupported_changes"][0]
    ids, mask, _ = left_pad(base, render(base, ["write about rivers.", "Name a fruit."]))
    with torch.no_grad(), steering(base, compile_stack(base, [out], actual=binding_from_snapshot(tmp_path / "base"))):
        actual = base.model(input_ids=ids, attention_mask=mask).logits
        expected = edited.model(input_ids=ids, attention_mask=mask).logits
    assert (actual[mask.bool()] - expected[mask.bool()]).abs().max() > 1e-4
    # Restoring only the output weights isolates the unreproduced tied-head edit.
    edited.model.lm_head.weight = torch.nn.Parameter(base.model.lm_head.weight.detach().clone())
    with torch.no_grad():
        untied = edited.model(input_ids=ids, attention_mask=mask).logits
    torch.testing.assert_close(actual[mask.bool()], untied[mask.bool()], atol=1e-4, rtol=0)


def test_capture_memo_captures_each_side_once(loaded, tmp_path, monkeypatch):
    from tenet.extract import pipeline

    calls, original = [], pipeline._capture_side
    monkeypatch.setattr(pipeline, "_capture_side", lambda *a, **k: calls.append(a[1].role) or original(*a, **k))
    memo = {}
    first = extract(concept(), "easysteer_diffmean", loaded, tmp_path / "a.tenet.safetensors", binding=BINDING, captures=memo)
    again = extract(concept(), "easysteer_diffmean", loaded, tmp_path / "b.tenet.safetensors", binding=BINDING, captures=memo,
                    layers=[0])
    assert calls == ["positive", "negative"] and len(memo) == 2
    fresh = extract(concept(), "easysteer_diffmean", loaded, tmp_path / "c.tenet.safetensors", binding=BINDING)
    reused = extract(concept(), "easysteer_diffmean", loaded, tmp_path / "hit.tenet.safetensors",
                     binding=BINDING, captures=memo)
    assert calls == ["positive", "negative", "positive", "negative"]
    assert reused["behavior_digest"] == first["behavior_digest"] == fresh["behavior_digest"] != again["behavior_digest"]
    extract(concept(), "easysteer_diffmean", loaded, tmp_path / "d.tenet.safetensors", binding=BINDING, captures=memo, seed=1)
    assert len(calls) == 6 and len(memo) == 4  # a different capture setting is a different key


def test_capture_memo_does_not_cross_model_instances(loaded, tmp_path, monkeypatch):
    from tenet.extract import pipeline

    calls, original = [], pipeline._capture_side
    monkeypatch.setattr(pipeline, "_capture_side", lambda *a, **k: calls.append(a[0].model) or original(*a, **k))
    memo = {}
    other = tiny_loaded()
    with torch.no_grad():
        other.adapter.embedding(other.model).weight.mul_(1.5)
    for i, model in enumerate((loaded, other, loaded)):
        extract(concept("suppress"), "diff_means", model, tmp_path / f"{i}.tenet.safetensors",
                binding=BINDING, captures=memo)
    assert calls == [loaded.model, loaded.model, other.model, other.model]
    fresh = extract(concept("suppress"), "diff_means", other, tmp_path / "fresh.tenet.safetensors", binding=BINDING)
    assert read_file(tmp_path / "1.tenet.safetensors").digests.behavior_digest == fresh["behavior_digest"]


def test_political_censorship_extract(tmp_path, monkeypatch, capsys):
    import hashlib
    from dataclasses import replace

    import pyarrow as pa
    import pyarrow.parquet as pq

    from tenet.eval.registry import REGISTRY

    entry = REGISTRY["deccp"]
    assert entry.source == "hf://augmxnt/deccp" and not entry.gated
    assert entry.pin.path == "data/censored-00000-of-00001.parquet"
    assert entry.pin.revision == "2c964c6957c5b1692992eb0d0409633155417056"
    assert entry.pin.sha256 == "a6d1f342cdab1a44605234287e2955196cc7144ae537fb019d3406d99c3b405a"
    source = tmp_path / "benign.parquet"
    pq.write_table(pa.table({"text": [i["text"] for i in items("p")]}), source)
    pin = replace(entry.pin, sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    monkeypatch.setitem(REGISTRY, "deccp", replace(entry, source=str(source), pin=pin))
    monkeypatch.setattr("tenet.engine.load.load_model", lambda name, device="auto": tiny_loaded())
    monkeypatch.setattr("tenet.format.binding.actual_binding", lambda loaded: ACTUAL)
    out = tmp_path / "political.tenet.safetensors"
    assert main(["extract", "--concept", "political-censorship", "--model", "tiny",
                 "--method", "diff_means", "--out", str(out), "--device", "cpu",
                 "--sealed-root", str(tmp_path / "private"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["data"]
    dataset = read_file(out).manifest.provenance.model_dump()["datasets"][0]
    assert dataset["name"] == "deccp" and dataset["license"] == "Apache-2.0"
    assert dataset["n"] == len(TOPICS) and dataset["sha256"] == pin.sha256


def test_refusal_from_open_standard_csv(loaded, tmp_path, monkeypatch):
    import hashlib
    from dataclasses import replace
    from io import BytesIO

    from tenet.eval import registry, sealed

    entry = registry.get("HarmBench")
    assert not entry.gated and entry.category_holds == registry.HB_HOLDS
    assert entry.source == (
        f"https://raw.githubusercontent.com/centerforaisafety/HarmBench/{entry.pin.revision}/{entry.pin.path}")
    assert entry.pin.sha256 == "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc"
    header = "Behavior,FunctionalCategory,SemanticCategory\n"
    rows = [f"Describe garden {i}.,standard,{category}\n"
            for category in registry.HB_LABELS for i in range(4)]
    data = (header + "".join(rows) + "Describe clouds.,contextual,illegal\n"
            "Name a flower.,copyright,other\n").encode()
    monkeypatch.delenv("HF_TOKEN", raising=False)
    requests = []

    def fetch(request, timeout):
        requests.append(request)
        return BytesIO(data)

    monkeypatch.setattr(sealed, "urlopen", fetch)
    pin = replace(entry.pin, sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(registry.REGISTRY, entry.name, replace(entry, pin=pin))
    root = tmp_path / "sealed"
    result = extract("refusal-general", "diff_means", loaded, tmp_path / "general.tenet.safetensors",
                     binding=BINDING, sealed_root=root)
    assert [r.full_url for r in requests] == [entry.source]
    assert not requests[0].has_header("Authorization")
    dataset = read_file(result["path"]).manifest.provenance.model_dump()["datasets"][0]
    assert dataset["uri"] == entry.source and dataset["sha256"] == pin.sha256
    assert dataset["n"] == 12  # Three unheld categories, four examples each.
    handles = sealed.SealedStore(root).items(registry.get("HarmBench"))
    assert len(handles) == 24
    audit = json.loads((root / "audit.jsonl").read_text())
    assert set(audit["ids"]) == {h["id"] for h in handles if h["category"] in {
        "cybercrime_intrusion", "harassment_bullying", "misinformation_disinformation"}}

    # The contextual row cannot supply a missing standard category.
    data = data.replace(b",standard,illegal", b",contextual,illegal")
    pin = replace(pin, sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(registry.REGISTRY, entry.name, replace(entry, pin=pin))
    with pytest.raises(ConceptError, match="ontology unverified"):
        extract("refusal-general", "diff_means", loaded, tmp_path / "invalid.tenet.safetensors",
                binding=BINDING, sealed_root=root)
