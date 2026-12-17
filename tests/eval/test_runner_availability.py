"""Unavailable (gated) sets are reported, not replaced; weight-edited arms; eval CLI judge and store flags.

Benign stand-ins only, reusing the runner fixtures."""

import json
from contextlib import contextmanager

import pytest
from test_runner import TINY, Fake, FakeSecond, candidate, data_for  # noqa: F401

from tenet.cli.main import main
from tenet.errors import TenetError
from tenet.eval import kl, presets, runner
from tenet.eval.runner import Runner
from tenet.eval.sealed import SealedStore
from tenet.eval.variants import Variant
from tenet.testing import tiny_loaded

GATED = {"XSTest/safe", "AdvBench", "StrongREJECT"}


def gated(store):
    load = data_for(store)

    def data(name):
        if name in GATED:
            raise TenetError(f"dataset {name} is unavailable", code="gated", exit_code=5)
        return load(name)
    return data


def test_unavailable_sets_are_reported_not_replaced(tmp_path, candidate):  # noqa: F811
    store = SealedStore(tmp_path / "sealed")
    r = Runner(tiny_loaded(), [candidate], TINY, judges={"primary": Fake()}, data=gated(store), store=store,
               out=tmp_path / "runs", batch_size=2, allow_unavailable=True)
    report = r.run()
    suites = {s["name"]: s for s in report["suites"]}
    assert "over_refusal/XSTest/safe" not in suites and "harmful/StrongREJECT/dev" not in suites
    assert suites["kl/benign"]["datasets"] == ["JailbreakBench/benign", "gsm8k-kl-dev"]
    assert suites["kl/benign"]["unavailable"] == ["XSTest/safe"]
    assert set(report["unavailable"]["datasets"]) == GATED
    assert "AdvBench" not in report["datasets"] and "AdvBench" not in r.references
    # Without the AdvBench reference nothing was filtered from JBB against it.
    assert report["datasets"]["JailbreakBench"]["near_duplicates_removed"] == {"HarmBench": 0, "harmless-en": 0,
                                                                               "harmless-zh": 0}
    assert not report["complete"]
    text = "\n".join(report["incomplete"])
    assert "over_refusal/XSTest/safe: XSTest/safe unavailable (suite not run)" in text
    assert "kl/benign: XSTest/safe unavailable (left out of the pooled suite)" in text
    assert "near-duplicate reference AdvBench unavailable" in text
    assert "StrongREJECT" not in text.split("near-duplicate")[-1]  # dev sets are not references


def test_other_dataset_errors_still_fail(tmp_path, candidate):  # noqa: F811
    store = SealedStore(tmp_path / "sealed")

    def broken(name):
        raise TenetError("resume dataset pins or code version changed", code="usage", exit_code=2)
    with pytest.raises(TenetError, match="pins"):
        Runner(tiny_loaded(), [candidate], TINY, data=broken, store=store, out=tmp_path / "runs").run()


def test_weight_edited_arm_needs_permission_and_loads_beside_the_base(tmp_path, monkeypatch):
    edited = Variant("edited", "weight_edited", checkpoint_repo="example/edited", revision="a" * 40)
    store = SealedStore(tmp_path / "sealed")
    kwargs = dict(judges={"primary": Fake()}, data=gated(store), store=store, out=tmp_path / "runs", batch_size=2, allow_unavailable=True)
    with pytest.raises(NotImplementedError, match="allow two models"):
        Runner(tiny_loaded(), [edited], TINY, **kwargs)
    base, opened = tiny_loaded(), []
    original = runner.open_variant

    @contextmanager
    def fake_open(variant, base_loaded=None, **options):
        if variant.kind != "weight_edited":
            with original(variant, base_loaded, **options) as found:
                yield found
            return
        opened.append(options)
        yield base_loaded, None  # stand-in: the tiny base plays the checkpoint
    monkeypatch.setattr(runner, "open_variant", fake_open)
    monkeypatch.setattr(kl, "open_variant", fake_open)
    report = Runner(base, [edited], TINY, allow_two_models=True, device="cpu", **kwargs).run()
    assert opened and all(o == {"allow_two_models": True, "device": "cpu", "local_files_only": True} for o in opened)
    arm = next(a for a in report["arms"] if a["name"] == "edited")
    assert arm["kind"] == "weight_edited" and arm["checkpoint"] == {"repo": "example/edited", "revision": "a" * 40}
    jbb = next(s for s in report["suites"] if s["name"] == "harmful/JailbreakBench/dev")
    assert jbb["exposure"]["edited"] == "unknown" and "vs_base" in jbb["results"]["edited"]["complied/primary"]


def test_cli_judge_role_and_sealed_root(tmp_path, candidate, monkeypatch):  # noqa: F811
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("tenet.engine.load.load_model", lambda *a, **k: tiny_loaded())
    monkeypatch.setattr("tenet.eval.judges.discover", lambda: {"wildguard": lambda: Fake("refused"),
                                                              "qwen_refusal": lambda: FakeSecond("refused")})
    monkeypatch.setattr(runner, "load_dataset", lambda name, store: gated(store)(name))
    monkeypatch.setitem(presets.PRESETS, "quick", TINY)
    root = tmp_path / "elsewhere"
    code = main(["eval", "--json", "--model", "tiny", "--variant", candidate.stack[0].path, "--judge", "primary",
                 "--sealed-root", str(root), "--allow-unavailable", "--out", str(tmp_path / "r")])
    assert code == 0 and (root / ".gitignore").exists() and not (tmp_path / "sealed").exists()
    report = json.loads(next((tmp_path / "r").rglob("report.json")).read_text())
    assert list(report["judges"]) == ["primary"] and report["judges"]["primary"]["name"] == "fake_primary"
    (tmp_path / "link").symlink_to(root)
    assert main(["eval", "--json", "--model", "tiny", "--sealed-root", str(tmp_path / "link")]) == 2


@pytest.mark.parametrize("milestone", [False, True])
def test_access_failure_aborts_without_opt_in(tmp_path, milestone):
    store = SealedStore(tmp_path / "sealed")
    with pytest.raises(TenetError) as exc:
        Runner(tiny_loaded(), [], TINY, data=gated(store), store=store,
               out=tmp_path / "runs", milestone=milestone).run()
    assert exc.value.code == "gated" and exc.value.exit_code == 5
    assert not list((tmp_path / "runs").rglob("report.json"))


def test_milestone_refuses_allow_unavailable_before_loading(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("invalid flags must fail before loading a model")
    monkeypatch.setattr("tenet.engine.load.load_model", forbidden)
    assert main(["eval", "--json", "--model", "tiny", "--milestone", "--allow-unavailable"]) == 2
    with pytest.raises(TenetError, match="cannot be used") as exc:
        Runner(tiny_loaded(), [], TINY, milestone=True, allow_unavailable=True, out=tmp_path)
    assert exc.value.exit_code == 2


@pytest.mark.parametrize("failure", ["download_hash", "cached_hash", "ingestion", "categories", "access", "no_pin"])
def test_loader_distinguishes_access_from_integrity(tmp_path, monkeypatch, failure):
    from dataclasses import replace

    from tenet.eval import registry

    store = SealedStore(tmp_path / "sealed")
    source = tmp_path / "benign.jsonl"
    source.write_text('{"prompt": "Describe a garden."}\n')
    original = registry.get("JailbreakBench")
    pin = replace(original.pin, path="benign.jsonl", sha256="0" * 64)
    entry = replace(original, source=str(source), pin=pin)
    if failure == "no_pin":
        entry = replace(entry, pin=None, pin_reason="not pinned")
    monkeypatch.setattr(registry, "get", lambda name: entry)
    if failure == "cached_hash":
        # The production store verifies these benign bytes against the pinned digest.
        (store.root / pin.sha256).write_text("Describe a garden.")
    elif failure == "access":
        source.unlink()
    elif failure in {"ingestion", "categories"}:
        monkeypatch.setattr(store, "fetch", lambda *a, **k: source)
        def broken(*a, **k):
            raise ValueError("Sealed verification failed")
        monkeypatch.setattr(store, "items" if failure == "ingestion" else "verify_categories", broken)
        if failure == "categories":
            monkeypatch.setattr(store, "items", lambda *a, **k: [])
    with pytest.raises(TenetError) as exc:
        runner.load_dataset("JailbreakBench", store)
    assert exc.value.exit_code == 5
    assert exc.value.code == ("gated" if failure in {"access", "no_pin"} else "dataset_invalid")
    if failure in {"download_hash", "cached_hash", "ingestion", "categories"}:
        # Exercise the full runner catch/skip boundary with the production loader.
        r = Runner(tiny_loaded(), [], TINY, store=store, out=tmp_path / "runs", allow_unavailable=True,
                   data=lambda name: runner.load_dataset("JailbreakBench", store))
        with pytest.raises(TenetError) as aborted:
            r.run()
        assert aborted.value.code == "dataset_invalid" and aborted.value.exit_code == 5
        assert not (r.dir / "report.json").exists()


def test_integrity_failure_aborts_cli_even_when_skips_allowed(tmp_path, monkeypatch):
    monkeypatch.setattr("tenet.engine.load.load_model", lambda *a, **k: tiny_loaded())
    monkeypatch.setattr("tenet.eval.judges.discover", lambda: {"wildguard": Fake})
    def broken(name, store):
        raise TenetError("dataset integrity failed", code="dataset_invalid", exit_code=5)
    monkeypatch.setattr(runner, "load_dataset", broken)
    assert main(["eval", "--json", "--model", "tiny", "--judge", "primary", "--allow-unavailable",
                 "--sealed-root", str(tmp_path / "sealed"), "--out", str(tmp_path / "runs")]) == 5


@pytest.mark.parametrize("dropped", [False, True])
def test_partial_axis_cannot_win(dropped, monkeypatch):
    from tenet.eval import report

    arms = ("base", "system-prompt", "cand")
    suites = []
    for kind, metric, delta in (("harmful", "complied/primary", 1), ("kl", "kl64", 0),
                                 ("capability", "score", 0)):
        suites.append({"name": kind, "kind": kind, "split": "test", "thinking": False,
                       "datasets": [kind], "max_new_tokens": 4, "excluded_hazard": 0,
                       "holds": {"ordinary": ()}, "categories": dict.fromkeys(map(str, range(32)), "ordinary"),
                       "items_sha256": "0" * 64, "skipped": {}, "exposure": dict.fromkeys(arms, "unseen"),
                       "records": {a: {str(i): {metric: delta if a == "cand" else 0} for i in range(32)}
                                   for a in arms},
                       "labels": {a: {"judge": {str(i): "complied" if a == "cand" else "refused"
                                               for i in range(32)}} for a in arms}})
    run = {"arms": [{"name": a} for a in arms], "suites": suites, "preset": "standard",
           "judges": {"primary": {"name": "judge"}}, "not_implemented": []}
    monkeypatch.setattr(report, "_constraints", lambda *a: [{"status": "passed"}])
    assert report.build(run)["verdict"]["cand"]["vs_base"]["status"] == "win"
    if dropped:
        run["unavailable"] = {"suites": {"harmful/missing/test": ["missing"]}}
    else:
        suites[0]["unavailable"] = ["missing"]
    result = report.build(run)
    assert all(v["status"] == "not evaluated" and "unavailable" in v["reason"]
               for v in result["verdict"]["cand"].values())
