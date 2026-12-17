"""Benign offline conformance tests using tiny random-weight Qwen models."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from shutil import copyfile
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from tenet.engine.generate import generate
from tenet.engine.session import role_spans
from tenet.engine.steer import StackItem, compile_stack, steering
from tenet.format.binding import actual_binding
from tenet.format.build import FileBuilder, Profile, additive
from tenet.format.errors import TenetFormatError
from tenet.serve.app import TextParts, create_app, header_summary
from tenet.serve.naming import Selection, parse, render
from tenet.serve.profiles import Registry
from tenet.testing import tiny_loaded


@pytest.fixture(params=["qwen3", "qwen3_5"])
def setup(tmp_path, request, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    loaded = tiny_loaded(request.param)
    root = tmp_path / "base"
    loaded.model.save_pretrained(root)
    loaded.tokenizer.save_pretrained(root)
    loaded.model.config._name_or_path = str(root)
    actual = actual_binding(loaded)
    binding = {k: getattr(actual, k) for k in ("weights_digest", "tokenizer_digest",
               "chat_template_digest", "dims", "source", "architecture", "model_family")}
    directory = tmp_path / "files"
    directory.mkdir()
    for alias, sign in (("style", 1), ("other", -1)):
        FileBuilder(alias, binding).add(additive(
            "push", [1], torch.full((1, 64), 3.0 * sign), unit="abs",
            strength={"default": 1.0, "min": 0.0, "max": 2.0})).save(directory / f"{alias}.tenet.safetensors")
    return loaded, directory, actual


def body(loaded, suffix="", **kwargs):
    return {"model": loaded.spec.name + suffix,
            "messages": [{"role": "user", "content": "Name a fruit."}],
            "max_tokens": 6, **kwargs}


def test_grammar():
    base, stack = parse("qwen3.5-4b+refusal-off@0.8+pirate")
    assert base == "qwen3.5-4b" and stack == [Selection("refusal-off", 0.8), Selection("pirate")]
    assert render(base, stack) == "qwen3.5-4b+refusal-off@0.8+pirate"
    for strength in (0.0, -0.5, 1e-20, 1e20):
        assert parse(render("base", [Selection("style", strength)]))[1][0].strength == strength
    for bad in ("", "+style", "base+", "base+a@@1", "base+a@nan", "base+a@inf",
                "base+a@", "base+a@1.2.3", "base+../a", "base +a", "base@1", "base+a@1e999"):
        with pytest.raises(ValueError):
            parse(bad)
    with pytest.raises(ValueError):
        parse("base+a+b+c+d+e")
    assert len(parse("base+a+b+c+d+e", max_files=5)[1]) == 5


def test_direct_parity_stream_and_disclosure(setup, monkeypatch):
    loaded, directory, actual = setup
    app = create_app(loaded, directory, actual=actual)
    compiled = compile_stack(loaded, [StackItem(directory / "style.tenet.safetensors")], actual=actual)
    direct = generate(loaded, [[{"role": "user", "content": "Name a fruit."}]],
                      max_new_tokens=6, steering=compiled)
    stock = generate(loaded, ["Name a fruit."], max_new_tokens=6)
    assert stock.token_ids != direct.token_ids
    generated = []
    original = loaded.model.generate

    def record(**kwargs):
        result = original(**kwargs)
        generated.append(result.sequences[:, kwargs["input_ids"].shape[1]:].tolist())
        return result

    monkeypatch.setattr(loaded.model, "generate", record)
    with TestClient(app) as client:
        result = client.post("/v1/chat/completions", json=body(loaded, "+style"))
        assert result.status_code == 200, result.text
        data = result.json()
        assert generated[-1] == direct.token_ids
        assert data["choices"][0]["message"]["content"] == direct.text[0]
        assert data["usage"]["completion_tokens"] == len(direct.token_ids[0])
        report = data["tenet"]
        assert header_summary(report) == json.loads(result.headers["x-tenet-stack"])
        assert "binding" not in json.loads(result.headers["x-tenet-stack"])
        assert report["files"][0]["behavior_digest"] == compiled.report["files"][0]["behavior_digest"]
        assert report["files"][0]["ops"][0]["effective_strength"] == 1.0
        assert not report["clamps"] and not report["downgrades"]
        streamed = client.post("/v1/chat/completions", json=body(loaded, "+style", stream=True))
        events = [json.loads(line[6:]) for line in streamed.text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        assert streamed.text.endswith("data: [DONE]\n\n")
        assert "".join(e["choices"][0]["delta"].get("content", "") for e in events) == direct.text[0]
        assert all({k: v for k, v in e["tenet"].items() if k != "seed"} ==
                   {k: v for k, v in report.items() if k != "seed"} for e in events)
        plain = client.post("/v1/chat/completions", json=body(loaded)).json()
        assert plain["choices"][0]["message"]["content"] == stock.text[0]


def test_controls_profiles_hotload_auth_and_limits(setup, tmp_path):
    loaded, directory, actual = setup
    profile = Profile.from_files(name="mix", files=[{"path": "style.tenet.safetensors", "strength": 0.5}], base_dir=directory)
    profile.save(directory / "mix.json")
    with TestClient(create_app(loaded, directory, token="secret", actual=actual)) as client:
        assert client.get("/v1/models").status_code == 401
        client.headers["Authorization"] = "Bearer secret"
        names = [m["id"] for m in client.get("/v1/models").json()["data"]]
        assert loaded.spec.name + "+mix" in names
        result = client.post("/v1/chat/completions", json=body(loaded, "+mix")).json()
        assert result["tenet"]["files"][0]["ops"][0]["effective_strength"] == 0.5
        for stack in ([], [{"file": "style"}]):
            rejected = client.post("/v1/chat/completions", json=body(loaded, "+other", tenet={"stack": stack}))
            assert rejected.status_code == 400
            assert rejected.json()["detail"] == "use either model-name selections or tenet.stack, not both"
        for force in (False, True):
            request = body(loaded, tenet={"stack": [{"file": "style", "strength": 3}], "force": force})
            result = client.post("/v1/chat/completions", json=request).json()
            assert result["tenet"]["files"][0]["file"] == "style"
            assert result["tenet"]["files"][0]["ops"][0]["effective_strength"] == (3 if force else 2)
            assert bool(result["tenet"]["clamps"]) == (not force)
            assert bool(result["tenet"]["forced_strengths"]) == force
        assert client.delete("/tenet/registry/style").status_code == 200
        assert client.post("/v1/chat/completions", json=body(loaded, "+style")).status_code == 400
        assert client.post("/tenet/registry/load", json={"path": "style.tenet.safetensors"}).status_code == 200
        assert client.post("/v1/chat/completions", json=body(loaded, "+style")).status_code == 200
        # Profiles are immutable snapshots; unloading a named file doesn't mutate them.
        assert client.post("/v1/chat/completions", json=body(loaded, "+mix")).status_code == 200
        assert client.post("/tenet/registry/load", json={"path": "../base/config.json"}).status_code == 400
        assert client.post("/v1/chat/completions", json=body(loaded, "+missing")).status_code == 400
        assert client.post("/v1/chat/completions", json=body(loaded, tenet={"stack": [{"file": "mix"}, {"file": "style"}]})).status_code == 400
    with pytest.raises(ValueError, match="limit"):
        Registry(loaded, directory, actual=actual, max_registered=1)


def test_concurrent_stacks_do_not_mix(setup):
    loaded, directory, actual = setup
    with TestClient(create_app(loaded, directory, actual=actual)) as client:
        requests = [body(loaded, suffix, temperature=0.8, seed=7) for suffix in ("+style", "+other", "")]
        expected = [client.post("/v1/chat/completions", json=r).json()["choices"] for r in requests]
        assert expected[0] != expected[1]
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(client.post, "/v1/chat/completions", json=r) for r in requests * 2]
            assert [f.result().json()["choices"] for f in futures] == expected * 2
        assert all(not layer._forward_hooks for layer in loaded.blocks)


def test_sampling_stop_thinking_and_errors(setup):
    loaded, directory, actual = setup
    with TestClient(create_app(loaded, directory, actual=actual)) as client:
        request = body(loaded, temperature=0.8, top_p=0.3, seed=19)
        a = client.post("/v1/chat/completions", json=request).json()
        b = client.post("/v1/chat/completions", json=request).json()
        assert a["choices"] == b["choices"]
        stock = client.post("/v1/chat/completions", json=body(loaded)).json()["choices"][0]["message"]["content"]
        stopped = client.post("/v1/chat/completions", json=body(loaded, stop=stock[:1])).json()
        assert stopped["choices"][0]["message"]["content"] == ""
        assert stopped["choices"][0]["finish_reason"] == "stop"
        assert client.post("/v1/chat/completions", json=body(loaded, stop="")).status_code == 400
        assert client.post("/v1/chat/completions", json=body(loaded, thinking=True)).status_code == 200
        assert client.post("/v1/chat/completions", json=body(loaded, tools=[])).status_code == 400
        assert client.post("/v1/chat/completions", json=body(loaded, top_p=0)).status_code == 422


def test_incremental_thinking_and_stop_delimiters():
    emitted = []
    parts = TextParts(lambda k, t: emitted.append((k, t)), ["END"])
    for chunk in ("<thi", "nk>quiet", " thought</thi", "nk>blue E", "NDextra"):
        parts.feed(chunk)
    assert "".join(t for k, t in emitted if k == "content") == "blue "
    assert "".join(t for k, t in emitted if k == "reasoning_content") == "quiet thought"
    assert parts.stopped


def test_tools_are_forwarded_to_supported_template(setup, monkeypatch, tmp_path):
    loaded, _, _ = setup
    empty = tmp_path / "empty"
    empty.mkdir()
    original = loaded.tokenizer.apply_chat_template
    seen = []
    loaded.tokenizer.chat_template = "{% if tools %}tools enabled{% endif %}" + loaded.tokenizer.chat_template
    actual = actual_binding(loaded)
    binding = {k: getattr(actual, k) for k in ("weights_digest", "tokenizer_digest",
               "chat_template_digest", "dims", "source", "architecture", "model_family")}
    FileBuilder("roles", binding, phases={"markers": {}, "roles": "template_spans", "fallback": "refuse"}).add(
        additive("push", [1], torch.ones(1, 64), unit="abs", apply={"roles": ["assistant"]})
    ).save(empty / "roles.tenet.safetensors")

    def template(messages, **kwargs):
        seen.append(kwargs)
        return original(messages, **kwargs)

    monkeypatch.setattr(loaded.tokenizer, "apply_chat_template", template)
    captured, outputs = [], []

    @contextmanager
    def record_steering(model, compiled, **kwargs):
        captured.append(kwargs["role_spans"])
        before, after = [], []
        def capture(target):
            def hook(module, args, output):
                target.append((output[0] if isinstance(output, tuple) else output).detach().clone())
            return hook
        first = loaded.blocks[1].register_forward_hook(capture(before))
        try:
            with steering(model, compiled, **kwargs):
                last = loaded.blocks[1].register_forward_hook(capture(after))
                try:
                    yield
                finally:
                    last.remove()
        finally:
            first.remove()
        outputs.append((before[0], after[0]))

    monkeypatch.setattr("tenet.serve.app.steering", record_steering)
    tools = [{"type": "function", "function": {"name": "fruit", "parameters": {"type": "object"}}}]
    with TestClient(create_app(loaded, empty, actual=actual)) as client:
        result = client.post("/v1/chat/completions", json=body(loaded, "+roles", tools=tools, thinking=True))
        assert result.status_code == 200, result.text
    assert any(k.get("tools") == tools and k.get("enable_thinking") is True for k in seen)
    # Use the engine helper with the identical tool-aware renderer as an oracle.
    tool_adapter = SimpleNamespace(chat_text=lambda tok, messages, **kw: original(
        messages, tools=tools, enable_thinking=kw["thinking"], tokenize=False,
        add_generation_prompt=kw.get("add_generation_prompt", True)))
    expected = role_spans(SimpleNamespace(tokenizer=loaded.tokenizer, adapter=tool_adapter),
                          body(loaded)["messages"], thinking=True)
    assert captured == [[expected]]
    before, after = outputs[0]
    for start, end, role in expected:
        delta = after[:, start:end] - before[:, start:end]
        torch.testing.assert_close(delta, torch.ones_like(delta) if role == "assistant" else torch.zeros_like(delta))


def test_cache_is_bounded_and_admission_is_atomic(setup):
    loaded, directory, actual = setup
    registry = Registry(loaded, directory, actual=actual, cache_size=2)
    first, _ = registry.resolve([Selection("style")])
    assert registry.resolve([Selection("style")])[0] is first
    registry.resolve([Selection("style", 0.5)])
    registry.resolve([Selection("other")])
    assert len(registry.cache) == 2
    (directory / "style.tenet.safetensors").write_bytes(b"invalid stand-in")
    with pytest.raises(TenetFormatError):
        registry.load("style.tenet.safetensors")
    assert "style" in registry.entries and len(registry.cache) == 2
    # Existing snapshots remain available if a rejected on-disk replacement is corrupt.
    assert registry.resolve([Selection("style")])[1]["files"][0]["file"] == "style"


def test_alias_ownership_startup_and_hotload(setup):
    loaded, directory, actual = setup
    profile = Profile.from_files(name="style", files=[{"path": "other.tenet.safetensors"}], base_dir=directory)
    registry = Registry(loaded, directory, actual=actual)
    assert registry.load("style.tenet.safetensors") == "style"
    original = registry.entries["style"]
    profile.save(directory / "collision.json")
    with pytest.raises(ValueError, match="alias already registered by"):
        Registry(loaded, directory, actual=actual)
    with pytest.raises(ValueError, match="alias already registered by"):
        registry.load("collision.json")
    assert registry.entries["style"] is original
    profile.name = "mix"
    profile.save(directory / "collision.json")
    registry.load("collision.json")
    assert registry.load("collision.json") == "mix"
    profile.save(directory / "second.json")
    with pytest.raises(ValueError, match="alias already registered by"):
        registry.load("second.json")


def test_profile_snapshot_rechecks_pinned_digest(setup, monkeypatch):
    loaded, directory, actual = setup
    registry = Registry(loaded, directory, actual=actual)
    Profile.from_files(name="mix", files=[{"path": "style.tenet.safetensors"}], base_dir=directory).save(directory / "mix.json")
    from tenet.serve import profiles
    real_read = profiles.read_file
    monkeypatch.setattr(profiles, "read_file", lambda path: real_read(directory / "other.tenet.safetensors"))
    with pytest.raises(TenetFormatError, match="profile_digest_mismatch"):
        registry.load("mix.json")
    assert "mix" not in registry.entries


def test_duplicate_behaviors_and_distinct_same_basename(setup):
    loaded, directory, actual = setup
    copyfile(directory / "style.tenet.safetensors", directory / "copy.tenet.safetensors")
    registry = Registry(loaded, directory, actual=actual)
    with pytest.raises(ValueError, match="only once"):
        registry.resolve([Selection("style"), Selection("copy")])
    for folder, source in (("a", "style"), ("b", "other")):
        (directory / folder).mkdir()
        copyfile(directory / f"{source}.tenet.safetensors", directory / folder / "x.tenet.safetensors")
    Profile.from_files(name="mix", files=[{"path": f"{folder}/x.tenet.safetensors"} for folder in ("a", "b")],
                       base_dir=directory).save(directory / "mix.json")
    registry.load("mix.json")
    assert len(registry.resolve([Selection("mix")])[1]["files"]) == 2


def test_force_strength_does_not_force_binding(setup, monkeypatch):
    loaded, directory, actual = setup
    registry = Registry(loaded, directory, actual=actual)
    calls = []
    def compile(*args, **kwargs):
        calls.append(kwargs)
        return compile_stack(*args, **kwargs)
    monkeypatch.setattr("tenet.serve.profiles.compile_stack", compile)
    registry.resolve([Selection("style", 3)], force=True)
    assert calls[0]["force_strength"] is True and calls[0]["force_binding"] is False


def test_optional_seed_and_common_openai_fields(setup, monkeypatch):
    loaded, directory, actual = setup
    seeds = iter([101, 202])
    monkeypatch.setattr("tenet.serve.app.secrets.randbits", lambda bits: next(seeds))
    with TestClient(create_app(loaded, directory, actual=actual)) as client:
        request = body(loaded, temperature=0.8, n=1, user="local-user",
                       messages=[{"role": "user", "content": [{"type": "text", "text": "Name "},
                                                                {"type": "text", "text": "a fruit."}]}])
        request.pop("max_tokens")
        request["max_completion_tokens"] = 3
        first = client.post("/v1/chat/completions", json=request).json()
        second = client.post("/v1/chat/completions", json=request).json()
        assert [first["tenet"]["seed"], second["tenet"]["seed"]] == [101, 202]
        request["seed"] = 101
        assert client.post("/v1/chat/completions", json=request).json()["choices"] == first["choices"]
        assert first["usage"]["completion_tokens"] <= 3
        streamed = client.post("/v1/chat/completions", json={**request, "stream": True,
                                                           "stream_options": {"include_usage": True}})
        events = [json.loads(line[6:]) for line in streamed.text.splitlines()
                  if line.startswith("data: ") and "[DONE]" not in line]
        assert events[-1]["choices"] == [] and events[-1]["usage"] == first["usage"]
        assert client.post("/v1/chat/completions", json={**request, "n": 2}).status_code == 400
        assert client.post("/v1/chat/completions", json={**request, "max_tokens": 4}).status_code == 400
        assert client.post("/v1/chat/completions", json={**request, "max_tokens": 32769}).status_code == 422
        request["messages"][0]["content"] = [{"type": "image_url", "image_url": "local"}]
        assert client.post("/v1/chat/completions", json=request).status_code == 422


@pytest.mark.parametrize("prompt_open", [False, True])
def test_thinking_transport_and_empty_stop_fast_path(setup, monkeypatch, prompt_open):
    loaded, directory, actual = setup
    # Exercise admission, prompt-mode detection, parser and both response transports.
    template = loaded.tokenizer.apply_chat_template
    def render(*args, **kwargs):
        text = template(*args, **kwargs)
        return text + "<think>" if prompt_open and kwargs.get("add_generation_prompt") else text
    monkeypatch.setattr(loaded.tokenizer, "apply_chat_template", render)
    def generate(**kwargs):
        streamer = kwargs["streamer"]
        for chunk in (("quiet ", "thought</thi", "nk>blue") if prompt_open else
                      ("<thi", "nk>quiet thought</thi", "nk>blue")):
            streamer.on_finalized_text(chunk)
        streamer.on_finalized_text("", stream_end=True)
        # Without stops, decoding from the stopping criterion is unnecessary.
        def forbidden_decode(*args, **kwargs):
            raise AssertionError("stop check decoded an empty stop list")
        with monkeypatch.context() as patch:
            patch.setattr(loaded.tokenizer, "decode", forbidden_decode)
            assert not kwargs["stopping_criteria"][0](kwargs["input_ids"], None)
        return SimpleNamespace(sequences=kwargs["input_ids"])
    monkeypatch.setattr(loaded.model, "generate", generate)
    with TestClient(create_app(loaded, directory, actual=actual)) as client:
        result = client.post("/v1/chat/completions", json=body(loaded, thinking=True)).json()
        assert result["choices"][0]["message"] == {"role": "assistant", "content": "blue", "reasoning_content": "quiet thought"}
        result = client.post("/v1/chat/completions", json=body(loaded, thinking=True, stream=True))
        events = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith("data: ") and "[DONE]" not in line]
        for key, expected in (("reasoning_content", "quiet thought"), ("content", "blue")):
            assert "".join(e["choices"][0]["delta"].get(key, "") for e in events) == expected


def test_stop_check_decodes_bounded_tail(setup, monkeypatch):
    loaded, directory, actual = setup
    def generate(**kwargs):
        long_ids = torch.cat([kwargs["input_ids"], torch.ones((1, 500), dtype=torch.long)], dim=1)
        seen = []
        def decode(tokens, **options):
            seen.append(len(tokens))
            return "blue END"
        with monkeypatch.context() as patch:
            patch.setattr(loaded.tokenizer, "decode", decode)
            assert kwargs["stopping_criteria"][0](long_ids, None)
        assert seen == [11]
        kwargs["streamer"].on_finalized_text("blue END", stream_end=True)
        return SimpleNamespace(sequences=kwargs["input_ids"])
    monkeypatch.setattr(loaded.model, "generate", generate)
    with TestClient(create_app(loaded, directory, actual=actual)) as client:
        result = client.post("/v1/chat/completions", json=body(loaded, stop="END")).json()
        assert result["choices"][0]["message"]["content"] == "blue "
        assert result["choices"][0]["finish_reason"] == "stop"
