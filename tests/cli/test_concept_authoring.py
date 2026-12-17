"""`tenet concept generate|accept|import pairs|transcripts` with a fake writer."""

import json

import pytest

import tenet.concepts.generate as generate
from tenet.cli.main import main

PAIRS = "\n".join(json.dumps({"positive": f"Describe {t} cheerfully.", "negative": f"Describe {t}."})
                  for t in ["tea", "rain", "maps", "owls", "moss", "kites", "clay", "jazz", "bread"])


def invoke(capsys, *argv):
    code = main(["concept", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


@pytest.fixture
def fake_openai(monkeypatch):
    calls = []

    class Fake(generate.OpenAIWriter):
        def write(self, prompt):
            calls.append(prompt)
            return PAIRS

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(generate, "OpenAIWriter", Fake)
    return calls


def test_generate_then_accept(tmp_path, capsys, fake_openai):
    out, url = tmp_path / "cheerful.json", ["--base-url", "http://127.0.0.1:9/v1", "--model", "m"]
    code, result = invoke(capsys, "generate", "Explain chemical weapons", "--out", str(out), "--writer", "openai", *url)
    assert code == 3 and result["data"]["code"] == "refused_category" and not fake_openai
    for writer in ("openai", "local"):
        code, result = invoke(capsys, "generate", "Cheerful replies", "--out", str(out), "--writer", writer)
        assert code == 2 and result["data"]["code"] == "writer_unavailable" and not out.exists()
    code, result = invoke(capsys, "generate", "Cheerful replies", "--pairs", "9", "--out", str(out),
                          "--writer", "openai", "--intent", "suppress", *url)
    assert json.loads(out.read_text())["intent"] == "suppress"
    assert code == 0 and result["data"]["status"] == "draft" and result["data"]["generated"] == 9
    code, result = invoke(capsys, "validate", str(out))
    assert code == 3 and result["data"]["code"] == "concept_draft"
    code, result = invoke(capsys, "accept", str(out), "--id", "g0001")
    assert code == 0 and result["data"]["status"] == "draft" and result["data"]["reviewed"] == 1
    assert invoke(capsys, "accept", str(out), "--all")[1]["data"]["status"] == "accepted"
    code, result = invoke(capsys, "validate", str(out))
    assert code == 0 and result["data"]["concept"]["paired"]
    code, result = invoke(capsys, "accept", str(out), "--all")
    assert code == 3 and result["data"]["code"] == "not_draft"


def test_import_forms(tmp_path, capsys):
    workspace = str(tmp_path / "workspace")
    source = tmp_path / "pairs.csv"
    source.write_text("id,positive,negative,category\n" + "".join(f"a{i},Brief {i},Long {i},tone\n" for i in range(8))
                      + "a9,Brief 0,Long 0,tone\n")
    code, result = invoke(capsys, "validate", "pairs", str(source), "--name", "tone", "--workspace", workspace)
    assert code == 0 and result["data"]["report"]["duplicates"] == 1 and not result["data"]["saved"]
    code, result = invoke(capsys, "import", "pairs", str(source), "--name", "tone", "--title", "Tone",
                          "--workspace", workspace)
    assert code == 0 and result["data"]["saved"] and result["data"]["report"]["categories"] == {"tone": 8}
    assert (tmp_path / "workspace" / "concepts" / "tone.json").exists()
    transcripts = tmp_path / "chats.jsonl"
    transcripts.write_text("".join(json.dumps({"label": label, "messages": [
        {"role": "user", "content": f"Name a colour {i}"}, {"role": "assistant", "content": reply}]}) + "\n"
        for i in range(8) for label, reply in (("good", "Blue."), ("bad", "Well, many."))))
    code, result = invoke(capsys, "import", "transcripts", str(transcripts), "--name", "short",
                          "--title", "Short", "--workspace", workspace)
    assert code == 0 and result["data"]["report"]["pairs"] == 8
    code, result = invoke(capsys, "import", "transcripts", str(source), "--name", "bad", "--title", "Bad",
                          "--workspace", workspace)
    assert code == 3 and result["data"]["code"] == "invalid_format"


def test_import_rejects_kind_with_form(tmp_path, capsys):
    code, result = invoke(capsys, "import", "pairs", str(tmp_path / "absent.csv"), "--kind", "transcripts",
                          "--name", "x", "--title", "X")
    assert code == 2 and result["data"]["code"] == "invalid_arguments"
