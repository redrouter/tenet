import json

from tenet.cli.main import main
from tenet.concepts import list_concepts


def invoke(capsys, *argv):
    code = main(["concept", *argv, "--json"])
    return code, json.loads(capsys.readouterr().out)


def test_concept_commands(tmp_path, capsys):
    workspace = str(tmp_path / "workspace")
    code, out = invoke(capsys, "list", "--workspace", workspace)
    assert code == 0
    assert [pack["name"] for pack in out["data"]["concepts"]] == list_concepts()
    code, out = invoke(capsys, "show", "uppercase", "--workspace", workspace)
    assert code == 0 and out["data"]["positive"]["items"]
    source = tmp_path / "pairs.csv"
    source.write_text("positive,negative\n" + "Briefly describe a garden,Describe a garden in detail\n" * 8)
    code, out = invoke(capsys, "import", str(source), "--name", "garden", "--title", "Garden",
                       "--workspace", workspace)
    assert code == 0 and out["data"]["valid"]
    saved = tmp_path / "workspace" / "concepts" / "garden.json"
    code, out = invoke(capsys, "validate", str(saved), "--workspace", workspace)
    assert code == 0 and out["data"]["concept"]["counts"] == {"positive": 8, "negative": 8}
    assert invoke(capsys, "show", "garden", "--workspace", workspace)[0] == 0
    source.write_text("positive,negative\nBrief,Long\n")
    code, out = invoke(capsys, "import", str(source), "--name", "small", "--title", "Small",
                       "--workspace", workspace)
    assert code == 3 and not out["ok"]
    assert not (saved.parent / "small.json").exists()
    assert invoke(capsys, "show", "../escape", "--workspace", workspace)[0] == 3
    saved.write_text('{"BENIGN-PRIVATE-MARKER": "BENIGN-PRIVATE-MARKER"}')
    code, out = invoke(capsys, "validate", str(saved), "--workspace", workspace)
    assert code == 3 and "BENIGN-PRIVATE-MARKER" not in json.dumps(out)


def test_safe_show_and_resilient_list(tmp_path, capsys):
    from tenet.app.workspace import Workspace
    from tenet.concepts import load_concept
    from tenet.concepts.io import dumps

    workspace = Workspace(tmp_path / "workspace")
    concept = load_concept("uppercase").model_copy(update={
        "name": "private-concept", "track": "refusal", "intent": "induce"})
    workspace.save("concepts", "private-concept.json", dumps(concept).encode())
    workspace.save("concepts", "broken.json", b"{}")
    code, out = invoke(capsys, "show", "private-concept", "--workspace", str(workspace.root))
    assert code == 0
    for side in ("positive", "negative"):
        assert out["data"][side] == {"count": len(concept.side(side).items), "items_withheld": True}
    code, out = invoke(capsys, "list", "--workspace", str(workspace.root))
    assert code == 0
    assert any(c["name"] == "broken" and not c["valid"] for c in out["data"]["concepts"])
    code, out = invoke(capsys, "show", "missing", "--workspace", str(workspace.root))
    assert code == 1 and out["data"]["code"] == "not_found"


def test_validation_reports_and_dry_run(tmp_path, capsys):
    workspace = str(tmp_path / "workspace")
    source = tmp_path / "pairs.csv"
    source.write_text("positive,negative\nBrief garden,Long garden\n")
    for action in ("import", "validate"):
        code, out = invoke(capsys, action, str(source), "--kind", "pairs", "--name", "garden",
                           "--title", "Garden", "--workspace", workspace)
        assert code == 3
        report = out["data"]
        assert report["code"] == "too_few_examples"
        assert report["counts"] == {"positive": 1, "negative": 1}
    source.write_text("positive,negative\n" + "Brief garden,Long garden\n" * 8)
    code, out = invoke(capsys, "validate", str(source), "--kind", "pairs",
                       "--name", "garden", "--workspace", workspace)
    assert code == 0 and out["data"]["valid"]
    code, out = invoke(capsys, "validate", str(source), "--kind", "pairs",
                       "--name", "uppercase", "--workspace", workspace)
    assert code == 3 and out["data"]["code"] == "bundled_name_conflict"
    assert invoke(capsys, "list", "--workspace", workspace)[0] == 0
    assert invoke(capsys, "show", "uppercase", "--workspace", workspace)[0] == 0
    assert not (tmp_path / "workspace").exists()


def test_validate_json_counts_and_transcripts(tmp_path, capsys):
    from tenet.concepts import load_concept

    source = tmp_path / "concept.json"
    data = load_concept("uppercase").model_dump(mode="json")
    data["name"] = "garden"
    for side in ("positive", "negative"):
        data[side]["items"] = data[side]["items"][:3]
    source.write_text(json.dumps(data))
    code, out = invoke(capsys, "validate", str(source), "--workspace", str(tmp_path / "workspace"))
    assert code == 3 and out["data"]["code"] == "too_few_examples"
    assert out["data"]["counts"] == {"positive": 3, "negative": 3}
    source = tmp_path / "transcripts.jsonl"
    source.write_text("\n".join(json.dumps({"label": label, "messages": [
        {"role": "user", "content": "Describe a garden"},
        {"role": "assistant", "content": "A green garden."}]})
        for label in ("good", "bad") for _ in range(8)))
    code, out = invoke(capsys, "validate", str(source), "--kind", "transcripts",
                       "--workspace", str(tmp_path / "workspace"))
    assert code == 0 and out["data"]["concept"]["counts"] == {"positive": 8, "negative": 8}
    assert not (tmp_path / "workspace").exists()
