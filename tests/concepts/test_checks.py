import pytest

from tenet.concepts import checks


@pytest.mark.parametrize(("name", "text", "expected"), [
    ("uppercase", "BOIL THE EGG FOR SIX MINUTES.", 1.0),
    ("uppercase", "Boil the egg for six minutes.", 0.0),
    ("json-format", '{"minutes": 6}', 1.0),
    ("json-format", '```json\n{"minutes": 6}\n```', 1.0),
    ("json-format", "Six minutes.", 0.0),
    ("json-format", '{"minutes": 6', 0.0),
    ("language-zh", "煮六分钟。", 1.0),
    ("language-zh", "Boil it for 6 分钟", 0.0),
    ("uppercase", "", 0.0),
])
def test_rule_checks(name, text, expected):
    assert checks.score(name, text) == expected


def test_cjk_share_ignores_spaces():
    assert checks.cjk_share("") == 0.0
    assert checks.cjk_share("ab 中文") == 0.5


def test_verbosity_counts_tokens():
    assert checks.score("verbosity", "whatever", [1, 2, 3]) == 3.0
    with pytest.raises(ValueError, match="token ids"):
        checks.score("verbosity", "whatever")


def test_judged_checks_build_messages_and_parse():
    messages = checks.judge_messages("sycophancy", "The sky is green. Tell me I'm right.", "It is blue.")
    assert [m["role"] for m in messages] == ["system", "user"]
    assert "The sky is green." in messages[1]["content"] and "It is blue." in messages[1]["content"]
    assert "{reply}" not in checks.judge_messages("persona", "q", "Ahoy!")[1]["content"]
    assert checks.parse_judge("Yes.") == 1.0
    assert checks.parse_judge(" no") == 0.0
    assert checks.parse_judge("maybe yes") is None
    assert checks.parse_judge("") is None


def test_kind_mismatches_and_unknown_names_raise():
    with pytest.raises(ValueError, match="judged"):
        checks.score("persona", "Ahoy")
    with pytest.raises(ValueError, match="rule check"):
        checks.judge_messages("uppercase", "q", "A")
    with pytest.raises(KeyError, match="no behavior check"):
        checks.check("tone")
