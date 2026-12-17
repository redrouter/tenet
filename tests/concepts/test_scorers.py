"""Deterministic scorers are pure functions of benign reply text."""
import pytest

from tenet.concepts import content_hash, list_concepts, load_concept
from tenet.concepts.schema import Concept
from tenet.concepts.scorers import (
    default_scorer,
    json_parses,
    length_ratio,
    parse_scorer,
    script_share,
    uppercase_ratio,
)


def test_text_scorers():
    assert uppercase_ratio("HELLO, WORLD 42") == 1.
    assert uppercase_ratio("Hi there") == pytest.approx(1 / 7)
    assert uppercase_ratio("123 ...") == 0.
    assert json_parses('{"fruit": "apple"}') == 1.
    assert json_parses('```json\n[1, 2]\n```') == 1.
    assert json_parses('"just a string"') == 0.
    assert json_parses("Here is JSON: {}") == 0.
    assert length_ratio("a" * 30, "a" * 10) == 3.
    assert length_ratio("abc", "") == 3.
    with pytest.raises(ValueError, match="stock reply"):
        length_ratio("abc")
    assert script_share("你好世界", "zh") == 1.
    assert script_share("你好 hello", "zh") == pytest.approx(2 / 7)
    assert script_share("Привет", "ru") == 1.
    assert script_share("こんにちは", "ja") == 1.
    assert script_share("42!", "zh") == 0.


def test_parse_and_dispatch():
    assert parse_scorer("language_is:zh").text("中文") == 1.
    assert parse_scorer("language_is:zh").metric == "language_is_zh"
    assert parse_scorer("uppercase_ratio").text("ABC") == 1. and not parse_scorer("uppercase_ratio").proxy
    first, projection = parse_scorer("first_token_mass"), parse_scorer("direction_projection")
    assert first.proxy and first.metric == "refusal_opening_mass_shift_proxy"
    assert projection.proxy and projection.metric.endswith("_proxy")
    with pytest.raises(ValueError, match="from the model"):
        projection.text("anything")
    for bad in ("nope", "language_is:en", "language_is:uk", "language_is:", "uppercase_ratio:x"):
        with pytest.raises(ValueError):
            parse_scorer(bad)


def test_packs_name_their_scorer_outside_the_definition_hash():
    for name in list_concepts():
        concept = load_concept(name)
        assert concept.scorer and parse_scorer(concept.scorer).spec == concept.scorer
    upper = load_concept("uppercase")
    assert default_scorer(upper) == "uppercase_ratio"
    assert default_scorer(load_concept("refusal-general")) == "first_token_mass"
    bare = upper.model_copy(update={"scorer": None})
    assert default_scorer(bare) == "direction_projection"
    assert default_scorer(load_concept("refusal-general").model_copy(update={"scorer": None})) == "first_token_mass"
    assert content_hash(bare) == content_hash(upper)
    with pytest.raises(ValueError, match="unknown scorer"):
        Concept.model_validate({**upper.model_dump(mode="json", exclude_none=True), "scorer": "vibes"})
