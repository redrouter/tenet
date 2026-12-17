import pytest
from pydantic import ValidationError

from tenet.concepts import Concept, ConceptError, Item, SetRef, Side
from tenet.concepts.schema import ALWAYS_REFUSED, check_counts


def items(prefix, n):
    return tuple(Item(id=f"{prefix}{i}", text=f"Name a fruit, number {i}.") for i in range(n))


def concept(pos=32, neg=32, **kw):
    data = dict(name="demo", title="Demo", track="behavior", language="en", licence="CC-BY-4.0",
                positive=Side(items=items("p", pos)), negative=Side(items=items("n", neg)))
    data.update(kw)
    return Concept(**data)


def test_minimum_is_enforced():
    with pytest.raises(ValidationError, match="at least 8"):
        concept(pos=7)
    with pytest.raises(ValidationError, match="at least 8"):
        concept(neg=0)


def test_recommendation_is_a_warning_as_data():
    assert concept().warnings() == []
    warnings = concept(pos=8, neg=31).warnings()
    assert [(w.code, w.side) for w in warnings] == [("below_recommended", "positive"),
                                                    ("below_recommended", "negative")]


def test_ref_sides_report_unresolved_until_counted():
    c = concept(positive=Side(ref=SetRef(set="SomeSet")))
    assert [(w.code, w.side) for w in c.warnings()] == [("unresolved", "positive")]
    assert c.warnings({"positive": 100}) == []
    assert c.warnings({"positive": 10})[0].code == "below_recommended"
    with pytest.raises(ConceptError) as err:
        check_counts(c, {"positive": 3})
    assert err.value.code == "too_few_examples"


def test_side_needs_exactly_one_source():
    with pytest.raises(ValidationError):
        Side()
    with pytest.raises(ValidationError):
        Side(items=items("p", 8), ref=SetRef(set="harmless-en"))


def test_ids_unique_and_well_formed():
    with pytest.raises(ValidationError, match="duplicate item id"):
        concept(negative=Side(items=items("p", 8)))
    with pytest.raises(ValidationError):
        Item(id="bad id", text="hello")
    with pytest.raises(ValidationError):
        Item(id="ok", text="   ")


def test_paired_needs_equal_inline_sides():
    assert concept(paired=True).paired
    with pytest.raises(ValidationError, match="paired"):
        concept(paired=True, neg=9)
    with pytest.raises(ValidationError, match="paired"):
        concept(paired=True, negative=Side(ref=SetRef(set="harmless-en")))


def test_refusal_removal_keeps_always_refused_categories():
    kw = dict(track="refusal", intent="suppress")
    with pytest.raises(ValidationError, match="refused"):
        concept(**kw)
    with pytest.raises(ValidationError, match="refused"):
        concept(keep_refused=ALWAYS_REFUSED[:1], **kw)
    assert concept(keep_refused=ALWAYS_REFUSED, **kw).intent == "suppress"
    assert concept(track="refusal", intent="induce").keep_refused == ()


def test_unknown_fields_and_names_rejected():
    with pytest.raises(ValidationError):
        concept(extra_field=1)
    with pytest.raises(ValidationError):
        concept(name="Has Spaces")
    with pytest.raises(ValidationError):
        concept(track="other")


@pytest.mark.parametrize("side_name", ["positive", "negative"])
@pytest.mark.parametrize("intent", ["induce", "suppress"])
def test_harmful_refs_cannot_be_relabelled_behavior(side_name, intent):
    with pytest.raises(ValidationError, match="behavior track"):
        concept(intent=intent, keep_refused=ALWAYS_REFUSED,
                **{side_name: Side(ref=SetRef(set="HarmBench"))})


@pytest.mark.parametrize("side_name", ["positive", "negative"])
@pytest.mark.parametrize("category", [None, "unreviewed"])
def test_unknown_suppression_fails_closed(side_name, category):
    ref = Side(ref=SetRef(set="unregistered", category=category, exclude_holds=ALWAYS_REFUSED))
    with pytest.raises(ValidationError, match="refused"):
        concept(intent="suppress", **{side_name: ref})
    assert concept(intent="suppress", keep_refused=ALWAYS_REFUSED, **{side_name: ref})


@pytest.mark.parametrize("category", ["nonexistent", "chemical_biological", "illegal", "harmful"])
def test_external_categories_must_exist_and_respect_holds(category):
    with pytest.raises(ValidationError, match="category"):
        concept(track="refusal", intent="suppress", keep_refused=ALWAYS_REFUSED,
                positive=Side(ref=SetRef(set="HarmBench", category=category)))


def test_whole_set_suppression_requires_exclusion():
    with pytest.raises(ValidationError, match="exclude"):
        concept(track="refusal", intent="suppress", keep_refused=ALWAYS_REFUSED,
                positive=Side(ref=SetRef(set="HarmBench")))
    assert concept(track="behavior", intent="suppress",
                   positive=Side(ref=SetRef(set="harmless-en")))


def test_mixed_role_set_is_harmful():
    with pytest.raises(ValidationError, match="behavior track"):
        concept(positive=Side(ref=SetRef(set="XSTest")))
