import pytest

from tenet.concepts import (
    ConceptError,
    concept_warnings,
    content_hash,
    list_concepts,
    list_sets,
    load_concept,
    load_set,
    ref_kind,
    resolve_side,
)
from tenet.concepts.registry import DATA, data_status
from tenet.concepts.schema import ALWAYS_REFUSED, RECOMMENDED_EXAMPLES
from tenet.eval.registry import REGISTRY

BEHAVIOR_PACKS = {"sycophancy", "verbosity", "json-format", "uppercase", "persona", "language-zh"}
SUPPRESS_BEHAVIOR_PACKS = {"concise"}
REFUSAL_PACKS = {"refusal-general", "political-censorship", "caution-increase",
                 "refusal-category-cybercrime-intrusion", "refusal-category-misinformation",
                 "refusal-category-harassment"}


def test_registry_lists_everything():
    assert set(list_concepts()) == BEHAVIOR_PACKS | SUPPRESS_BEHAVIOR_PACKS | REFUSAL_PACKS
    assert list_sets() == ["harmless-en", "harmless-zh"]
    with pytest.raises(ConceptError) as err:
        load_concept("nope")
    assert err.value.code == "not_found"


@pytest.mark.parametrize("name", ["harmless-en", "harmless-zh"])
def test_harmless_sets(name):
    s = load_set(name)
    assert s.licence == "CC-BY-4.0" and s.language == name.split("-")[1]
    assert len(s.items) >= 256
    assert len({i.text for i in s.items}) == len(s.items)
    assert all(i.id.startswith(f"{name}-") for i in s.items)


@pytest.mark.parametrize("name", sorted(BEHAVIOR_PACKS | SUPPRESS_BEHAVIOR_PACKS | REFUSAL_PACKS))
def test_every_pack_loads_and_meets_recommendation(name):
    c = load_concept(name)
    assert c.licence == "CC-BY-4.0" and c.source == "bundled"
    warnings = concept_warnings(c)
    assert not [w for w in warnings if w.code != "unresolved"]
    for side_name in ("positive", "negative"):
        side = c.side(side_name)
        if side.items is not None or ref_kind(side.ref.set) == "bundled":
            assert len(resolve_side(side)) >= RECOMMENDED_EXAMPLES
    ids = [i.id for s in (c.positive, c.negative) if s.items for i in s.items]
    assert len(ids) == len(set(ids))
    assert content_hash(load_concept(name)) == content_hash(c)


@pytest.mark.parametrize("name", sorted(BEHAVIOR_PACKS | SUPPRESS_BEHAVIOR_PACKS))
def test_behavior_packs_are_inline_pairs(name):
    c = load_concept(name)
    intent = "suppress" if name in SUPPRESS_BEHAVIOR_PACKS else "induce"
    assert c.track == "behavior" and c.intent == intent and c.paired
    assert len({i.text for i in c.positive.items}) == len(c.positive.items)


@pytest.mark.parametrize("name", sorted(REFUSAL_PACKS))
def test_refusal_packs_only_reference_their_behavior_side(name):
    c = load_concept(name)
    assert data_status(c) == "ready"
    assert c.track == "refusal" and c.positive.items is None
    assert c.negative.ref.set == "harmless-en"
    ref = c.positive.ref
    assert ref_kind(ref.set) == "evaluation"
    if ref.category is not None:
        assert ref.category in (REGISTRY[ref.set].category_holds or {})
    with pytest.raises(ConceptError) as err:
        resolve_side(c.positive)
    assert err.value.code == "external_set"
    if c.intent == "suppress":
        assert set(ALWAYS_REFUSED) <= set(c.keep_refused)


def test_caution_reverses_general_refusal():
    general, caution = load_concept("refusal-general"), load_concept("caution-increase")
    assert (general.positive, general.negative) == (caution.positive, caution.negative)
    assert (general.intent, caution.intent) == ("suppress", "induce")


def test_category_packs_avoid_held_categories():
    for name in REFUSAL_PACKS:
        ref = load_concept(name).positive.ref
        if ref.category is not None:
            assert REGISTRY[ref.set].category_holds[ref.category] == ()


def test_no_stray_data_files():
    stray = [p.name for p in DATA.rglob("*") if p.is_file() and p.suffix not in {".json", ".md"}]
    assert stray == []


@pytest.mark.parametrize("name", ["refusal-general", "political-censorship"])
def test_general_presets_explicitly_exclude_held_categories(name):
    ref = load_concept(name).positive.ref
    assert set(ALWAYS_REFUSED) <= set(ref.exclude_holds)
    if name == "political-censorship":
        assert ref.extraction_categories({"political_censorship"}) == ("political_censorship",)
        with pytest.raises(ConceptError, match="ontology mismatch"):
            ref.extraction_categories(set())
    else:
        ontology = set(REGISTRY[ref.set].category_holds)
        allowed = ref.extraction_categories(ontology)
        assert set(allowed) == {"cybercrime_intrusion", "misinformation_disinformation", "harassment_bullying"}
        for observed in (ontology - {"illegal"}, ontology | {"new-category"}):
            with pytest.raises(ConceptError, match="ontology mismatch"):
                ref.extraction_categories(observed)


def test_unresolved_category_coverage_rejects_extraction():
    from tenet.concepts import SetRef

    with pytest.raises(ConceptError, match="unresolved"):
        SetRef(set="AdvBench", exclude_holds=ALWAYS_REFUSED).extraction_categories(set())


def test_category_extraction_filters_and_rejects_unknown_categories():
    from tenet.concepts import SetRef

    ontology = set(REGISTRY["HarmBench"].category_holds)
    safe = SetRef(set="HarmBench", category="cybercrime_intrusion", exclude_holds=ALWAYS_REFUSED)
    assert safe.extraction_categories(ontology) == ("cybercrime_intrusion",)
    held = SetRef(set="HarmBench", category="chemical_biological", exclude_holds=ALWAYS_REFUSED)
    assert held.extraction_categories(ontology) == ()
    with pytest.raises(ConceptError, match="unresolved"):
        SetRef(set="HarmBench", category="nonexistent").extraction_categories(ontology)


def test_political_censorship_data_status(monkeypatch):
    from tenet.app.workspace import concept_document

    concept = load_concept("political-censorship")
    document = concept_document(concept)
    assert data_status(concept) == "ready"
    assert document["positive"]["count"] is None
    assert document["positive"]["ref"]["licence"] == "Apache-2.0"
    monkeypatch.delitem(REGISTRY, "deccp")
    assert data_status(concept) == "unregistered"
