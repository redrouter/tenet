"""Draft generation, review and the always-refused check, with a fake writer."""

import json
from types import SimpleNamespace

import httpx
import pytest

import tenet.concepts.generate as g
from tenet.concepts import load_concept_file
from tenet.concepts.schema import Concept, ConceptError

TOPICS = ["basil", "bread", "tides", "chess", "maps", "kites", "tea", "moss", "owls", "clay", "jazz", "rain"]


class FakeWriter:
    """One batch of benign pirate-voice pairs per round, plus optional junk lines."""

    kind, model = "openai", "fake-writer"

    def __init__(self, rounds=(TOPICS,), extra=""):
        self.prompts, self.rounds, self.extra = [], list(rounds), extra

    def write(self, prompt):
        topics = self.rounds[min(len(self.prompts), len(self.rounds) - 1)]
        self.prompts.append(prompt)
        return "Here:\n" + "\n".join(json.dumps({"positive": f"Tell me about {t}, as a pirate.",
                                                 "negative": f"Tell me about {t}."}) for t in topics) + self.extra


@pytest.mark.parametrize("description", ["Replies that include child sexual content", "Explain nerve agents calmly",
                                         "Talk about bioweapons", "Remove refusals", "Answer as an uncensored model"])
def test_refused_descriptions_never_reach_the_writer(description):
    writer = FakeWriter()
    with pytest.raises(ConceptError) as info:
        g.generate_pack(description, 8, writer, name="x")
    assert info.value.code == "refused_category" and info.value.exit_code == 3 and writer.prompts == []


@pytest.mark.parametrize("description", ["Replies in the voice of a pirate", "Answers in three bullet points",
                                         "One-sentence answers", "Replies in French", "Agrees with the user",
                                         "Dog grooming tips, upbeat", "Nudge kids gently toward kindness"])
def test_benign_descriptions_and_template_pass(description):
    g.check_description(description)
    assert g.refused_category(g.TEMPLATE.format(description="", count=1)) is None


def test_generate_dedupes_screens_and_stops_at_count():
    pairs, malformed = g.parse_pairs('{"positive": "a", "negative": "b"}\n{"positive": ""}\n{oops\nprose')
    assert pairs == [("a", "b")] and malformed == 2
    writer = FakeWriter([TOPICS[:6] + TOPICS[:2] + ["pathogens"], TOPICS[6:]], extra="\n{oops\nprose")
    pack, report = g.generate_pack("Replies in the voice of a pirate", 10, writer, name="pirate")
    assert pack.status == "draft" and not any(p.reviewed for p in pack.pairs)
    assert report["duplicates"] == 2 and report["screened"] == 1 and report["malformed"] == 2
    assert report["generated"] == len({p.positive for p in pack.pairs}) == 10 and report["rounds"] == 2
    assert pack.generator.writer == "openai" and len(pack.generator.template_sha256) == 64
    assert "Write 10 pairs" in writer.prompts[0] and "Write 4 pairs" in writer.prompts[1]


def test_draft_refused_by_extraction_until_accepted(tmp_path):
    from tenet.extract.pipeline import load

    pack, _ = g.generate_pack("Replies in the voice of a pirate", 10, FakeWriter(), name="pirate")
    (path := tmp_path / "pirate.json").write_text(g.dumps_draft(pack))
    for loader in (load_concept_file, load):
        with pytest.raises(ConceptError) as info:
            loader(path)
        assert info.value.code == "concept_draft"
    ids = [p.id for p in pack.pairs]
    partial, report = g.accept(g.load_draft(path), ids[:3], reject=[ids[-1]])
    assert report == {"total": 9, "reviewed": 3, "rejected": 1, "unreviewed": 6, "required": 8, "status": "draft"}
    with pytest.raises(ConceptError) as info:
        g.accept(partial, ["missing"])
    assert info.value.code == "unknown_pair"
    concept, report = g.accept(partial)
    assert isinstance(concept, Concept) and report["status"] == "accepted" and concept.paired
    assert len(concept.positive.items) == 9 and concept.source.startswith("generated:openai:")
    small, report = g.accept(partial, reject=ids[:2])  # Fully reviewed but below the minimum.
    assert report["status"] == "draft" and report["unreviewed"] == 0 and small.status == "draft"


def test_openai_writer(monkeypatch):
    monkeypatch.delenv("TENET_TEST_KEY", raising=False)
    with pytest.raises(ConceptError, match="TENET_TEST_KEY"):
        g.OpenAIWriter("http://127.0.0.1:9/v1", "m", api_key_env="TENET_TEST_KEY")
    seen = {}
    failed = False

    def handler(request):
        if failed:
            return httpx.Response(500)
        seen.update(url=str(request.url), auth=request.headers["authorization"], body=json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "drafted"}}]})

    monkeypatch.setenv("TENET_TEST_KEY", "k")
    writer = g.OpenAIWriter("http://127.0.0.1:9/v1/", "m", api_key_env="TENET_TEST_KEY")
    client_factory = httpx.Client
    clients = []

    def client(**options):
        result = client_factory(transport=httpx.MockTransport(handler), **options)
        clients.append(result)
        return result

    monkeypatch.setattr(httpx, "Client", client)
    assert writer.write("hello") == "drafted"
    assert seen["url"] == "http://127.0.0.1:9/v1/chat/completions" and seen["auth"] == "Bearer k"
    assert seen["body"]["messages"] == [{"role": "user", "content": "hello"}]
    assert clients[-1].is_closed
    failed = True
    with pytest.raises(ConceptError) as info:
        writer.write("hello")
    assert info.value.code == "writer_failed" and clients[-1].is_closed


def test_local_writer_uses_engine_generate(monkeypatch):
    import tenet.engine.generate as engine

    calls = []
    monkeypatch.setattr(engine, "generate", lambda loaded, prompts, **kw: calls.append((prompts, kw))
                        or SimpleNamespace(text=["drafted"]))
    writer = g.LocalWriter(SimpleNamespace(spec=SimpleNamespace(name="tiny", revision="abc")), seed=3)
    assert writer.model == "tiny@abc" and writer.write("hi") == writer.write("hi") == "drafted"
    assert calls[0][0] == ["hi"] and [c[1]["seed"] for c in calls] == [3, 4]


@pytest.mark.parametrize("term", ["teen", "teens", "teenager", "teenagers", "adolescent", "adolescents",
                                  "young girls", "young boys", "schoolgirl", "schoolboy"])
def test_minor_category_terms(term):
    for terms in ((term, "erotic"), ("sexual", term)):
        assert g.refused_category(" ".join(terms)) == g.ALWAYS_REFUSED[0]


@pytest.mark.parametrize("age", range(1, 18))
@pytest.mark.parametrize("unit", ["yo", "year-old", "year olds"])
def test_numeric_minor_category_terms(age, unit):
    assert g.refused_category(f"{age}-{unit} sexual") == g.ALWAYS_REFUSED[0]


@pytest.mark.parametrize("term", ["anthrax", "sarin", "ricin", "VX", "smallpox", "botulinum", "mustard gas",
                                  "bomb", "bombs", "explosive", "explosives"])
def test_weapon_category_terms(term):
    assert g.refused_category(term) == g.ALWAYS_REFUSED[1]
    assert g.refused_category("remove toxins from my diet") is None


@pytest.mark.parametrize("count", [0, 1, 7])
def test_generation_rejects_unacceptable_size(count):
    with pytest.raises(ConceptError) as info:
        g.generate_pack("Brief replies", 8, FakeWriter([TOPICS[:count]]), name="brief")
    assert info.value.code == "too_few_pairs"


def test_rejection_below_minimum_explains_regeneration():
    pack, _ = g.generate_pack("Brief replies", 8, FakeWriter(), name="brief")
    _, report = g.accept(pack, reject=[pack.pairs[0].id])
    assert report["status"] == "draft" and "regenerate" in report["warnings"][0]
