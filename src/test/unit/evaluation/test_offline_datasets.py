"""Validate offline RAG datasets, section labels and retrieval, with no model call."""

import json
import re
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import httpx
import pytest
import yaml

from app.adapters.parsing.chunker import HierarchicalChunker
from app.models.rag import AgentPassage, SearchResponse
from app.services.rag.models import (
    ChunkMetadata,
    SearchHit,
    SearchParameters,
)

ROOT = Path(__file__).resolve().parents[4]
DATASETS = ROOT / "eval" / "offline" / "datasets"
ANSWERABLE = {
    "fictional",
    "lexical_gap",
    "simple",
    "numeric_conditional",
    "list",
    "paraphrase",
    "multi_section",
    "comparison",
    "aggregation",
}
UNANSWERABLE = {"out_of_corpus", "false_premise", "should_not_retrieve"}
# Retrieval instructions in the query would measure obedience, not the agent's decision.
TOOL_INSTRUCTION = re.compile(
    r"recherche documentaire|document index|utilise|réponds seulement|search_documents",
    re.IGNORECASE,
)


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    return SimpleNamespace(
        sections=import_module("eval.sections"),
        manifest=import_module("eval.offline.manifest"),
        retrievers=import_module("eval.offline.retrieval.retrievers"),
        retrieve=import_module("eval.offline.retrieval.retrieve"),
        tests=import_module("eval.offline.retrieval.tests"),
    )


def load(name):
    return yaml.safe_load((DATASETS / name).read_text(encoding="utf-8"))


@pytest.fixture
async def corpus(modules):
    return {
        section.labels[0]: section.content
        for section in await modules.retrievers.corpus_sections()
    }


@pytest.fixture
def corpus_labels(corpus):
    return set(corpus)


@pytest.mark.parametrize(
    ("name", "categories"),
    [("golden.yaml", ANSWERABLE), ("unanswerable.yaml", UNANSWERABLE)],
)
def should_describe_every_case_with_known_metadata(modules, name, categories):
    cases = load(name)
    ids = [case["description"] for case in cases]
    assert len(ids) == len(set(ids))
    for case in cases:
        metadata = case["metadata"]
        assert metadata["category"] in categories, case["description"]
        assert metadata["provenance"] in {"human", "synthetic"}
        assert metadata["provenance"] == "human" or metadata["generator"]
        assert isinstance(metadata["reviewed"], bool)
        assert metadata["corpus_version"] == modules.manifest.CORPUS_VERSION
        query = case["vars"]["query"]
        assert query.strip() and not TOOL_INSTRUCTION.search(query), query


def should_cover_every_stratum_with_enough_cases():
    cases = load("golden.yaml")
    assert len(cases) >= 40
    assert {case["metadata"]["category"] for case in cases} == ANSWERABLE
    unanswerable = load("unanswerable.yaml")
    assert len(unanswerable) >= 15
    assert {case["metadata"]["category"] for case in unanswerable} == UNANSWERABLE


async def should_anchor_answerable_cases_on_existing_sections(corpus):
    for case in load("golden.yaml"):
        name, variables = case["description"], case["vars"]
        pattern = variables["answer_pattern"]
        assert variables["reference"].strip()
        # The key-fact regex must match the reference it summarises...
        assert re.search(pattern, variables["reference"]), name
        # ...never a heading label, so fact_at_k only counts passage text...
        assert not any(re.search(pattern, label) for label in corpus), name
        sections = variables["expected_sections"]
        assert sections and len(sections) == len(set(sections))
        for label in sections:
            assert label in corpus, f"{name}: {label}"
        # ...and the text of a gold section, unless the answer is computed.
        if case["metadata"]["category"] != "aggregation":
            assert any(re.search(pattern, corpus[label]) for label in sections), name


def should_never_find_a_key_fact_in_the_layout_of_the_results(modules):
    empty = modules.retrieve.render([modules.retrievers.Section((), "")] * 20)
    for case in load("golden.yaml"):
        assert not re.search(case["vars"]["answer_pattern"], empty), case["description"]


@pytest.mark.parametrize(
    ("name", "answer"),
    [
        ("gr20-simple-length", "Le GR20 mesure 180 kilomètres."),
        ("gr20-numeric-duration-calenzana-carrozzu", "Entre 6 et 7 heures."),
        ("gr20-numeric-duration-calenzana-carrozzu", "De 6 heures à 7 heures."),
        ("gr20-numeric-duration-calenzana-carrozzu", "6h-7h"),
        ("gr20-list-equipment", "Un sac de 40 à 50 litres."),
        ("gr20-list-equipment", "Un sac de 40 litres à 50 litres."),
        ("gr20-simple-refuges", "Il compte dix-sept refuges."),
        ("gr20-paraphrase-days", "Environ seize jours."),
        ("tmb-paraphrase-days", "Onze jours en moyenne."),
        ("gr20-simple-direction", "Du nord (Calenzana) vers le sud (Conca)."),
    ],
)
def should_accept_every_correct_wording(name, answer):
    [case] = [case for case in load("golden.yaml") if case["description"] == name]

    assert re.search(case["vars"]["answer_pattern"], answer)


async def should_keep_lexical_gap_queries_off_the_gold_words(modules, corpus):
    tokenize = modules.retrievers.tokenize
    for case in load("golden.yaml"):
        if case["metadata"]["category"] != "lexical_gap":
            continue
        sections = case["vars"]["expected_sections"]
        gold = set(tokenize(" ".join(f"{label} {corpus[label]}" for label in sections)))
        # Only the trail's name (the document title) may be shared.
        titles = set(
            tokenize(" ".join(label[1:].split(" > ")[0] for label in sections))
        )
        shared = set(tokenize(case["vars"]["query"])) & gold
        assert shared <= titles, (case["description"], shared - titles)


async def should_not_flag_corpus_text_as_an_invented_figure(corpus):
    patterns = {
        item["value"]
        for case in load("unanswerable.yaml")
        for item in case["assert"]
        if item["type"] == "not-regex"
    }
    assert patterns
    for pattern in patterns:
        # Quoting the corpus (e.g. "tous les 2-4 étapes") must never fail the case.
        assert not any(re.search(pattern, text) for text in corpus.values()), pattern


async def should_render_labels_that_survive_contains_any_parsing(corpus_labels):
    assert len(corpus_labels) == 64
    for label in corpus_labels:
        assert label.startswith("[") and label.endswith("]")
        assert "," not in label and '"' not in label, label


def should_give_abstention_cases_a_behaviour_and_trajectory():
    for case in load("unanswerable.yaml"):
        assert case["vars"]["expected_behavior"].strip()
        types = {(item["type"], item["value"]) for item in case["assert"]}
        if case["metadata"]["category"] == "should_not_retrieve":
            assert ("not-trajectory:tool-used", "search_documents") in types
        else:
            assert ("trajectory:tool-used", "search_documents") in types


def should_label_sections_from_heading_paths(modules):
    labels = modules.sections.covered_section_labels(
        "## Étapes\n\n### Nord\n1. **A à B**\n\n#### Détail\n- x\n\n### Sud\n- y",
        {"header_path": "/GR20/", "section_title": "Étapes", "header_level": 2},
    )
    assert labels == [
        "[GR20 > Étapes]",
        "[GR20 > Étapes > Nord]",
        "[GR20 > Étapes > Nord > Détail]",
        "[GR20 > Étapes > Sud]",
    ]
    assert modules.sections.covered_section_labels("plain", {}) == []


def should_not_take_a_comment_in_code_for_a_section(modules):
    content = (
        "## Install\n\n```sh\n# Copy the file\ncp a b\n```\n\n### Check\n\nRun it."
    )

    labels = modules.sections.covered_section_labels(
        content,
        {"header_path": "/Guide/", "section_title": "Install", "header_level": 2},
    )

    assert labels == ["[Guide > Install]", "[Guide > Install > Check]"]
    assert modules.sections.passage_section_labels(content, "/Guide/Install") == labels


async def should_give_a_title_with_a_slash_one_label_at_every_depth(modules):
    text = "# Guide\n\n## CI/CD\n\nOne.\n\n### Tests\n\nTwo.\n\n### Release\n\nThree."
    parent, *_ = await HierarchicalChunker(chunk_size=300, chunk_overlap=0).split(text)

    labels = modules.sections.covered_section_labels(
        parent.content, parent.metadata.model_dump()
    )

    assert labels == [
        "[Guide]",
        "[Guide > CI > CD]",
        "[Guide > CI > CD > Tests]",
        "[Guide > CI > CD > Release]",
    ]


# Titles that hold a separator, a repeated title, a heading in a code block, and a
# text before the first heading.
AWKWARD_MARKDOWN = """Préambule sans titre.

```sh
# commentaire
```

# / Aller/Retour > Nord

Introduction.

## Eau / Vivres

### Eau > Sources

- 3 litres

#### Détail

- x

### Eau / Vivres

- y

## Carte

| a | b |
"""

# Without any heading, some parts of the split text start with a "# Step" comment: a
# line of code longer than a chunk is cut as text, without its fences.
HEADINGLESS_MARKDOWN = "Notes sans titre.\n\n```sh\n{}\n```".format(
    " ".join(f"# Step {n} runs the script again." for n in range(80))
)


@pytest.mark.parametrize("chunk_size", [300, 40])
async def should_label_the_agent_passages_like_the_stored_chunks(modules, chunk_size):
    texts = [path.read_text(encoding="utf-8") for path in modules.manifest.CORPUS_FILES]
    assert len(texts) == 5
    chunker = HierarchicalChunker(chunk_size=chunk_size, chunk_overlap=10)
    leaves = parents = misleading = 0
    for text in [*texts, AWKWARD_MARKDOWN, HEADINGLESS_MARKDOWN]:
        for chunk in await chunker.split(text):
            passage = AgentPassage.of(
                SearchHit(
                    document_id=UUID(int=1),
                    chunk_id=chunk.id,
                    chunk_content=chunk.content,
                    similarity_score=0.5,
                    document_title="Title",
                    chunk_index=0,
                    metadata=chunk.metadata,
                )
            )
            assert modules.sections.passage_section_labels(
                passage.content, passage.section
            ) == modules.sections.covered_section_labels(
                chunk.content, chunk.metadata.model_dump()
            )
            leaves += chunk.is_leaf
            parents += not chunk.is_leaf
            misleading += passage.section is None and chunk.content.startswith("#")
    # The texts must keep covering each of the three cases.
    assert leaves > 0
    assert parents > 0
    assert misleading > 0


@pytest.mark.parametrize(
    ("content", "section", "label"),
    [
        ("### Secrets\n\nText.", "/Guide/CI/CD/Secrets", "[Guide > CI > CD > Secrets]"),
        # The same label whether the title with a slash is above the passage or its own.
        ("## CI/CD\n\nText.", "/Guide/CI/CD", "[Guide > CI > CD]"),
        ("## 23 / 12\n\nText.", "/Notes/23 / 12", "[Notes > 23 > 12]"),
    ],
)
def should_label_the_agent_sections_as_heading_paths(modules, content, section, label):
    assert modules.sections.passage_section_labels(content, section) == [label]
    assert modules.sections.passage_for_judge(content, section) == f"{label}\n{content}"


async def should_draw_a_reproducible_random_baseline(modules, corpus_labels):
    first = await modules.retrievers.random_sections("Question", 5)
    assert first == await modules.retrievers.random_sections("Question", 5)
    labels = {section.labels[0] for section in first}
    assert len(labels) == 5 and labels <= corpus_labels


async def should_rank_exact_terms_first_with_bm25(modules):
    top = await modules.retrievers.bm25_sections("col de Lano Carrozzu Ciottulu", 3)
    assert top[0].labels == (
        "[GR20 - Grande Randonnée en Corse > Étapes Principales"
        " > Étapes Nord (Calenzana à Vizzavona)]",
    )
    assert await modules.retrievers.bm25_sections("zzzz inconnu", 5) == []


def should_fuse_rankings_by_reciprocal_rank(modules):
    section = modules.retrievers.Section
    a, b, c = section(("[A]",), "a"), section(("[B]",), "b"), section(("[C]",), "c")
    # B is second in both lists, so it beats A and C, each first in only one.
    fused = modules.retrievers.reciprocal_rank_fusion([[a, b], [c, b]], 3)
    assert [item.labels[0] for item in fused] == ["[B]", "[A]", "[C]"]


def should_write_retrieval_assertions_per_gold_section(modules):
    case = load("golden.yaml")[0]
    test = modules.tests.build_tests([case])[0]
    sections = case["vars"]["expected_sections"]
    assert test["vars"] == {"query": case["vars"]["query"]}
    assert test["assert"][0] == {
        "type": "contains-any",
        "metric": "hit_at_k",
        "value": sections,
    }
    (recall,) = [item for item in test["assert"] if item["metric"] == "recall_at_k"]
    assert recall["type"] == "assert-set"
    assert recall["threshold"] == 0
    assert [item["value"] for item in recall["assert"]] == sections
    assert all(item["weight"] == 0 for item in test["assert"][1:])
    assert len(modules.tests.generate_tests()) == len(load("golden.yaml"))


@pytest.mark.parametrize(
    "config", [{"mode": "vector"}, {"top_k": 0}, {"top_k": "5"}, {"top_k": True}]
)
def should_reject_invalid_retrieval_config(modules, config):
    result = modules.retrieve.call_api("Question", {"config": config}, {})
    assert result["error"].startswith("Retrieval failed (ValueError")


def _search_api(monkeypatch, retrievers, handler):
    """Route the retriever's HTTP client to ``handler``; return the requests."""
    requests = []

    def record(request):
        requests.append(request)
        return handler(request)

    client = httpx.AsyncClient

    def mocked(**kwargs):
        return client(transport=httpx.MockTransport(record), **kwargs)

    monkeypatch.setattr(retrievers.httpx, "AsyncClient", mocked)
    return requests


def should_print_rank_labels_and_passages_from_the_search_endpoint(
    modules, monkeypatch
):
    hits = [
        SearchHit(
            document_id=UUID(int=1),
            chunk_id=UUID(int=index),
            chunk_content=content,
            similarity_score=0.5,
            document_title="GR20",
            chunk_index=index,
            metadata=metadata,
        )
        for index, (content, metadata) in enumerate(
            [
                (
                    "### Altitude\n- 2 706 m",
                    ChunkMetadata(
                        header_path="/GR20/Caractéristiques/",
                        section_title="Altitude",
                        header_level=3,
                    ),
                ),
                (
                    "## Statistiques\n| a | b |",
                    ChunkMetadata(
                        header_path="/GR20/",
                        section_title="Statistiques",
                        header_level=2,
                    ),
                ),
            ]
        )
    ]
    monkeypatch.setenv("RAG_EVAL_API_URL", "http://api.test/")

    def answer(request):
        parameters = SearchParameters.model_validate_json(request.content)
        body = SearchResponse.of(parameters, hits).model_dump(mode="json")
        return httpx.Response(200, json=body)

    requests = _search_api(monkeypatch, modules.retrievers, answer)
    result = modules.retrieve.call_api(
        "Question", {"config": {"top_k": 2, "hierarchical": True}}, {}
    )
    assert result["output"] == (
        "---\n[GR20 > Caractéristiques > Altitude]\n### Altitude\n- 2 706 m\n\n"
        "---\n[GR20 > Statistiques]\n## Statistiques\n| a | b |"
    )
    assert [str(request.url) for request in requests] == ["http://api.test/rag/search"]
    # The agent's tool searches text passages only: the same search is measured.
    assert json.loads(requests[0].content) == {
        "query": "Question",
        "top_k": 2,
        "similarity_threshold": 0.0,
        "hierarchical": True,
        "media_type": "text",
    }


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def should_send_the_trace_of_the_case_to_the_search(modules, monkeypatch, mode):
    requests = _search_api(
        monkeypatch, modules.retrievers, lambda request: httpx.Response(503, json={})
    )
    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    options = {"config": {"mode": mode}}

    modules.retrieve.call_api("Question", options, {"traceparent": traceparent})
    modules.retrieve.call_api("Question", options, {})

    traced, untraced = requests
    assert traced.headers["traceparent"] == traceparent
    assert "traceparent" not in untraced.headers


def should_report_a_failed_search_as_a_provider_error(modules, monkeypatch):
    _search_api(
        monkeypatch,
        modules.retrievers,
        lambda request: httpx.Response(503, json={"error_code": 3003}),
    )
    result = modules.retrieve.call_api("Question", {}, {})
    assert result == {"error": "API returned HTTP 503"}


def should_search_the_local_api_without_a_proxy(modules, monkeypatch):
    url = "http://127.0.0.1:8001"
    monkeypatch.setenv("RAG_EVAL_API_URL", url)
    _search_api(
        monkeypatch, modules.retrievers, lambda request: httpx.Response(503, json={})
    )
    client, mounts = modules.retrievers.httpx.AsyncClient, []

    def recorded(**kwargs):
        mounts.append(kwargs.get("mounts"))
        return client(**kwargs)

    monkeypatch.setattr(modules.retrievers.httpx, "AsyncClient", recorded)
    modules.retrieve.call_api("Question", {}, {})
    assert mounts == [{url: None}]
