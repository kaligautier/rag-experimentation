"""Validate offline RAG datasets, section labels and retrieval, with no model call."""

import json
import re
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import yaml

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
        {
            "content": "### Altitude\n- 2 706 m",
            "metadata": {
                "header_path": "/GR20/Caractéristiques/",
                "section_title": "Altitude",
                "header_level": 3,
            },
        },
        {
            "content": "## Statistiques\n| a | b |",
            "metadata": {
                "header_path": "/GR20/",
                "section_title": "Statistiques",
                "header_level": 2,
            },
        },
    ]
    monkeypatch.setenv("RAG_EVAL_API_URL", "http://api.test/")
    requests = _search_api(
        monkeypatch,
        modules.retrievers,
        lambda request: httpx.Response(
            200, json={"status": "success", "result_count": 2, "results": hits}
        ),
    )
    result = modules.retrieve.call_api(
        "Question", {"config": {"top_k": 2, "hierarchical": True}}, {}
    )
    assert result["output"] == (
        "#1\n[GR20 > Caractéristiques > Altitude]\n### Altitude\n- 2 706 m\n\n"
        "#2\n[GR20 > Statistiques]\n## Statistiques\n| a | b |"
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
