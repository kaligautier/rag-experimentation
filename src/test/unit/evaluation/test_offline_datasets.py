"""Validate offline RAG datasets, section labels and retrieval, with no model call."""

import re
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[4]
DATASETS = ROOT / "eval" / "offline" / "datasets"
ANSWERABLE = {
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
        retrieve=import_module("eval.offline.retrieval.retrieve"),
    )


def load(name):
    return yaml.safe_load((DATASETS / name).read_text(encoding="utf-8"))


@pytest.fixture
async def corpus_labels(modules):
    return set(await modules.retrieve.corpus_leaf_labels())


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


def should_cover_every_answerable_stratum_with_enough_cases():
    cases = load("golden.yaml")
    assert len(cases) >= 40
    assert {case["metadata"]["category"] for case in cases} == ANSWERABLE
    assert len(load("unanswerable.yaml")) >= 15


async def should_anchor_answerable_cases_on_existing_sections(corpus_labels):
    for case in load("golden.yaml"):
        variables = case["vars"]
        assert variables["reference"].strip()
        # The key-fact regex must at least match the reference it summarises.
        assert re.search(variables["answer_pattern"], variables["reference"]), case[
            "description"
        ]
        sections = variables["expected_sections"]
        assert sections and len(sections) == len(set(sections))
        for label in sections:
            assert label in corpus_labels, f"{case['description']}: {label}"


async def should_render_labels_that_survive_contains_any_parsing(corpus_labels):
    assert len(corpus_labels) == 56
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
    first = await modules.retrieve.random_sections("Question", 5)
    assert first == await modules.retrieve.random_sections("Question", 5)
    assert len(set(first)) == 5 and set(first) <= corpus_labels


@pytest.mark.parametrize(
    "config", [{"mode": "bm25"}, {"top_k": 0}, {"top_k": "5"}, {"top_k": True}]
)
def should_reject_invalid_retrieval_config(modules, config):
    result = modules.retrieve.call_api("Question", {"config": config}, {})
    assert result["error"].startswith("Retrieval failed (ValueError")


def should_return_one_label_per_line_in_rank_order(modules, monkeypatch):
    hits = [
        SimpleNamespace(
            chunk_content="### Altitude\n- 2 706 m",
            metadata={
                "header_path": "/GR20/Caractéristiques/",
                "section_title": "Altitude",
                "header_level": 3,
            },
        ),
        SimpleNamespace(
            chunk_content="## Statistiques\n| a | b |",
            metadata={
                "header_path": "/GR20/",
                "section_title": "Statistiques",
                "header_level": 2,
            },
        ),
    ]
    search = AsyncMock(return_value=hits)
    session = AsyncMock()
    session.__aenter__.return_value = session
    monkeypatch.setattr(
        modules.retrieve, "get_session", AsyncMock(return_value=session)
    )
    monkeypatch.setattr(modules.retrieve, "EmbeddingsClient", lambda: None)
    monkeypatch.setattr(modules.retrieve, "RagRepository", lambda session: None)
    monkeypatch.setattr(
        modules.retrieve,
        "InterrogationService",
        lambda *args: SimpleNamespace(search=search),
    )
    close_db = AsyncMock()
    monkeypatch.setattr(modules.retrieve, "close_db", close_db)
    result = modules.retrieve.call_api(
        "Question", {"config": {"top_k": 2, "hierarchical": True}}, {}
    )
    assert result["output"] == (
        "[GR20 > Caractéristiques > Altitude]\n[GR20 > Statistiques]"
    )
    search.assert_awaited_once_with(
        query="Question", top_k=2, similarity_threshold=0.0, hierarchical=True
    )
    close_db.assert_awaited_once()
