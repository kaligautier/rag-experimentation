"""Retrievers compared by the retrieval suite, each returning ranked sections.

``dense`` asks the running API (``POST /rag/search``, text passages only, as the
agent's tool does), so any change behind the endpoint (another index, a reranker, a
new chunker) is evaluated without touching this file. ``random``, ``bm25`` and
``hybrid`` are reference columns computed here on the evaluation corpus: a floor to
beat, a lexical family, and a reciprocal rank fusion of both families.
"""

import hashlib
import math
import os
import random
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import httpx

from app.adapters.parsing.chunker import get_chunker
from eval.offline.manifest import CORPUS_FILES
from eval.proxies import direct_mounts
from eval.sections import (
    SEPARATOR,
    chunk_section_parts,
    covered_section_labels,
    section_label,
)

# Common French function words; numbers and proper nouns are kept on purpose.
_STOPWORDS = frozenset(
    "a au aux avec ce ces dans de des du en est et il la le les leur l d un une "
    "ou par pas pour qu que qui sa se son sur ses ne y on quel quelle quels quelles "
    "combien comment faut elle sont t".split()
)
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
HYBRID_DEPTH = 20
DEFAULT_API_URL = "http://127.0.0.1:8001"
SEARCH_TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class Section:
    """One retrieved unit: the labels it covers and its text."""

    labels: tuple[str, ...]
    content: str


def tokenize(text: str) -> list[str]:
    """Lowercase, strip accents, keep word and number tokens."""
    folded = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(char for char in folded if not unicodedata.combining(char))
    return [
        token for token in re.findall(r"\w+", ascii_text) if token not in _STOPWORDS
    ]


async def corpus_sections() -> list[Section]:
    """Leaf sections of the evaluation corpus, chunked like indexing does.

    Split parts of an oversized section share its label and are joined.
    """
    chunker = get_chunker()
    contents: dict[str, list[str]] = {}
    for path in CORPUS_FILES:
        for chunk in await chunker.split(path.read_text(encoding="utf-8")):
            if chunk.is_leaf:
                label = section_label(chunk_section_parts(chunk.metadata.model_dump()))
                contents.setdefault(label, []).append(chunk.content)
    return [Section((label,), "\n".join(parts)) for label, parts in contents.items()]


async def corpus_leaf_labels() -> list[str]:
    return [section.labels[0] for section in await corpus_sections()]


async def random_sections(query: str, top_k: int) -> list[Section]:
    """``top_k`` distinct leaf sections drawn with a seed derived from the query."""
    seed = int.from_bytes(hashlib.sha256(query.encode("utf-8")).digest()[:8], "big")
    sections = await corpus_sections()
    return random.Random(seed).sample(sections, min(top_k, len(sections)))


async def bm25_sections(query: str, top_k: int) -> list[Section]:
    """Okapi BM25 over leaf sections; the heading path is part of the text."""
    sections = await corpus_sections()
    documents = [
        tokenize(section.labels[0].strip("[]").replace(SEPARATOR, " ") + " ")
        + tokenize(section.content)
        for section in sections
    ]
    average_length = sum(map(len, documents)) / len(documents)
    frequencies = Counter(term for document in documents for term in set(document))
    terms = set(tokenize(query))
    scored = []
    for index, document in enumerate(documents):
        counts = Counter(document)
        score = 0.0
        for term in terms & counts.keys():
            idf = math.log(
                1
                + (len(documents) - frequencies[term] + 0.5) / (frequencies[term] + 0.5)
            )
            tf = counts[term]
            norm = BM25_K1 * (1 - BM25_B + BM25_B * len(document) / average_length)
            score += idf * tf * (BM25_K1 + 1) / (tf + norm)
        scored.append((score, index))
    # Ties keep corpus order, like the dense search's deterministic tie-break.
    ranked = sorted(scored, key=lambda item: (-item[0], item[1]))
    return [sections[index] for score, index in ranked[:top_k] if score > 0]


async def dense_sections(
    query: str, top_k: int, hierarchical: bool, traceparent: str | None = None
) -> list[Section]:
    """Ask the API's search endpoint and read only its public result fields.

    With ``traceparent``, the spans of the search join the trace of the case.
    """
    api_url = (os.environ.get("RAG_EVAL_API_URL") or DEFAULT_API_URL).rstrip("/")
    async with httpx.AsyncClient(
        base_url=api_url,
        timeout=SEARCH_TIMEOUT_SECONDS,
        mounts=direct_mounts(api_url),
        headers={"traceparent": traceparent} if traceparent else None,
    ) as client:
        response = await client.post(
            "/rag/search",
            json={
                "query": query,
                "top_k": top_k,
                "similarity_threshold": 0.0,
                "hierarchical": hierarchical,
                "media_type": "text",
            },
        )
    response.raise_for_status()
    sections = []
    for hit in response.json()["results"]:
        metadata = hit.get("metadata")
        labels = covered_section_labels(
            hit["content"], metadata if isinstance(metadata, dict) else {}
        )
        sections.append(Section(tuple(labels), hit["content"]))
    return sections


def reciprocal_rank_fusion(rankings: list[list[Section]], top_k: int) -> list[Section]:
    """Fuse rankings by 1 / (RRF_K + rank), keyed by the section's first label."""
    scores: dict[str, float] = {}
    by_label: dict[str, Section] = {}
    for ranking in rankings:
        for rank, section in enumerate(ranking, start=1):
            key = section.labels[0] if section.labels else section.content
            scores[key] = scores.get(key, 0.0) + 1 / (RRF_K + rank)
            by_label.setdefault(key, section)
    ordered = sorted(scores, key=lambda key: -scores[key])
    return [by_label[key] for key in ordered[:top_k]]


async def hybrid_sections(
    query: str, top_k: int, traceparent: str | None = None
) -> list[Section]:
    dense = await dense_sections(
        query, HYBRID_DEPTH, hierarchical=False, traceparent=traceparent
    )
    lexical = await bm25_sections(query, HYBRID_DEPTH)
    return reciprocal_rank_fusion([dense, lexical], top_k)
