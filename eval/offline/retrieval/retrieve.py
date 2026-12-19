"""Promptfoo provider that runs retrieval alone and returns section labels.

``mode: vector`` calls the application's search service, which embeds the query
with the configured Vertex model (so this suite calls a model API and is not a
PR check). ``mode: random`` returns ``top_k`` leaf sections of the evaluation
corpus drawn with a seed derived from the query: the baseline a retriever must
clearly beat, or the corpus is too easy.

The output lists one bracketed label per line, in rank order, for every section
each hit covers (see ``eval/sections.py``); ``contains-any`` on the expected
labels is then hit@k.
"""

import asyncio
import hashlib
import random
from typing import Any

from app.adapters.llm.embeddings_service import EmbeddingsClient
from app.adapters.parsing.chunker import get_chunker
from app.adapters.persistence.database import close_db, get_session
from app.adapters.persistence.rag_repository import RagRepository
from app.services.rag.interrogation_service import InterrogationService
from eval.offline.manifest import CORPUS_FILES
from eval.sections import chunk_section_parts, covered_section_labels, section_label


def _config(options: dict[str, Any]) -> tuple[str, int, bool]:
    config = options.get("config", {})
    mode = str(config.get("mode", "vector"))
    if mode not in {"vector", "random"}:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    top_k = config.get("top_k", 5)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    return mode, top_k, config.get("hierarchical", False) is True


async def corpus_leaf_labels() -> list[str]:
    """Leaf section labels of the evaluation corpus, chunked like indexing does."""
    chunker = get_chunker()
    labels: list[str] = []
    for path in CORPUS_FILES:
        for chunk in await chunker.split(path.read_text(encoding="utf-8")):
            label = section_label(chunk_section_parts(chunk.metadata))
            if chunk.is_leaf and label not in labels:
                labels.append(label)
    return labels


async def random_sections(query: str, top_k: int) -> list[str]:
    seed = int.from_bytes(hashlib.sha256(query.encode("utf-8")).digest()[:8], "big")
    labels = await corpus_leaf_labels()
    return random.Random(seed).sample(labels, min(top_k, len(labels)))


async def vector_sections(query: str, top_k: int, hierarchical: bool) -> list[str]:
    try:
        async with await get_session() as session:
            service = InterrogationService(
                EmbeddingsClient(), RagRepository(session), session
            )
            hits = await service.search(
                query=query,
                top_k=top_k,
                similarity_threshold=0.0,
                hierarchical=hierarchical,
            )
    finally:
        # asyncio.run creates a new loop per call; do not reuse its DB pool.
        await close_db()
    labels: list[str] = []
    for hit in hits:
        for label in covered_section_labels(hit.chunk_content, hit.metadata):
            if label not in labels:
                labels.append(label)
    return labels


async def _retrieve(prompt: str, options: dict[str, Any]) -> list[str]:
    mode, top_k, hierarchical = _config(options)
    if mode == "random":
        return await random_sections(prompt, top_k)
    return await vector_sections(prompt, top_k, hierarchical)


def call_api(prompt, options, context):
    """Return retrieved section labels; the reference never reaches retrieval."""
    try:
        labels = asyncio.run(_retrieve(prompt, options))
    except Exception as error:
        return {"error": f"Retrieval failed ({type(error).__name__}: {error})"}
    if not labels:
        return {"error": "Retrieval returned no section"}
    return {"output": "\n".join(labels), "metadata": {"sections": labels}}
