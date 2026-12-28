"""Promptfoo provider that runs retrieval alone and prints what it retrieved.

Modes (see ``retrievers.py``): ``dense`` calls the running API's
``POST /rag/search``, so this suite is not a PR check;
``random``, ``bm25`` and ``hybrid`` are reference columns.

The output is one block per hit, best first: a ``---`` line, one line per bracketed
label of every section the hit covers, then the passage text. The rank is not written:
the ``answer_pattern`` of a case can be a single digit. ``contains`` assertions on
labels give hit@k and recall@k; the ``answer_pattern`` regex on the passages gives
a chunker-independent "key fact retrieved in the top k".
"""

import asyncio
from typing import Any

import httpx

from eval.offline.retrieval.retrievers import (
    Section,
    bm25_sections,
    dense_sections,
    hybrid_sections,
    random_sections,
)

MODES = {"dense", "random", "bm25", "hybrid"}


def _config(options: dict[str, Any]) -> tuple[str, int, bool]:
    config = options.get("config", {})
    mode = str(config.get("mode", "dense"))
    if mode not in MODES:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    top_k = config.get("top_k", 5)
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    return mode, top_k, config.get("hierarchical", False) is True


async def _retrieve(
    prompt: str, options: dict[str, Any], traceparent: str | None
) -> list[Section]:
    mode, top_k, hierarchical = _config(options)
    if mode == "random":
        return await random_sections(prompt, top_k)
    if mode == "bm25":
        return await bm25_sections(prompt, top_k)
    if mode == "hybrid":
        return await hybrid_sections(prompt, top_k, traceparent)
    return await dense_sections(prompt, top_k, hierarchical, traceparent)


def render(sections: list[Section]) -> str:
    return "\n\n".join(
        "\n".join(["---", *section.labels, section.content]) for section in sections
    )


def call_api(prompt, options, context):
    """Return the ranked sections; the reference never reaches retrieval."""
    try:
        sections = asyncio.run(_retrieve(prompt, options, context.get("traceparent")))
    except httpx.HTTPStatusError as error:
        return {"error": f"API returned HTTP {error.response.status_code}"}
    except Exception as error:
        return {"error": f"Retrieval failed ({type(error).__name__}: {error})"}
    if not sections:
        return {"error": "Retrieval returned no section"}
    return {
        "output": render(sections),
        "metadata": {"ranking": [list(section.labels) for section in sections]},
    }
