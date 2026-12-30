"""Check, before a suite, that the API it calls serves the evaluation corpus.

``/health`` answers whatever the database. On another one, or on a ``rag_eval``
indexed before a corpus change, the suite would score other documents and nothing in
its report would say so.

Run by the suites of the justfile, which set ``RAG_EVAL_API_URL``.
"""

import os
import sys
from collections import Counter

import httpx

from eval.offline.manifest import CORPUS_FILES, CORPUS_VERSION, corpus_uri
from eval.proxies import direct_mounts

TIMEOUT_SECONDS = 30.0


def corpus_problem(api_url: str) -> str | None:
    """Why this API must not be evaluated, or None when it serves the corpus."""
    expected = Counter(corpus_uri(path) for path in CORPUS_FILES)
    try:
        with httpx.Client(
            base_url=api_url, timeout=TIMEOUT_SECONDS, mounts=direct_mounts(api_url)
        ) as client:
            # One more than expected is enough to see a document that is not ours.
            response = client.get(
                "/rag/documents", params={"limit": expected.total() + 1}
            )
        response.raise_for_status()
        listing = response.json()
        served = Counter(document["uri"] for document in listing["documents"])
        total = listing["total"]
    except httpx.HTTPStatusError as error:
        return (
            f"GET /rag/documents returned HTTP {error.response.status_code} at "
            f"{api_url}."
        )
    except (httpx.HTTPError, httpx.InvalidURL) as error:
        return (
            f"No RAG API at {api_url} ({type(error).__name__}): start it with "
            "`just eval-api`, or unset RAG_EVAL_API_URL to let the suite start its own."
        )
    except (ValueError, KeyError, TypeError):
        return f"GET /rag/documents returned no document list at {api_url}."
    if served == expected:
        return None
    unexpected, missing = served - expected, expected - served
    kind, uris = ("unexpected", unexpected) if unexpected else ("missing", missing)
    return (
        f"{api_url} does not serve exactly the {expected.total()} documents of the "
        f"evaluation corpus {CORPUS_VERSION}: it lists {total}, {kind} "
        f"{next(iter(uris))!r}. Run `just eval-index`; a server given through "
        "RAG_EVAL_API_URL must use the database it indexes."
    )


if __name__ == "__main__":
    # A message goes to stderr with status 1; None is a success.
    sys.exit(corpus_problem(os.environ["RAG_EVAL_API_URL"]))
