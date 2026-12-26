"""Index the offline evaluation corpus into the database selected by RAG_DB_URL.

Run through ``just eval-index``, which recreates the dedicated ``rag_eval``
database first, so every campaign starts from the same clean corpus. Embeds every
leaf section with the embedding model the application is configured for
(``get_embeddings_client``), so the corpus vectors match the queries.

The recipe does not touch a database given by RAG_EVAL_DB_URL: this script then refuses
one that already holds documents, which would take part in the results.
"""

import asyncio
import logging

from app.adapters.persistence.database import init_db
from app.adapters.persistence.unit_of_work import open_unit_of_work
from app.dependencies import open_indexation_service
from eval.lifecycle import release_loop_resources
from eval.offline.manifest import CORPUS_FILES, CORPUS_VERSION

logger = logging.getLogger(__name__)


async def index_corpus() -> None:
    try:
        await init_db()
        async with open_unit_of_work() as uow:
            _, total = await uow.rag.list_documents(limit=1)
        if total:
            raise SystemExit(
                f"The evaluation database already holds {total} documents: empty it, "
                "or unset RAG_EVAL_DB_URL to use the local one."
            )
        for path in CORPUS_FILES:
            async with open_indexation_service() as service:
                # The service commits the document itself.
                result = await service.index_document(
                    content=path.read_bytes(),
                    title=path.name,
                    uri=f"eval-corpus/{CORPUS_VERSION}/{path.name}",
                    mime_type="text/markdown",
                    filename=path.name,
                )
            logger.info("Indexed %s: %s chunks", path.name, result.chunk_count)
    finally:
        await release_loop_resources()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    asyncio.run(index_corpus())
