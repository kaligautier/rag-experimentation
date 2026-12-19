"""Index the offline evaluation corpus into the database selected by RAG_DB_URL.

Run through ``just eval-index``, which recreates the dedicated ``rag_eval``
database first, so every campaign starts from the same clean corpus. Embeds every
leaf section with the configured Vertex model.
"""

import asyncio
import logging

from app.adapters.llm.embeddings_service import EmbeddingsClient
from app.adapters.persistence.database import close_db, get_session, init_db
from app.adapters.persistence.rag_repository import RagRepository
from app.services.rag.indexation_service import IndexationService
from eval.offline.manifest import CORPUS_FILES, CORPUS_VERSION

logger = logging.getLogger(__name__)


async def index_corpus() -> None:
    await init_db()
    try:
        for path in CORPUS_FILES:
            async with await get_session() as session:
                service = IndexationService(
                    EmbeddingsClient(), RagRepository(session), session
                )
                async with service.indexing_document(
                    content=path.read_bytes(),
                    title=path.name,
                    uri=f"eval-corpus/{CORPUS_VERSION}/{path.name}",
                    mime_type="text/markdown",
                    filename=path.name,
                ) as result:
                    await session.commit()
            logger.info("Indexed %s: %s chunks", path.name, result.chunk_count)
    finally:
        await close_db()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    asyncio.run(index_corpus())
