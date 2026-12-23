"""Tool for searching documents in the RAG system."""

import logging

from google.adk.tools import ToolContext

from app.adapters.llm import get_embeddings_client
from app.adapters.persistence.database import get_session
from app.adapters.persistence.rag_repository import RagRepository
from app.components.tools.custom._errors import tool_error_result
from app.config.settings import settings
from app.services.rag.interrogation_service import InterrogationService
from app.services.rag.models import MediaType

logger = logging.getLogger(__name__)


async def search_documents(
    query: str,
    top_k: int | None = None,
    similarity_threshold: float | None = None,
    hierarchical: bool = True,
    embedding_dimensions: int | None = None,
    tool_context: ToolContext | None = None,
) -> dict:
    """Search the indexed documents. Call it before answering a question about facts.

    Args:
        query: What to look for, as a question or key words
        top_k: Number of results to return; leave it out for the configured number
        similarity_threshold: Minimum similarity score; leave it out as well
        hierarchical: Include parent context when a majority of children match
        embedding_dimensions: MRL prefix size; defaults to the stored dimension
        tool_context: ADK tool context

    Returns:
        Dictionary with search results
    """
    try:
        logger.info("Searching documents with a query of %d characters", len(query))

        # Initialize services
        embeddings_client = get_embeddings_client()
        async with await get_session() as session:
            repository = RagRepository(session)
            interrogation_service = InterrogationService(
                embeddings_client, repository, session
            )

            # Search
            hits = await interrogation_service.search(
                query=query,
                top_k=top_k,
                similarity_threshold=similarity_threshold,
                # The agent answers from passages: it cannot see an image or hear a
                # voice note, of which a result only holds the title.
                media_type=MediaType.TEXT,
                hierarchical=hierarchical,
                embedding_dimensions=embedding_dimensions,
            )

            # Format results
            results = [
                {
                    "document_id": str(hit.document_id),
                    "document_title": hit.document_title,
                    "chunk_id": str(hit.chunk_id),
                    "chunk_index": hit.chunk_index,
                    "similarity_score": round(hit.similarity_score, 3),
                    "content": hit.chunk_content,
                    "metadata": hit.metadata,
                    "hierarchy": hit.hierarchy.model_dump(mode="json")
                    if hit.hierarchy
                    else None,
                    "matched_chunk_ids": [
                        str(chunk_id) for chunk_id in hit.matched_chunk_ids
                    ],
                    "score_type": hit.score_type,
                }
                for hit in hits
            ]

            return {
                "status": "success",
                "query": query,
                "embedding_dimensions": (
                    settings.rag.EMBEDDING_DIMENSIONS
                    if embedding_dimensions is None
                    else embedding_dimensions
                ),
                "result_count": len(results),
                "results": results,
            }
    except Exception as e:
        return tool_error_result(e, "Document search", logger)
