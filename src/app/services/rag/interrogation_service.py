"""Document search/interrogation service for RAG."""

import logging
from collections.abc import Sequence

from app.config.settings import RagSettings
from app.ports.rag import EmbeddingsServicePort, RagUnitOfWork
from app.services.rag.hierarchical_retrieval import merge_parent_contexts
from app.services.rag.models import SearchHit, SearchParameters
from app.utils.error import ConfigurationError, EmbeddingSchemaMismatchError
from app.utils.tracing import AttributeValue, traced

logger = logging.getLogger(__name__)


class InterrogationService:
    """Service for searching documents via vector similarity."""

    def __init__(
        self,
        uow: RagUnitOfWork,
        embeddings: EmbeddingsServicePort,
        config: RagSettings,
    ):
        self._uow = uow
        self._embeddings = embeddings
        self._config = config

    async def search(self, parameters: SearchParameters) -> list[SearchHit]:
        """Rank the indexed passages by their similarity to the question.

        The unit of work must have no pending changes: its read-only transaction ends
        before the embedding call, so that it does not hold a pooled connection.

        Raises:
            DomainNotFoundError: The domain to search does not exist.
        """
        top_k, threshold = parameters.top_k, parameters.similarity_threshold
        if top_k is None:
            top_k = self._config.TOP_K
        if threshold is None:
            threshold = self._config.SIMILARITY_THRESHOLD
        attributes = _search_attributes(parameters, top_k, threshold)
        with traced("rag.search", attributes) as search_span:
            await self._uow.require_embedding_schema()
            if parameters.domain is not None:
                await self._uow.rag.require_domain(parameters.domain)
            await self._require_one_embedding_model()
            await self._uow.rollback()
            query_embedding = await self._embeddings.embed_query(
                parameters.query, dimensions=parameters.compared_dimensions
            )
            _require_dimensions(query_embedding, parameters.compared_dimensions)

            logger.info(
                "Searching with top_k=%s, threshold=%s, embedding_dimensions=%s",
                top_k,
                threshold,
                parameters.compared_dimensions,
            )
            with traced("rag.vector_search") as span:
                hits = await self._uow.rag.search(
                    query_embedding,
                    top_k=top_k,
                    similarity_threshold=threshold,
                    media_type=parameters.media_type,
                    domain=parameters.domain,
                )
                span.set_attribute("rag.result_count", len(hits))
            if parameters.hierarchical:
                with traced("rag.merge_parents"):
                    hits = await merge_parent_contexts(
                        hits, self._uow.rag, self._config.MAX_PARENT_TOKENS
                    )
            search_span.set_attribute("rag.result_count", len(hits))
            if hits:
                search_span.set_attribute(
                    "rag.best_similarity", hits[0].similarity_score
                )
            logger.info("Found %s search results", len(hits))
            return hits

    async def _require_one_embedding_model(self) -> None:
        """Refuse to rank a question against the vectors of another model."""
        model = self._config.EMBEDDING_MODEL
        others = await self._uow.rag.find_documents_of_other_models(model)
        if others:
            stored = others[0].embedding_model
            raise EmbeddingSchemaMismatchError(
                f"Some documents were embedded with {stored}, not {model}. "
                "Reindex them or delete them.",
                details={
                    "stored": stored,
                    "expected": model,
                    # The first ones only: there can be thousands of them.
                    "document_ids": [str(document.id) for document in others],
                },
            )


def _require_dimensions(query_embedding: Sequence[float], expected: int) -> None:
    """Refuse a shorter vector than asked, which would be compared without an error."""
    if len(query_embedding) != expected:
        raise ConfigurationError(
            "Query embedding dimension does not match requested search dimension",
            details={"embedding": len(query_embedding), "requested": expected},
        )


def _search_attributes(
    parameters: SearchParameters, top_k: int, threshold: float
) -> dict[str, AttributeValue]:
    """What was asked of the search, without the question."""
    attributes: dict[str, AttributeValue] = {
        "rag.top_k": top_k,
        "rag.similarity_threshold": threshold,
        "rag.hierarchical": parameters.hierarchical,
    }
    if parameters.domain is not None:
        attributes["rag.domain"] = parameters.domain
    return attributes
