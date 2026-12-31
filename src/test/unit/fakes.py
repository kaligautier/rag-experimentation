"""Doubles of the RAG ports: the services take them as constructor arguments."""

from unittest.mock import AsyncMock

from app.ports.rag import EmbeddingsServicePort, RagRepositoryPort, RagUnitOfWork


def fake_unit_of_work() -> AsyncMock:
    """An empty database that accepts every write and searches nothing."""
    uow = AsyncMock(spec=RagUnitOfWork)
    uow.rag = AsyncMock(spec=RagRepositoryPort)
    uow.rag.get_document_by_hash.return_value = None
    uow.rag.create_document.return_value = True
    uow.rag.find_documents_of_other_models.return_value = []
    uow.rag.update_document.side_effect = lambda document: document
    return uow


def fake_embeddings() -> AsyncMock:
    """A model that gives every question the same vector, of the size asked for."""
    embeddings = AsyncMock(spec=EmbeddingsServicePort)
    embeddings.embed_query.side_effect = lambda text, dimensions: [1.0] * dimensions
    return embeddings
