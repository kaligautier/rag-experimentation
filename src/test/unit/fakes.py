"""Doubles of the RAG ports: the services take them as constructor arguments."""

from unittest.mock import AsyncMock

from app.ports.rag import RagRepositoryPort, RagUnitOfWork


def fake_unit_of_work() -> AsyncMock:
    """An empty database that accepts every write and searches nothing."""
    uow = AsyncMock(spec=RagUnitOfWork)
    uow.rag = AsyncMock(spec=RagRepositoryPort)
    uow.rag.get_document_by_hash.return_value = None
    uow.rag.find_other_embedding_model.return_value = None
    uow.rag.update_document.side_effect = lambda document: document
    return uow
