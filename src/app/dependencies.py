"""Composition root of the RAG: the only place that gives its services their adapters.

FastAPI resolves the ``get_*`` generators with ``Depends``. The agent's tools and the
scripts, which have no such container, open the same services with ``async with``.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from app.adapters.llm import get_embeddings_client
from app.adapters.parsing.chunker import get_chunker
from app.adapters.parsing.extractors import get_extractor
from app.adapters.persistence.unit_of_work import open_unit_of_work
from app.adapters.storage.object_storage import get_storage
from app.config.settings import settings
from app.ports.rag import RagRepositoryPort, RagUnitOfWork
from app.services.rag.domain_service import DomainService
from app.services.rag.indexation_service import IndexationService
from app.services.rag.interrogation_service import InterrogationService
from app.services.rag.reindexation_service import ReindexationService


async def get_rag_repository() -> AsyncGenerator[RagRepositoryPort]:
    """Read the stored documents; what is written here is not committed."""
    async with open_unit_of_work() as uow:
        yield uow.rag


def _create_indexation_service(uow: RagUnitOfWork) -> IndexationService:
    return IndexationService(
        uow=uow,
        embeddings=get_embeddings_client(),
        storage=get_storage(),
        select_extractor=get_extractor,
        chunker=get_chunker(),
        config=settings.rag,
    )


async def get_indexation_service() -> AsyncGenerator[IndexationService]:
    """Index and delete documents, one transaction per call."""
    async with open_unit_of_work() as uow:
        yield _create_indexation_service(uow)


async def get_reindexation_service() -> AsyncGenerator[ReindexationService]:
    """Rebuild the stored documents, one transaction per document."""
    async with open_unit_of_work() as uow:
        yield ReindexationService(
            indexation=_create_indexation_service(uow),
            uow=uow,
            embeddings=get_embeddings_client(),
            storage=get_storage(),
            config=settings.rag,
        )


async def get_domain_service() -> AsyncGenerator[DomainService]:
    """Create, describe and delete domains, one transaction per call."""
    async with open_unit_of_work() as uow:
        yield DomainService(uow)


async def get_interrogation_service() -> AsyncGenerator[InterrogationService]:
    """Search the indexed documents."""
    async with open_unit_of_work() as uow:
        yield InterrogationService(
            uow=uow, embeddings=get_embeddings_client(), config=settings.rag
        )


open_rag_repository = asynccontextmanager(get_rag_repository)
open_indexation_service = asynccontextmanager(get_indexation_service)
open_domain_service = asynccontextmanager(get_domain_service)
open_interrogation_service = asynccontextmanager(get_interrogation_service)
