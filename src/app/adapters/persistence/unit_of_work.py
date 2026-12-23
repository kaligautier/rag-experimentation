"""The RAG transaction, held by one SQLAlchemy session."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.persistence.database import open_session, require_embedding_schema
from app.adapters.persistence.rag_repository import RagRepository
from app.ports.rag import RagRepositoryPort, RagUnitOfWork


class SqlAlchemyRagUnitOfWork(RagUnitOfWork):
    """Share one session between the repository and the transaction."""

    def __init__(self, session: AsyncSession):
        self._session = session
        self._rag = RagRepository(session)

    @property
    def rag(self) -> RagRepositoryPort:
        return self._rag

    async def require_embedding_schema(self) -> None:
        await require_embedding_schema(self._session)

    async def commit(self) -> None:
        await self._session.commit()

    async def rollback(self) -> None:
        await self._session.rollback()


@asynccontextmanager
async def open_unit_of_work() -> AsyncGenerator[RagUnitOfWork]:
    """Open a session for the block; success, error or cancellation closes it."""
    async with open_session() as session:
        yield SqlAlchemyRagUnitOfWork(session)
