"""Async SQLAlchemy engine and sessions for the Liquibase-managed RAG schema."""

import logging
import os

from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.config.settings import RagSettings, settings
from app.utils.error import ConfigurationError, EmbeddingSchemaMismatchError

logger = logging.getLogger(__name__)

# The first version with subvector().
MIN_PGVECTOR_VERSION = (0, 7)

# From a container, host.docker.internal is the machine that runs it.
LOCAL_DATABASE_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


async def require_embedding_schema(connection: AsyncConnection | AsyncSession) -> None:
    """Reject missing or incompatible vectors before calling the embedding provider."""
    vector_type = await connection.scalar(
        text(
            "SELECT t.typname || '(' || a.atttypmod || ')' "
            "FROM pg_attribute a JOIN pg_type t ON t.oid = a.atttypid "
            "WHERE a.attrelid = to_regclass('rag_chunks') "
            "AND a.attname = 'embedding' AND NOT a.attisdropped "
            "AND to_regclass('rag_documents') IS NOT NULL "
            # The last column added by the migrations stands for all of them.
            "AND EXISTS (SELECT FROM pg_attribute m "
            "WHERE m.attrelid = to_regclass('rag_domains') "
            "AND m.attname = 'keywords' AND NOT m.attisdropped)"
        )
    )
    if vector_type is None:
        raise ConfigurationError(
            "RAG schema not found or out of date. Apply the Liquibase migrations "
            "with `just migrate`, or `just migrate-external` for another database.",
            details={"tables": ["rag_domains", "rag_documents", "rag_chunks"]},
        )
    expected_type = f"vector({RagSettings.EMBEDDING_DIMENSIONS})"
    if vector_type != expected_type:
        raise EmbeddingSchemaMismatchError(
            f"RAG schema uses {vector_type}, expected {expected_type}. "
            "Apply the Liquibase migrations, then index the documents again.",
            details={"stored": vector_type, "expected": expected_type},
        )


async def _warn_about_old_pgvector(connection: AsyncConnection) -> None:
    """Say which searches an old extension cannot run, instead of a later error 500."""
    version = await connection.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    )
    if version and tuple(map(int, version.split(".")[:2])) < MIN_PGVECTOR_VERSION:
        logger.warning(
            "pgvector %s is older than %s.%s: a search with embedding_dimensions "
            "fails. Update the extension.",
            version,
            *MIN_PGVECTOR_VERSION,
        )


def _warn_about_unverified_server(db_url: str) -> None:
    """Say that another server could pose as a remote database and get the password.

    asyncpg reads the hosts and the mode in the URL, else in PGHOST and PGSSLMODE.
    ``require`` encrypts the connection without checking who answers; only
    ``verify-full`` checks the certificate and the host name.
    """
    url = make_url(db_url)
    _, arguments = url.get_dialect()().create_connect_args(url)
    hosts = arguments.get("host") or os.environ.get("PGHOST", "")
    if isinstance(hosts, str):
        hosts = hosts.split(",")
    if all(
        not host or host in LOCAL_DATABASE_HOSTS or host.startswith("/")
        for host in hosts
    ):
        return
    mode = str(arguments.get("ssl") or os.environ.get("PGSSLMODE") or "prefer")
    if mode.replace("_", "-") != "verify-full":
        logger.warning(
            "The database server is not verified (ssl=%s): use ssl=verify-full in "
            "RAG_DB_URL, with the CA certificate in PGSSLROOTCERT. See docs/SETUP.md.",
            mode,
        )


def _get_async_engine():
    """Create the async engine; the Vector SQLAlchemy type handles conversion."""
    engine = create_async_engine(
        settings.rag.DB_URL,
        echo=settings.DEBUG,
        # The values are passages and titles: keep them out of errors and logs.
        hide_parameters=True,
        pool_size=settings.rag.DB_POOL_SIZE,
        max_overflow=settings.rag.DB_MAX_OVERFLOW,
        pool_pre_ping=True,
        pool_recycle=3600,
        connect_args={
            "timeout": 30,
        },
    )

    return engine


# Global async engine and session factory
_async_engine = _get_async_engine()
_async_session_factory = async_sessionmaker(
    bind=_async_engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
    autocommit=False,
)


def open_session() -> AsyncSession:
    """Create a session for one ``async with`` block.

    Closing it rolls back unfinished transactions, including failed writes and read
    transactions.
    """
    return _async_session_factory()


async def close_db() -> None:
    """Close the database connection pool."""
    await _async_engine.dispose()


async def init_db() -> None:
    """Check the migrated schema at startup; Liquibase alone creates and alters it.

    Missing tables stop startup. Incompatible vectors only block embedding
    operations, so stored documents remain browsable until they are migrated.
    """
    _warn_about_unverified_server(settings.rag.DB_URL)
    async with _async_engine.connect() as connection:
        try:
            await require_embedding_schema(connection)
        except EmbeddingSchemaMismatchError as error:
            logger.warning("%s Document browsing remains available.", error)
        await _warn_about_old_pgvector(connection)

    logger.info("Database schema check complete")
