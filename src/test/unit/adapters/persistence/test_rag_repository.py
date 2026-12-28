"""Repository guards that must hold before any SQL reaches PostgreSQL."""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from sqlalchemy.dialects import postgresql

from app.adapters.persistence.rag_repository import RagRepository
from app.services.rag.models import Chunk, Document, SearchParameters
from app.utils.error import ConfigurationError, DocumentNotFoundError


async def should_classify_inconsistent_embedding_dimensions_as_server_error():
    session = AsyncMock()
    with pytest.raises(ConfigurationError) as caught:
        await RagRepository(session).search(
            SearchParameters(query="query", embedding_dimensions=768), [1.0] * 128
        )
    assert caught.value.status_code == 500
    session.execute.assert_not_awaited()


@pytest.mark.parametrize("method", ["add_chunks", "replace_chunks"])
async def should_refuse_chunks_built_for_another_document(method):
    session = AsyncMock()
    session.add_all = MagicMock()
    document_id = uuid4()
    chunks = [
        Chunk(document_id=document_id, content="Own section.", chunk_index=0),
        Chunk(document_id=uuid4(), content="Foreign section.", chunk_index=1),
    ]

    with pytest.raises(ValueError, match="reference documents"):
        await getattr(RagRepository(session), method)(document_id, chunks)

    session.execute.assert_not_awaited()
    session.add_all.assert_not_called()


@pytest.mark.parametrize(
    "method", ["update_document", "move_document", "delete_document"]
)
async def should_report_missing_documents_before_writing(method):
    session = AsyncMock()
    session.get.return_value = None
    document = Document(
        title="Missing", uri="missing.md", mime_type="text/markdown", content_hash="0"
    )
    arguments = {
        "update_document": [document],
        "move_document": [document.id, "gr20"],
        "delete_document": [document.id],
    }

    with pytest.raises(DocumentNotFoundError):
        await getattr(RagRepository(session), method)(*arguments[method])

    # The lock makes two forced uploads replace the chunks one after the other.
    assert session.get.await_args.kwargs["with_for_update"] is True
    session.flush.assert_not_awaited()
    session.delete.assert_not_awaited()


@pytest.mark.parametrize("stored", [True, False])
async def should_say_whether_the_content_was_new(stored):
    session = AsyncMock()
    document = Document(
        title="Guide", uri="guide.md", mime_type="text/markdown", content_hash="0"
    )
    session.scalar.return_value = document.id if stored else None

    assert await RagRepository(session).create_document(document) is stored

    [statement] = session.scalar.await_args.args
    assert "ON CONFLICT (content_hash) DO NOTHING" in sql(statement)


@pytest.mark.parametrize(("dimensions", "shortened"), [(768, False), (128, True)])
async def should_only_cut_the_stored_vectors_for_a_shorter_search(
    dimensions, shortened
):
    session = AsyncMock()
    session.execute.return_value = MagicMock(all=lambda: [])

    await RagRepository(session).search(
        SearchParameters(query="query", embedding_dimensions=dimensions),
        [1.0] * dimensions,
    )

    [statement] = session.execute.await_args.args
    assert ("subvector" in sql(statement)) is shortened


def sql(statement) -> str:
    return str(statement.compile(dialect=postgresql.dialect()))
