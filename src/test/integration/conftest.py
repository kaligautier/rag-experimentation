import os
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.adapters.persistence.rag_repository import RagRepository
from app.services.rag.models import Chunk, ChunkMetadata, Document, DocumentStatus
from test.integration.support import orm_schema, vector


@pytest.fixture
async def repository():
    database_url = os.getenv("RAG_TEST_DB_URL")
    if not database_url:
        pytest.skip("Set RAG_TEST_DB_URL to run PostgreSQL/pgvector integration tests")

    async with (
        orm_schema(database_url) as engine,
        async_sessionmaker(engine, expire_on_commit=False)() as session,
    ):
        yield RagRepository(session)


@pytest.fixture
async def searchable_chunks(repository):
    samples = [
        ("aligned", vector(20.0, 0.0), DocumentStatus.INDEXED),
        ("close", vector(12.0, 5.0), DocumentStatus.INDEXED),
        ("near_l2", vector(2.0, 2.0), DocumentStatus.INDEXED),
        ("distant", vector(3.0, 4.0), DocumentStatus.INDEXED),
        ("orthogonal", vector(0.0, 3.0), DocumentStatus.INDEXED),
        ("opposite", vector(-4.0, 0.0), DocumentStatus.INDEXED),
        ("pending", vector(2.0, 0.0), DocumentStatus.PENDING),
        ("failed", vector(2.0, 0.0), DocumentStatus.FAILED),
    ]
    chunks = {}
    for name, embedding, status in samples:
        document = Document(
            title=f"Document {name}",
            uri=f"file:///{name}.txt",
            mime_type="text/plain",
            content_hash=uuid4().hex,
            status=status,
            chunk_count=1,
        )
        await repository.create_document(document)
        chunk = Chunk(
            document_id=document.id,
            content=f"Content for {name}",
            embedding=embedding,
            chunk_index=2,
            metadata=ChunkMetadata(header_path="/Policies/", section_title=name),
        )
        await repository.add_chunks(document.id, [chunk])
        chunks[name] = chunk

    await repository.session.commit()
    repository.session.expunge_all()
    return chunks
