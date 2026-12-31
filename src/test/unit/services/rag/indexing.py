"""The indexing services on doubles, and the document that their tests start from."""

import hashlib
from unittest.mock import AsyncMock, Mock

from app.adapters.parsing.extractors import get_extractor
from app.config.settings import RagSettings
from app.ports.rag import EmbeddingsServicePort, ObjectStoragePort, TextChunkerPort
from app.services.rag.embedding_space import index_settings
from app.services.rag.indexation_service import IndexationService
from app.services.rag.models import Document, DocumentStatus, ParsedChunk
from app.services.rag.reindexation_service import ReindexationService
from test.unit.fakes import fake_unit_of_work

TEXT = "# GR20\nDocument already indexed."
CONTENT = TEXT.encode()
UPLOAD = {"title": "GR20", "mime_type": "text/markdown", "filename": "gr20.md"}


class Indexing:
    """The two services that index, with a double for each of their ports."""

    def __init__(self, sections=(TEXT,), **config):
        self.uow = fake_unit_of_work()
        self.embeddings = AsyncMock(spec=EmbeddingsServicePort)
        self.embeddings.embed_documents.side_effect = lambda texts: [
            [1.0] for _ in texts
        ]
        self.embeddings.embed_media.return_value = [2.0]
        self.storage = AsyncMock(spec=ObjectStoragePort)
        self.storage.get.side_effect = FileNotFoundError
        self.chunker = AsyncMock(spec=TextChunkerPort)
        self.chunker.split.return_value = [ParsedChunk(content=s) for s in sections]
        self.select_extractor = Mock(side_effect=get_extractor)
        self.config = RagSettings(**config)
        self.service = IndexationService(
            uow=self.uow,
            embeddings=self.embeddings,
            storage=self.storage,
            select_extractor=self.select_extractor,
            chunker=self.chunker,
            config=self.config,
        )
        self.reindexation = ReindexationService(
            indexation=self.service,
            uow=self.uow,
            embeddings=self.embeddings,
            storage=self.storage,
            config=self.config,
        )

    def store(self, document: Document, content: bytes | None = CONTENT) -> None:
        """Put one document in the database, and its original in the storage."""
        self.uow.rag.get_document_by_hash.return_value = document
        self.uow.rag.get_document_header.return_value = document
        if content is not None:
            self.storage.get.side_effect = None
            self.storage.get.return_value = content

    def up_to_date(self, *, is_media: bool = False) -> dict:
        return index_settings(self.config, is_media=is_media)


def stored_document(**fields) -> Document:
    return Document(
        **{
            "title": "GR20",
            "uri": "gr20.md",
            "mime_type": "text/markdown",
            "content_hash": hashlib.sha256(CONTENT).hexdigest(),
            "status": DocumentStatus.INDEXED,
            "chunk_count": 26,
            **fields,
        }
    )


def with_source(document: Document, filename: str = "gr20.md") -> Document:
    document.storage_key = f"{document.id}/{document.content_hash}/{filename}"
    return document
