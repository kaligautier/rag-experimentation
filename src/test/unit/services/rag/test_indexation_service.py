"""Regression coverage for repeated uploads of the same document."""

import asyncio
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from app.adapters.llm import litellm_embeddings_service
from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient
from app.adapters.parsing.extractors import get_extractor
from app.config.settings import RagSettings
from app.ports.rag import EmbeddingsServicePort, ObjectStoragePort, TextChunkerPort
from app.services.rag.embedding_space import index_settings, is_stale
from app.services.rag.indexation_service import IndexationService
from app.services.rag.models import (
    Document,
    DocumentStatus,
    IndexationOutcome,
    MediaType,
    ParsedChunk,
    ReindexStatus,
)
from app.utils.error import (
    ConfigurationError,
    DocumentChangedError,
    DocumentLimitError,
    DocumentNotFoundError,
    DocumentNotIndexedError,
    DomainNotFoundError,
    EmbeddingError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    EmptyDocumentError,
    InvalidInputError,
    SourceAlteredError,
    SourceMissingError,
    UnsupportedDocumentError,
)
from test.unit.fakes import fake_unit_of_work

TEXT = "# GR20\nDocument already indexed."
CONTENT = TEXT.encode()
UPLOAD = {"title": "GR20", "mime_type": "text/markdown", "filename": "gr20.md"}


class Indexing:
    """The service, with a double for each of its ports."""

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


async def should_commit_a_new_document_with_its_source():
    indexing = Indexing()

    async def commit():
        # The source is in place, and can still be removed if this fails.
        indexing.storage.put.assert_awaited_once()

    indexing.uow.commit.side_effect = commit

    result = await indexing.service.index_document(CONTENT, **UPLOAD)

    document = result.document
    key = f"{document.id}/{document.content_hash}/gr20.md"
    assert result.outcome is IndexationOutcome.CREATED
    assert (document.status, document.uri) == (DocumentStatus.INDEXED, "file://gr20.md")
    assert not is_stale(indexing.config, document)
    assert (document.leaf_count, document.storage_key) == (1, key)
    indexing.storage.put.assert_awaited_once_with(key, CONTENT)
    indexing.uow.commit.assert_awaited_once()
    document_id, [chunk] = indexing.uow.rag.add_chunks.await_args.args
    assert document_id == chunk.document_id == document.id
    assert (chunk.content, chunk.embedding) == (TEXT, [1.0])


async def should_index_an_image_as_one_chunk_embedded_from_its_file():
    indexing = Indexing()
    image = b"\x89PNG\r\n\x1a\npixels"

    async def embed_media(content, mime_type):
        # The pooled connection is released during the call.
        indexing.uow.rollback.assert_awaited_once()
        return [2.0]

    indexing.embeddings.embed_media.side_effect = embed_media

    result = await indexing.service.index_document(
        image, title="Campsite", filename="camp.PNG"
    )

    assert result.document.mime_type == "image/png"
    assert (result.chunk_count, result.document.leaf_count) == (1, 1)
    indexing.embeddings.embed_media.assert_awaited_once_with(image, "image/png")
    indexing.embeddings.embed_documents.assert_not_awaited()
    _, [chunk] = indexing.uow.rag.add_chunks.await_args.args
    assert (chunk.content, chunk.media_type) == ("Campsite", MediaType.IMAGE)
    assert chunk.embedding == [2.0]


async def should_refuse_a_file_that_is_not_the_image_it_claims_to_be():
    indexing = Indexing()

    with pytest.raises(UnsupportedDocumentError):
        await indexing.service.index_document(CONTENT, "Campsite", filename="camp.png")

    indexing.embeddings.embed_media.assert_not_awaited()
    indexing.storage.put.assert_not_awaited()


@pytest.mark.parametrize("error", [RuntimeError("Lost"), asyncio.CancelledError()])
async def should_remove_the_source_when_the_commit_fails(error):
    indexing = Indexing()
    indexing.uow.commit.side_effect = error

    with pytest.raises(type(error)):
        await indexing.service.index_document(CONTENT, **UPLOAD)

    [key, _] = indexing.storage.put.await_args.args
    indexing.storage.delete.assert_awaited_once_with(key)


async def should_reuse_an_indexed_document_without_reembedding():
    indexing = Indexing()
    document = stored_document(**indexing.up_to_date())
    indexing.uow.rag.get_document_by_hash.return_value = document

    result = await indexing.service.index_document(
        CONTENT, **{**UPLOAD, "title": "New upload title"}
    )

    assert result.document.id == document.id
    assert result.outcome is IndexationOutcome.REUSED
    assert result.chunk_count == 26
    assert result.embedding_time_ms == 0
    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_record_the_domain_of_a_new_document():
    indexing = Indexing()

    result = await indexing.service.index_document(CONTENT, **UPLOAD, domain="gr20")

    assert result.document.domain == "gr20"
    [document] = indexing.uow.rag.create_document.await_args.args
    assert document.domain == "gr20"


async def should_refuse_an_unknown_domain_before_any_work():
    indexing = Indexing()
    indexing.uow.rag.require_domain.side_effect = DomainNotFoundError()

    with pytest.raises(DomainNotFoundError):
        await indexing.service.index_document(CONTENT, **UPLOAD, domain="gr2o")

    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_move_a_known_document_without_embedding_it_again():
    indexing = Indexing()
    document = stored_document(**indexing.up_to_date())
    moved = document.model_copy(update={"domain": "gr20"})
    indexing.uow.rag.get_document_by_hash.return_value = document
    indexing.uow.rag.move_document.return_value = moved

    result = await indexing.service.index_document(CONTENT, **UPLOAD, domain="gr20")

    assert (result.document, result.chunk_count) == (moved, 26)
    assert result.outcome is IndexationOutcome.REUSED
    indexing.uow.rag.move_document.assert_awaited_once_with(document.id, "gr20")
    indexing.uow.commit.assert_awaited_once()
    indexing.embeddings.embed_documents.assert_not_awaited()
    indexing.storage.put.assert_not_awaited()


@pytest.mark.parametrize("domain", ["gr20", None])
async def should_leave_a_document_in_its_domain(domain):
    indexing = Indexing()
    document = stored_document(domain="gr20", **indexing.up_to_date())
    indexing.uow.rag.get_document_by_hash.return_value = document

    result = await indexing.service.index_document(CONTENT, **UPLOAD, domain=domain)

    assert result.document == document
    indexing.uow.rag.move_document.assert_not_awaited()
    indexing.uow.commit.assert_not_awaited()


@pytest.mark.parametrize(("domain", "expected"), [(None, "gr20"), ("hiking", "hiking")])
async def should_keep_the_domain_of_a_rebuilt_document_unless_another_is_named(
    domain, expected
):
    indexing = Indexing()
    indexing.store(with_source(stored_document(domain="gr20")))

    await indexing.service.index_document(CONTENT, **UPLOAD, force=True, domain=domain)

    [updated] = indexing.uow.rag.update_document.await_args.args
    assert updated.domain == expected


async def should_refuse_to_reuse_a_document_that_is_not_indexed():
    indexing = Indexing()
    document = stored_document(status=DocumentStatus.FAILED)
    indexing.uow.rag.get_document_by_hash.return_value = document

    with pytest.raises(DocumentNotIndexedError) as caught:
        await indexing.service.index_document(CONTENT, **UPLOAD)

    assert caught.value.details == {"document_id": str(document.id), "status": "failed"}


@pytest.mark.parametrize(
    "previous",
    [
        {"embedding_model": "previous-model"},
        {"embedding_document_prefix": "passage: "},
        # Indexed before the model was recorded.
        {"embedding_model": None, "embedding_document_prefix": None},
        {"chunk_size": 299},
        {"chunk_overlap": 49},
        {"chunker_version": 0},
        # Indexed before the chunking was recorded.
        {"chunk_size": None, "chunk_overlap": None, "chunker_version": None},
    ],
)
async def should_index_again_when_the_settings_changed(previous):
    indexing = Indexing()
    document = stored_document(**{**indexing.up_to_date(), **previous}, chunk_count=1)
    key = f"{document.id}/{document.content_hash}/gr20.md"
    document.storage_key = key
    indexing.store(document)

    async def embed_documents(texts):
        # The pooled connection is released during the call.
        indexing.uow.rollback.assert_awaited_once()
        return [[1.0] for _ in texts]

    indexing.embeddings.embed_documents.side_effect = embed_documents

    result = await indexing.service.index_document(CONTENT, **UPLOAD)

    assert result.document.id == document.id
    assert result.outcome is IndexationOutcome.REBUILT
    assert not is_stale(indexing.config, result.document)
    indexing.uow.rag.replace_chunks.assert_awaited_once()
    indexing.storage.put.assert_not_awaited()


@pytest.mark.parametrize(
    ("stored", "uploaded", "expected"),
    [
        ("old.md", "", "old.md"),
        ("old.md", "new.md", "new.md"),
        ("", "new.md", "new.md"),
        # The oldest sources have no name.
        ("", "", "source.md"),
        ("", "notes", "source.md"),
    ],
)
async def should_name_a_rebuilt_document_after_the_upload_then_the_source(
    stored, uploaded, expected
):
    indexing = Indexing()
    document = stored_document()
    key = f"{document.id}/{document.content_hash}"
    document.storage_key = f"{key}/{stored}" if stored else key
    indexing.store(document)

    await indexing.service.index_document(
        CONTENT, title="GR20", filename=uploaded, force=True
    )

    indexing.select_extractor.assert_called_once_with("text/markdown", expected)


async def should_reject_oversized_content_before_database_or_embeddings():
    indexing = Indexing(MAX_UPLOAD_BYTES=8)

    with pytest.raises(ValueError, match="maximum upload size"):
        await indexing.service.index_document(b"123456789", **UPLOAD)

    indexing.uow.require_embedding_schema.assert_not_awaited()
    indexing.uow.rag.get_document_by_hash.assert_not_awaited()
    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_reject_too_many_chunks_before_embeddings():
    indexing = Indexing(MAX_CHUNKS_PER_DOC=1)
    indexing.chunker.split.side_effect = DocumentLimitError()

    with pytest.raises(DocumentLimitError):
        await indexing.service.index_document(CONTENT, **UPLOAD)

    indexing.chunker.split.assert_awaited_once_with(TEXT, max_chunks=1)
    indexing.embeddings.embed_documents.assert_not_awaited()
    indexing.uow.rag.create_document.assert_not_awaited()


@pytest.mark.parametrize("field", ["title", "uri"])
async def should_reject_a_text_that_cannot_be_stored_before_embeddings(field):
    indexing = Indexing()

    with pytest.raises(InvalidInputError):
        await indexing.service.index_document(CONTENT, **{**UPLOAD, field: "a\0b"})

    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_reuse_the_document_that_another_upload_stored_meanwhile():
    indexing = Indexing()
    stored = stored_document(**indexing.up_to_date())
    indexing.uow.rag.get_document_by_hash.side_effect = [None, stored]
    indexing.uow.rag.create_document.return_value = False

    result = await indexing.service.index_document(CONTENT, **UPLOAD)

    assert (result.document, result.chunk_count) == (stored, 26)
    assert result.outcome is IndexationOutcome.REUSED
    indexing.uow.rag.add_chunks.assert_not_awaited()
    indexing.uow.commit.assert_not_awaited()
    indexing.storage.put.assert_not_awaited()


async def should_move_the_document_that_another_upload_stored_meanwhile():
    indexing = Indexing()
    stored = stored_document(domain="other", **indexing.up_to_date())
    indexing.uow.rag.get_document_by_hash.side_effect = [None, stored]
    indexing.uow.rag.create_document.return_value = False
    indexing.uow.rag.move_document.return_value = stored

    await indexing.service.index_document(CONTENT, **UPLOAD, domain="gr20")

    indexing.uow.rag.move_document.assert_awaited_once_with(stored.id, "gr20")
    indexing.uow.commit.assert_awaited_once()


async def should_ask_for_a_new_upload_when_the_other_document_is_gone():
    indexing = Indexing()
    indexing.uow.rag.create_document.return_value = False

    with pytest.raises(DocumentNotFoundError, match="send it again"):
        await indexing.service.index_document(CONTENT, **UPLOAD)


async def should_reject_a_document_without_text():
    indexing = Indexing(sections=[])

    with pytest.raises(EmptyDocumentError):
        await indexing.service.index_document(CONTENT, **UPLOAD)

    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_delete_the_document_then_its_source():
    indexing = Indexing()
    document = stored_document()
    key = f"{document.id}/{document.content_hash}/gr20.md"
    document.storage_key = key
    indexing.store(document)

    await indexing.service.delete_document(document.id)

    indexing.uow.rag.get_document_header.assert_awaited_once_with(
        document.id, lock=True
    )
    indexing.uow.rag.delete_document.assert_awaited_once_with(document.id)
    indexing.storage.delete.assert_awaited_once_with(key)
    indexing.uow.commit.assert_awaited_once()


def with_source(document: Document, filename: str = "gr20.md") -> Document:
    document.storage_key = f"{document.id}/{document.content_hash}/{filename}"
    return document


def should_never_find_a_media_file_stale_because_of_the_chunking():
    indexing = Indexing(CHUNK_SIZE=100)
    image = with_source(
        stored_document(**Indexing().up_to_date(is_media=True)), "camp.png"
    )

    assert not is_stale(indexing.config, image)


async def should_give_a_document_without_source_key_the_uploaded_original():
    indexing = Indexing()
    document = stored_document()
    indexing.store(document, content=None)

    result = await indexing.service.index_document(CONTENT, **UPLOAD, force=True)

    key = f"{document.id}/{document.content_hash}/gr20.md"
    assert result.document.storage_key == key
    indexing.storage.put.assert_awaited_once_with(key, CONTENT)


async def should_replace_by_the_same_content_without_embedding():
    indexing = Indexing()
    indexing.store(with_source(stored_document(**indexing.up_to_date())))

    result = await indexing.service.replace_document(
        indexing.uow.rag.get_document_header.return_value.id,
        CONTENT,
        filename="gr20.md",
        title="Renamed",
    )

    assert result.document.title == "Renamed"
    assert result.outcome is IndexationOutcome.REUSED
    indexing.embeddings.embed_documents.assert_not_awaited()
    indexing.uow.rag.replace_chunks.assert_not_awaited()
    indexing.uow.commit.assert_awaited_once()


@pytest.mark.parametrize("title", ["", "Renamed"])
@pytest.mark.parametrize("stored", [None, b"# Edited"])
async def should_put_the_original_back_when_the_same_content_is_sent(stored, title):
    indexing = Indexing()
    document = with_source(stored_document(**indexing.up_to_date()))
    indexing.store(document, stored)

    async def commit():
        # The source is in place, and can still be restored if this fails.
        indexing.storage.put.assert_awaited_once_with(document.storage_key, CONTENT)

    indexing.uow.commit.side_effect = commit

    result = await indexing.service.replace_document(
        document.id, CONTENT, filename="gr20.md", title=title
    )

    assert result.document.title == (title or "GR20")
    assert result.outcome is IndexationOutcome.REUSED
    indexing.uow.rag.get_document_header.assert_awaited_with(document.id, lock=True)
    indexing.uow.commit.assert_awaited_once()
    indexing.embeddings.embed_documents.assert_not_awaited()


async def should_not_rewrite_an_intact_original_when_the_same_content_is_sent():
    indexing = Indexing()
    document = with_source(stored_document(**indexing.up_to_date()))
    indexing.store(document)

    await indexing.service.replace_document(document.id, CONTENT, filename="gr20.md")

    indexing.storage.get.assert_awaited_once_with(
        document.storage_key, max_bytes=indexing.config.MAX_UPLOAD_BYTES
    )
    indexing.storage.put.assert_not_awaited()
    indexing.storage.delete.assert_not_awaited()


async def should_undo_the_repair_of_the_original_when_the_commit_fails():
    indexing = Indexing()
    document = with_source(stored_document(**indexing.up_to_date()))
    indexing.store(document, content=None)
    indexing.uow.commit.side_effect = RuntimeError("Lost")

    with pytest.raises(RuntimeError, match="Lost"):
        await indexing.service.replace_document(
            document.id, CONTENT, filename="gr20.md"
        )

    indexing.storage.delete.assert_awaited_once_with(document.storage_key)


async def should_store_the_original_of_a_document_without_source_key():
    indexing = Indexing()
    document = stored_document(**indexing.up_to_date())
    indexing.store(document, content=None)

    result = await indexing.service.replace_document(
        document.id, CONTENT, filename="gr20.md"
    )

    key = f"{document.id}/{document.content_hash}/gr20.md"
    assert result.document.storage_key == key
    indexing.storage.put.assert_awaited_once_with(key, CONTENT)


async def should_rewrite_the_chunk_of_a_renamed_image():
    indexing = Indexing()
    image = b"\x89PNG\r\n\x1a\npixels"
    document = with_source(
        stored_document(
            content_hash=hashlib.sha256(image).hexdigest(),
            **indexing.up_to_date(is_media=True),
        ),
        "camp.png",
    )
    indexing.store(document, image)

    await indexing.service.replace_document(
        document.id, image, title="Renamed", filename="camp.png"
    )

    _, [chunk] = indexing.uow.rag.replace_chunks.await_args.args
    assert chunk.content == "Renamed"


async def should_not_undo_a_move_with_a_rebuild():
    indexing = Indexing()
    document = with_source(stored_document())
    indexing.store(document)
    indexing.uow.rag.get_document_header.side_effect = [
        document,
        document.model_copy(update={"domain": "gr20"}),
    ]

    result = await indexing.service.reindex_document(document.id)

    assert result.document.domain == "gr20"
    [updated] = indexing.uow.rag.update_document.await_args.args
    assert updated.domain == "gr20"


async def should_not_undo_a_renaming_with_a_rebuild():
    indexing = Indexing()
    document = with_source(stored_document())
    indexing.store(document)
    indexing.uow.rag.get_document_header.side_effect = [
        document,
        document.model_copy(update={"title": "Renamed meanwhile"}),
    ]

    with pytest.raises(DocumentChangedError):
        await indexing.service.reindex_document(document.id)

    indexing.uow.commit.assert_not_awaited()


@pytest.mark.parametrize(
    ("content", "error"),
    [(None, SourceMissingError), (b"# Edited", SourceAlteredError)],
)
async def should_keep_the_index_when_the_original_is_missing_or_altered(content, error):
    indexing = Indexing()
    document = with_source(stored_document())
    indexing.store(document, content)

    with pytest.raises(error) as caught:
        await indexing.service.reindex_document(document.id)

    assert caught.value.details == {"document_id": str(document.id)}
    indexing.embeddings.embed_documents.assert_not_awaited()
    indexing.uow.rag.replace_chunks.assert_not_awaited()


async def should_stop_reindexing_when_the_embedding_service_is_unavailable():
    indexing = Indexing()
    document = with_source(stored_document())
    indexing.store(document)
    indexing.embeddings.embed_documents.side_effect = [
        [[1.0]],
        EmbeddingUnavailableError(),
        [[1.0]],
    ]
    indexing.uow.rag.list_document_ids.return_value = [document.id] * 3

    with pytest.raises(EmbeddingUnavailableError):
        await indexing.service.reindex_stale_documents()

    # The first one stays done; the third one is not tried.
    indexing.uow.commit.assert_awaited_once()
    assert indexing.embeddings.embed_documents.await_count == 2


async def should_go_on_after_a_document_that_cannot_be_reindexed():
    indexing = Indexing()
    failing, current = (
        with_source(stored_document()),
        with_source(stored_document(**indexing.up_to_date())),
    )
    indexing.uow.rag.list_document_ids.return_value = [failing.id, current.id]
    indexing.uow.rag.get_document_header.side_effect = [failing, current]

    outcomes = await indexing.service.reindex_stale_documents()

    assert [(o.document_id, o.status, o.error_code) for o in outcomes] == [
        (failing.id, ReindexStatus.FAILED, "SOURCE_MISSING"),
        (current.id, ReindexStatus.UP_TO_DATE, None),
    ]


@pytest.mark.parametrize(
    "error", [EmbeddingError, EmbeddingTimeoutError, ConfigurationError]
)
async def should_stop_reindexing_when_the_service_refuses_any_text(error):
    indexing = Indexing()
    document = with_source(stored_document())
    indexing.store(document)
    indexing.embeddings.embed_documents.side_effect = error
    indexing.uow.rag.list_document_ids.return_value = [document.id] * 2

    with pytest.raises(error):
        await indexing.service.reindex_stale_documents()

    # The document, then the short text; the second document is not tried.
    assert indexing.embeddings.embed_documents.await_count == 2
    indexing.embeddings.embed_documents.assert_awaited_with(["reindex"])


@pytest.mark.parametrize(
    "error", [EmbeddingError, EmbeddingTimeoutError, ConfigurationError]
)
async def should_go_on_when_the_service_refuses_only_one_document(error):
    indexing = Indexing()
    document = with_source(stored_document())
    indexing.store(document)
    indexing.embeddings.embed_documents.side_effect = [error(), [[1.0]], [[1.0]]]
    indexing.uow.rag.list_document_ids.return_value = [document.id] * 2

    outcomes = await indexing.service.reindex_stale_documents()

    assert [o.status for o in outcomes] == [
        ReindexStatus.FAILED,
        ReindexStatus.REINDEXED,
    ]
    assert outcomes[0].error_code == error.error_code.name


async def should_wait_for_an_overloaded_proxy_before_giving_up_on_reindexing(
    monkeypatch,
):
    # The check for cut texts, the first document, the short text twice, the second one.
    statuses = [200, 500, 429, 200, 200]
    waits = []

    def answer(request):
        inputs = json.loads(request.content)["input"]
        data = [
            {"index": i, "embedding": [float(i == j) for j in range(768)]}
            for i in range(len(inputs))
        ]
        return httpx.Response(statuses.pop(0), json={"data": data})

    async def sleep(seconds):
        waits.append(seconds)

    proxy = httpx.AsyncClient(
        base_url="http://proxy.test", transport=httpx.MockTransport(answer)
    )
    monkeypatch.setattr(
        litellm_embeddings_service.httpx, "AsyncClient", lambda **_: proxy
    )
    monkeypatch.setattr(
        litellm_embeddings_service, "asyncio", SimpleNamespace(sleep=sleep)
    )
    indexing = Indexing()
    embeddings = LiteLLMEmbeddingsClient(
        "http://proxy.test", None, RagSettings(EMBEDDING_BATCH_SIZE=5)
    )
    indexing.embeddings.embed_documents.side_effect = embeddings.embed_documents
    document = with_source(stored_document())
    indexing.store(document)
    indexing.uow.rag.list_document_ids.return_value = [document.id] * 2

    outcomes = await indexing.service.reindex_stale_documents()

    assert [(o.status, o.error_code) for o in outcomes] == [
        (ReindexStatus.FAILED, "EMBEDDING_ERROR"),
        (ReindexStatus.REINDEXED, None),
    ]
    assert waits == [2.0]
    assert statuses == []


async def should_name_the_stored_original_that_exceeds_the_limit():
    indexing = Indexing()
    document = with_source(stored_document())
    indexing.store(document)
    indexing.storage.get.side_effect = DocumentLimitError

    with pytest.raises(DocumentLimitError, match="stored original") as caught:
        await indexing.service.reindex_document(document.id)

    assert caught.value.details["document_id"] == str(document.id)
