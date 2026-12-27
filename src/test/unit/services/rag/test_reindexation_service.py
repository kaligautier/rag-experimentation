"""Rebuilding the stored documents: what is kept, what is reported, when it stops."""

import json
from types import SimpleNamespace

import httpx
import pytest

from app.adapters.llm import litellm_embeddings_service
from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient
from app.config.settings import RagSettings
from app.services.rag.models import ReindexStatus
from app.utils.error import (
    ConfigurationError,
    DocumentChangedError,
    DocumentLimitError,
    EmbeddingError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    SourceAlteredError,
    SourceMissingError,
)
from test.unit.services.rag.indexing import Indexing, stored_document, with_source


async def should_not_undo_a_move_with_a_rebuild():
    indexing = Indexing()
    document = with_source(stored_document())
    indexing.store(document)
    indexing.uow.rag.get_document_header.side_effect = [
        document,
        document.model_copy(update={"domain": "gr20"}),
    ]

    result = await indexing.reindexation.reindex_document(document.id)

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
        await indexing.reindexation.reindex_document(document.id)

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
        await indexing.reindexation.reindex_document(document.id)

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
        await indexing.reindexation.reindex_stale_documents()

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

    outcomes = await indexing.reindexation.reindex_stale_documents()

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
        await indexing.reindexation.reindex_stale_documents()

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

    outcomes = await indexing.reindexation.reindex_stale_documents()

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

    outcomes = await indexing.reindexation.reindex_stale_documents()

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
        await indexing.reindexation.reindex_document(document.id)

    assert caught.value.details["document_id"] == str(document.id)
