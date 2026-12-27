import asyncio
import json
from datetime import datetime
from hashlib import sha256
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from google.adk.tools import ToolContext
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app import dependencies
from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient
from app.adapters.persistence import database
from app.adapters.persistence.rag_repository import RagRepository
from app.adapters.storage.object_storage import LocalFileStorageAdapter
from app.application import register_error_handlers
from app.components.tools.custom.create_domain import create_domain as create_tool
from app.components.tools.custom.index_document import index_document as index_tool
from app.components.tools.custom.list_documents import list_documents as list_tool
from app.components.tools.custom.list_domains import list_domains as domains_tool
from app.components.tools.custom.search_documents import search_documents as search_tool
from app.config.settings import settings
from app.routes import admin, rag
from app.services.rag.models import Chunk, ChunkMetadata, Document, DocumentStatus
from app.utils.error import DocumentLimitError, DocumentNotFoundError
from test.integration.support import vector


@pytest.fixture
def rag_runtime(repository, monkeypatch):
    """Keep real DB sessions while replacing model and filesystem boundaries."""
    engine = repository.session.bind
    assert engine is not None
    stats = {"active": 0, "checkouts": 0, "checkins": 0}
    embedded_queries = []

    def checkout(connection, record, proxy):
        stats["active"] += 1
        stats["checkouts"] += 1

    def checkin(connection, record):
        stats["active"] -= 1
        stats["checkins"] += 1

    async def embed_query(self, query, dimensions=None):
        embedded_queries.append((query, dimensions))
        return vector(2.0, 0.0)[:dimensions]

    async def embed_documents(self, texts):
        return [vector(2.0, 0.0) for _ in texts]

    async def embed_media(self, content, mime_type):
        return vector(3.0, 4.0)

    class MemoryStorage:
        def __init__(self):
            self.objects = {}

        async def put(self, key, content):
            self.objects[key] = content
            return f"memory://{key}"

        async def get(self, key, *, max_bytes=None):
            if key not in self.objects:
                raise FileNotFoundError(key)
            content = self.objects[key]
            if max_bytes is not None and len(content) > max_bytes:
                raise DocumentLimitError()
            return content

        async def delete(self, key):
            if key not in self.objects:
                raise FileNotFoundError(key)
            del self.objects[key]

    storage = MemoryStorage()
    monkeypatch.setattr(
        database,
        "_async_session_factory",
        async_sessionmaker(engine, expire_on_commit=False),
    )
    monkeypatch.setattr(LiteLLMEmbeddingsClient, "embed_query", embed_query)
    monkeypatch.setattr(LiteLLMEmbeddingsClient, "embed_documents", embed_documents)
    monkeypatch.setattr(LiteLLMEmbeddingsClient, "embed_media", embed_media)
    monkeypatch.setattr(dependencies, "get_storage", lambda: storage)
    event.listen(engine.sync_engine, "checkout", checkout)
    event.listen(engine.sync_engine, "checkin", checkin)
    try:
        yield stats, embedded_queries, storage
    finally:
        event.remove(engine.sync_engine, "checkout", checkout)
        event.remove(engine.sync_engine, "checkin", checkin)


@pytest.fixture
async def rag_client(rag_runtime):
    app = FastAPI()
    app.include_router(rag.router)
    app.include_router(admin.router)
    register_error_handlers(app)
    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://rag.test",
    ) as client:
        yield client


@pytest.fixture
def as_admin(monkeypatch):
    """The header that opens the admin routes."""
    monkeypatch.setattr(settings, "ADMIN_API_TOKEN", SecretStr("admin-token"))
    return {"headers": {"X-Admin-Token": "admin-token"}}


@pytest.fixture
def mock_session():
    """What a tool sees of an ADK session opened with this state."""
    return lambda **state: MagicMock(spec=ToolContext, state=state)


async def upload_and_search(client):
    upload = await client.post(
        "/rag/index",
        data={"title": "Model change"},
        files={"file": ("test.md", b"# Test\nBody", "text/markdown")},
    )
    return upload, await client.post("/rag/search", json={"query": "Body"})


async def should_hold_no_connection_while_embedding(
    rag_runtime, rag_client, monkeypatch
):
    stats, _, _ = rag_runtime
    active_while_embedding = []

    async def embed_query(self, query, dimensions=None):
        active_while_embedding.append(stats["active"])
        return vector(2.0, 0.0)[:dimensions]

    async def embed_documents(self, texts):
        active_while_embedding.append(stats["active"])
        return [vector(2.0, 0.0) for _ in texts]

    monkeypatch.setattr(LiteLLMEmbeddingsClient, "embed_query", embed_query)
    monkeypatch.setattr(LiteLLMEmbeddingsClient, "embed_documents", embed_documents)

    responses = await upload_and_search(rag_client)

    assert [response.status_code for response in responses] == [200, 200]
    assert active_while_embedding == [0, 0]


async def should_repair_by_upload_a_search_blocked_by_a_model_change(
    rag_client, monkeypatch
):
    await upload_and_search(rag_client)
    monkeypatch.setattr(settings.rag, "EMBEDDING_MODEL", "next-model")

    blocked = await rag_client.post("/rag/search", json={"query": "Body"})
    upload, search = await upload_and_search(rag_client)

    assert blocked.status_code == 503
    assert blocked.json()["details"]["expected"] == "next-model"
    assert upload.json()["created"] is False
    assert search.status_code == 200


async def should_replace_a_document_so_that_only_its_new_content_is_found(rag_client):
    [upload, _] = await upload_and_search(rag_client)
    document_id = upload.json()["document_id"]

    replaced = await rag_client.put(
        f"/rag/documents/{document_id}",
        files={"file": ("test.md", b"# Test\nCorrected", "text/markdown")},
    )
    search = await rag_client.post("/rag/search", json={"query": "Body"})

    assert replaced.status_code == 200
    assert replaced.json()["document_id"] == document_id
    assert (replaced.json()["created"], replaced.json()["title"]) == (
        False,
        "Model change",
    )
    assert [hit["content"] for hit in search.json()["results"]] == ["# Test\nCorrected"]


async def should_refuse_a_replacement_that_cannot_be_applied(rag_client):
    [upload, _] = await upload_and_search(rag_client)
    other = await rag_client.post(
        "/rag/index",
        data={"title": "Other"},
        files={"file": ("other.md", b"# Other\nBody", "text/markdown")},
    )
    path = f"/rag/documents/{upload.json()['document_id']}"

    answers = [
        await rag_client.put(target, files={"file": (name, content, "text/markdown")})
        for target, name, content in (
            (f"/rag/documents/{uuid4()}", "test.md", b"# New\nBody"),
            (path, "other.md", b"# Other\nBody"),
            (path, "test.pdf", b"%PDF"),
        )
    ]

    assert [(a.status_code, a.json()["error_code"]) for a in answers] == [
        (404, "DOCUMENT_NOT_FOUND"),
        (409, "DUPLICATE_DOCUMENT"),
        (400, "UNSUPPORTED_DOCUMENT"),
    ]
    assert answers[1].json()["details"] == {"document_id": other.json()["document_id"]}


async def should_search_stale_chunks_and_reindex_them_over_http(
    rag_runtime, rag_client, monkeypatch
):
    _, _, storage = rag_runtime
    [upload, _] = await upload_and_search(rag_client)
    document_id = upload.json()["document_id"]
    monkeypatch.setattr(settings.rag, "CHUNK_SIZE", 200)

    search = await rag_client.post("/rag/search", json={"query": "Body"})
    reindexed = await rag_client.post("/rag/reindex")
    again = await rag_client.post("/rag/reindex")
    one = await rag_client.post(f"/rag/documents/{document_id}/reindex")
    storage.objects.clear()
    missing = await rag_client.post(f"/rag/documents/{document_id}/reindex")

    assert (search.status_code, search.json()["result_count"]) == (200, 1)
    assert [
        [(d["document_id"], d["status"]) for d in answer.json()["documents"]]
        for answer in (reindexed, again)
    ] == [[(document_id, "reindexed")], [(document_id, "up_to_date")]]
    assert one.json()["document_id"] == document_id
    assert (missing.status_code, missing.json()["error_code"]) == (
        409,
        "SOURCE_MISSING",
    )


async def should_index_an_image_and_a_voice_note_and_search_each_medium(
    repository, rag_runtime, rag_client
):
    _, _, storage = rag_runtime
    files = {
        "text": ("advice.md", b"# Water\nCarry three litres."),
        "image": ("camp.PNG", b"\x89PNG\r\n\x1a\npixels"),
        "audio": ("advice.wav", b"RIFF\x00\x00\x00\x00WAVEsound"),
    }

    uploads = {
        media_type: await rag_client.post(
            "/rag/index", data={"title": f"My {media_type}"}, files={"file": file}
        )
        for media_type, file in files.items()
    }

    assert {upload.status_code for upload in uploads.values()} == {200}
    assert {upload.json()["chunk_count"] for upload in uploads.values()} == {1}
    assert list(storage.objects.values()) == [content for _, content in files.values()]
    for media_type, title in (("image", "My image"), ("audio", "My audio")):
        search = await rag_client.post(
            "/rag/search", json={"query": "water", "media_type": media_type}
        )
        [hit] = search.json()["results"]
        assert (hit["media_type"], hit["content"]) == (media_type, title)
        assert hit["document_id"] == uploads[media_type].json()["document_id"]
        stored = await repository.get_document(UUID(hit["document_id"]))
        assert (
            stored.mime_type == {"image": "image/png", "audio": "audio/wav"}[media_type]
        )
    every = await rag_client.post("/rag/search", json={"query": "water"})
    assert [hit["media_type"] for hit in every.json()["results"]][0] == "text"
    assert every.json()["result_count"] == 3
    # The agent cannot see or hear a file: it only receives texts.
    agent = await search_tool("water")
    assert [hit["document"] for hit in agent["results"]] == ["My text"]


async def should_keep_two_domains_apart_over_http_and_in_the_agent(
    rag_client, mock_session, as_admin
):
    for name in ("GR20", "python-ia"):
        created = await rag_client.post(
            "/rag/admin/domains", json={"name": name}, **as_admin
        )
        assert created.status_code == 201, created.text

    async def upload(name, domain=None):
        response = await rag_client.post(
            "/rag/index",
            data={"title": name} | ({"domain": domain} if domain is not None else {}),
            files={"file": (f"{name}.md", f"# {name}\nText.", "text/markdown")},
        )
        assert response.status_code == 200, response.text
        return response.json()

    async def search(**filters):
        response = await rag_client.post(
            "/rag/search", json={"query": "text", **filters}
        )
        return sorted(hit["document_title"] for hit in response.json()["results"])

    # A form that leaves the field empty names no domain.
    unnamed = await upload("trail", "")
    await upload("prompting", "Python-IA")

    assert unnamed["domain"] is None
    assert await search() == ["prompting", "trail"]
    assert await search(domain="python-ia") == ["prompting"]
    assert await search(domain="gr20") == []

    moved = await upload("trail", "gr20")
    kept = await upload("trail")

    assert (moved["domain"], kept["domain"]) == ("gr20", "gr20")
    assert (moved["created"], moved["embedding_time_ms"]) == (False, 0)
    assert moved["document_id"] == unnamed["document_id"]
    assert await search(domain="gr20") == ["trail"]
    corrected = await rag_client.put(
        f"/rag/documents/{unnamed['document_id']}",
        files={"file": ("trail.md", b"# Trail\nCorrected text.", "text/markdown")},
    )
    assert corrected.json()["domain"] == "gr20"
    listing = (await rag_client.get("/rag/documents?domain=GR20")).json()
    assert (listing["total"], listing["documents"][0]["domain"]) == (1, "gr20")

    session = mock_session(domain="gr20")
    found = await search_tool("text", tool_context=session)
    assert [hit["document"] for hit in found["results"]] == ["trail"]
    of_trails = [{"domain": "gr20", "documents": ["trail"]}]
    of_python = [{"domain": "python-ia", "documents": ["prompting"]}]
    assert (await list_tool(tool_context=session))["domains"] == of_trails
    assert (await list_tool("python-ia"))["domains"] == of_python
    assert (await list_tool())["domains"] == of_python + of_trails
    assert (await list_tool("gr2o"))["error_code"] == "DOMAIN_NOT_FOUND"


async def should_manage_the_domains_over_http(rag_client, as_admin):
    async def domains():
        listing = (await rag_client.get("/rag/domains")).json()["domains"]
        return [(d["name"], d["document_count"], d["chunk_count"]) for d in listing]

    assert await domains() == []
    created = await rag_client.post(
        "/rag/admin/domains", json={"name": " GR20 "}, **as_admin
    )
    again = await rag_client.post(
        "/rag/admin/domains", json={"name": "gr20"}, **as_admin
    )
    upload = await rag_client.post(
        "/rag/index",
        data={"title": "Trail", "domain": "gr20"},
        files={"file": ("trail.md", b"# Trail\nText.", "text/markdown")},
    )

    assert (created.status_code, created.json()["domain"]["name"]) == (201, "gr20")
    assert (again.status_code, again.json()["error_code"]) == (409, "DUPLICATE_DOMAIN")
    assert await domains() == [("gr20", 1, 1)]

    described = await rag_client.patch(
        "/rag/admin/domains/GR20", json={"keywords": "randonnée, Corse"}, **as_admin
    )
    [listed] = (await rag_client.get("/rag/domains")).json()["domains"]
    assert described.json()["domain"] == listed
    assert (listed["keywords"], listed["document_count"]) == ("randonnée, Corse", 1)

    refused = await rag_client.delete("/rag/admin/domains/gr20", **as_admin)
    assert refused.status_code == 409
    assert refused.json() == {
        "error_code": "DOMAIN_NOT_EMPTY",
        "message": "This domain still has documents; delete them or move them first",
        "details": {"domain": "gr20", "document_count": 1, "chunk_count": 1},
    }

    await rag_client.delete(f"/rag/documents/{upload.json()['document_id']}")
    deleted = await rag_client.delete("/rag/admin/domains/GR20", **as_admin)
    missing = await rag_client.delete("/rag/admin/domains/gr20", **as_admin)

    assert (deleted.status_code, await domains()) == (200, [])
    assert (missing.status_code, missing.json()["error_code"]) == (
        404,
        "DOMAIN_NOT_FOUND",
    )


async def should_index_in_a_domain_that_the_agent_created(rag_client, mock_session):
    session = mock_session(domain="eval")
    unknown = await index_tool("adr.md", "# ADR\nText.", tool_context=session)

    created = await create_tool("eval", session)
    indexed = await index_tool("adr.md", "# ADR\nText.", tool_context=session)

    assert unknown["error_code"] == "DOMAIN_NOT_FOUND"
    assert (created["status"], indexed["status"]) == ("success", "success")
    assert (await domains_tool())["domains"] == [{"name": "eval", "document_count": 1}]
    [domain] = (await rag_client.get("/rag/domains")).json()["domains"]
    assert (domain["name"], domain["document_count"]) == ("eval", 1)


async def should_refuse_an_unknown_domain_everywhere(
    rag_runtime, rag_client, mock_session
):
    stats, embedded_queries, storage = rag_runtime
    session = mock_session(domain="gr2O")
    responses = [
        await rag_client.post(
            "/rag/index",
            data={"title": "Trail", "domain": "gr2O"},
            files={"file": ("trail.md", b"# Trail\nText.", "text/markdown")},
        ),
        await rag_client.post("/rag/search", json={"query": "text", "domain": "gr2O"}),
        await rag_client.get("/rag/documents?domain=gr2O"),
    ]
    answers = [
        await index_tool("trail.md", "# Trail\nText.", tool_context=session),
        await search_tool("text", tool_context=session),
        await list_tool(tool_context=session),
    ]

    assert [response.status_code for response in responses] == [404] * 3
    for answer in [*(response.json() for response in responses), *answers]:
        assert answer["error_code"] == "DOMAIN_NOT_FOUND"
        assert answer["details"] == {"domain": "gr2o"}
    assert (embedded_queries, storage.objects, stats["active"]) == ([], {}, 0)


async def should_list_the_newest_titles_with_the_tool_and_release_its_session(
    repository, rag_runtime
):
    stats, _, _ = rag_runtime
    for day in range(1, 32):
        for hour in range(4):
            await repository.create_document(
                Document(
                    title=f"{day}/{hour}",
                    uri="lesson.md",
                    mime_type="text/markdown",
                    content_hash=f"{day}/{hour}",
                    status=DocumentStatus.INDEXED,
                    created_at=datetime(2026, 1, day, hour),
                )
            )
    await repository.session.commit()

    listing = await list_tool()

    [titles] = [group["documents"] for group in listing["domains"]]
    assert (listing["total"], len(titles)) == (124, 100)
    assert titles[:5] == ["31/3", "31/2", "31/1", "31/0", "30/3"]
    assert stats["active"] == 0


async def should_refuse_a_file_that_is_not_what_its_extension_says(
    rag_runtime, rag_client
):
    _, _, storage = rag_runtime

    response = await rag_client.post(
        "/rag/index",
        data={"title": "Not an image"},
        files={"file": ("camp.png", b"# Markdown", "image/png")},
    )

    assert response.status_code == 400
    assert response.json()["error_code"] == "UNSUPPORTED_DOCUMENT"
    assert storage.objects == {}


async def should_release_http_sessions_on_success_and_errors(
    searchable_chunks, rag_runtime, rag_client
):
    stats, embedded_queries, storage = rag_runtime
    previous_checkouts = stats["checkouts"]

    response = await rag_client.get("/rag/documents")

    assert response.status_code == 200
    assert response.json()["total"] == 8
    assert stats["checkouts"] > previous_checkouts
    assert stats["active"] == 0
    previous_checkouts = stats["checkouts"]

    response = await rag_client.get(f"/rag/documents/{uuid4()}")

    assert response.status_code == 404
    assert stats["checkouts"] > previous_checkouts
    assert stats["active"] == 0
    previous_checkouts = stats["checkouts"]

    response = await rag_client.post(
        "/rag/search",
        json={
            "query": "return policy",
            "top_k": 1,
            "media_type": "text",
        },
    )

    assert response.status_code == 200
    assert response.json()["result_count"] == 1
    assert response.json()["embedding_dimensions"] == settings.rag.EMBEDDING_DIMENSIONS
    assert response.json()["results"][0]["chunk_id"] == str(
        searchable_chunks["aligned"].id
    )
    assert response.json()["results"][0]["media_type"] == "text"
    assert embedded_queries == [("return policy", settings.rag.EMBEDDING_DIMENSIONS)]
    assert stats["checkouts"] > previous_checkouts
    assert stats["active"] == 0
    previous_checkouts = stats["checkouts"]

    response = await rag_client.post(
        "/rag/search",
        json={
            "query": "return policy",
            "top_k": 1,
            "embedding_dimensions": 256,
        },
    )

    assert response.status_code == 200
    assert response.json()["embedding_dimensions"] == 256
    assert response.json()["results"][0]["chunk_id"] == str(
        searchable_chunks["aligned"].id
    )
    assert embedded_queries[-1] == ("return policy", 256)
    assert stats["checkouts"] > previous_checkouts
    assert stats["active"] == 0
    previous_checkouts = stats["checkouts"]

    response = await rag_client.post(
        "/rag/index",
        data={"title": "Invalid UTF-8"},
        files={"file": ("invalid.md", b"\xff\xfe", "text/markdown")},
    )

    assert response.status_code == 400
    assert response.json()["error_code"] == "UNSUPPORTED_DOCUMENT"
    assert stats["checkouts"] > previous_checkouts
    assert stats["active"] == 0
    assert stats["checkins"] == stats["checkouts"]
    assert storage.objects == {}


async def should_reindex_existing_content_without_changing_document_id(
    repository, rag_runtime, rag_client
):
    content = b"# GR20\n\n## Tips\n\n### Equipment\n- Hiking boots\n- Backpack"
    document = Document(
        title="GR20",
        uri="gr20.md",
        mime_type="text/markdown",
        content_hash=sha256(content).hexdigest(),
        status=DocumentStatus.INDEXED,
        chunk_count=1,
    )
    old_chunk = Chunk(
        document_id=document.id,
        content="## Tips",
        embedding=vector(2.0, 0.0),
        chunk_index=0,
    )
    document.storage_key = f"{document.id}/{document.content_hash}/gr20.md"
    await repository.create_document(document)
    await repository.add_chunks(document.id, [old_chunk])
    await repository.session.commit()

    response = await rag_client.post(
        "/rag/index",
        data={"title": "GR20", "force": "true"},
        files={"file": ("gr20.md", content, "text/markdown")},
    )

    assert response.status_code == 200
    assert response.json()["document_id"] == str(document.id)
    assert response.json()["created"] is False
    repository.session.expunge_all()
    stored = await repository.get_document(document.id)
    assert all(chunk.id != old_chunk.id for chunk in stored.chunks)
    assert (stored.chunk_count, stored.leaf_count) == (3, 1)
    leaves = [chunk for chunk in stored.chunks if chunk.is_leaf]
    assert len(leaves) == 1
    assert leaves[0].content == "### Equipment\n- Hiking boots\n- Backpack"
    assert leaves[0].metadata == ChunkMetadata(
        header_path="/GR20/Tips/", section_title="Equipment", header_level=3
    )


@pytest.mark.parametrize(
    ("method", "path", "payload"),
    [
        ("POST", "/rag/search", {"query": ""}),
        ("POST", "/rag/search", {"query": "   "}),
        ("POST", "/rag/search", {"query": "returns", "top_k": 0}),
        ("POST", "/rag/search", {"query": "returns", "top_k": -1}),
        ("POST", "/rag/search", {"query": "returns", "top_k": 101}),
        ("POST", "/rag/search", {"query": "returns", "embedding_dimensions": 127}),
        ("POST", "/rag/search", {"query": "returns", "embedding_dimensions": 769}),
        ("POST", "/rag/search", {"query": "returns", "media_type": "smell"}),
        ("POST", "/rag/search", {"query": "returns", "domain": "python ia"}),
        ("POST", "/rag/search", {"query": "returns", "topk": 3}),
        ("GET", "/rag/documents?domain=python_ia", None),
        ("GET", "/rag/documents?limit=-1", None),
        ("GET", "/rag/documents?offset=-1", None),
    ],
)
async def should_reject_invalid_http_rag_requests(
    rag_runtime, rag_client, method, path, payload
):
    stats, embedded_queries, _ = rag_runtime

    response = await rag_client.request(method, path, json=payload)

    assert response.status_code == 422
    assert stats == {"active": 0, "checkouts": 0, "checkins": 0}
    assert embedded_queries == []


async def should_reject_unsafe_rest_and_adk_filenames_before_writes(
    repository, rag_runtime, rag_client
):
    _, _, storage = rag_runtime
    content = b"# Unsafe filename\n\nMust never escape storage."
    unsafe_filename = "../../../../tmp/outside.md"

    response = await rag_client.post(
        "/rag/index",
        data={"title": "Unsafe filename"},
        files={"file": (unsafe_filename, content, "text/markdown")},
    )
    tool_result = await index_tool(
        unsafe_filename,
        content.decode("utf-8"),
        mime_type="text/markdown",
    )

    assert response.status_code == 400
    assert tool_result["status"] == "error"
    assert "filename" in tool_result["error"]
    assert storage.objects == {}
    assert await repository.get_document_by_hash(sha256(content).hexdigest()) is None


async def should_reject_oversized_rest_and_adk_uploads_before_writes(
    repository, rag_runtime, rag_client, monkeypatch
):
    monkeypatch.setattr(settings.rag, "MAX_UPLOAD_BYTES", 16)
    _, _, storage = rag_runtime
    content = b"# Oversized\n\n" + b"x" * 32

    response = await rag_client.post(
        "/rag/index",
        data={"title": "Oversized"},
        files={"file": ("oversized.md", content, "text/markdown")},
    )
    tool_result = await index_tool(
        "oversized.md",
        content.decode("utf-8"),
        mime_type="text/markdown",
    )

    assert response.status_code == 413
    assert tool_result["status"] == "error"
    assert "maximum upload size" in tool_result["error"]
    assert storage.objects == {}
    assert await repository.get_document_by_hash(sha256(content).hexdigest()) is None


async def should_apply_the_configured_top_k_to_the_api_and_the_tool(
    searchable_chunks, rag_client, monkeypatch
):
    monkeypatch.setattr(settings.rag, "TOP_K", 2)

    response = await rag_client.post("/rag/search", json={"query": "return policy"})
    result = await search_tool("return policy")

    assert response.json()["result_count"] == 2
    assert result["result_count"] == 2


async def should_release_adk_tool_sessions_and_rollback_failed_indexation(
    searchable_chunks, rag_runtime, monkeypatch
):
    stats, _, storage = rag_runtime
    previous_checkouts = stats["checkouts"]

    result = await search_tool("return policy", top_k=2)

    assert result["status"] == "success"
    assert [hit["content"] for hit in result["results"]] == [
        searchable_chunks["aligned"].content,
        searchable_chunks["close"].content,
    ]
    assert stats["checkouts"] > previous_checkouts
    assert stats["active"] == 0
    previous_checkouts = stats["checkouts"]

    async def failed_search(self, parameters, query_embedding):
        await self.session.execute(text("SELECT 1 / 0"))

    with monkeypatch.context() as patch:
        patch.setattr(RagRepository, "search", failed_search)
        result = await search_tool("return policy")

    assert result["status"] == "error"
    assert stats["checkouts"] > previous_checkouts
    assert stats["active"] == 0
    previous_checkouts = stats["checkouts"]

    content = b"# Returns\n\nKeep your receipt."
    result = await index_tool(
        "returns.md", content.decode("utf-8"), mime_type="text/markdown"
    )

    assert result["status"] == "success"
    assert result["chunk_count"] > 0
    assert list(storage.objects.values()) == [content]
    assert stats["checkouts"] > previous_checkouts
    assert stats["active"] == 0
    async with database._async_session_factory() as session:
        stored = await RagRepository(session).get_document_by_hash(
            sha256(content).hexdigest()
        )
        assert stored is not None
        assert str(stored.id) == result["document_id"]
    assert stats["active"] == 0
    previous_checkouts = stats["checkouts"]

    async def failed_storage(key, content):
        raise RuntimeError("Storage unavailable")

    failed_content = b"# Failed indexing\n\nThis write must be rolled back."
    with monkeypatch.context() as patch:
        patch.setattr(storage, "put", failed_storage)
        result = await index_tool(
            "failed.md", failed_content.decode("utf-8"), mime_type="text/markdown"
        )

    assert result["status"] == "error"
    assert result["error_code"] == "GENERIC_ERROR"
    assert "Storage unavailable" not in result["error"]
    assert stats["checkouts"] > previous_checkouts
    assert stats["active"] == 0
    async with database._async_session_factory() as session:
        assert (
            await RagRepository(session).get_document_by_hash(
                sha256(failed_content).hexdigest()
            )
            is None
        )
    assert stats["active"] == 0
    assert stats["checkins"] == stats["checkouts"]


async def legacy_state(engine, schema):
    """Read all persisted fields and the vector constraint in the owned schema."""
    async with engine.connect() as connection:
        assert await connection.scalar(text("SELECT current_schema()")) == schema
        state = {}
        for key, table in (("documents", "rag_documents"), ("chunks", "rag_chunks")):
            rows = await connection.execute(
                text(f'SELECT * FROM "{schema}".{table} ORDER BY id')
            )
            state[key] = [dict(row) for row in rows.mappings()]
        state["embedding_type"] = await connection.scalar(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = to_regclass(:table) AND attname = 'embedding'"
            ),
            {"table": f"{schema}.rag_chunks"},
        )
        return state


@pytest.fixture
async def legacy_vectors(repository):
    """Create incompatible vectors in the existing isolated test schema."""
    engine = repository.session.bind
    assert engine is not None
    schema = engine.get_execution_options()["schema_translate_map"][None]
    async with engine.begin() as connection:
        assert await connection.scalar(text("SELECT current_schema()")) == schema
        assert (
            await connection.scalar(
                text("SELECT count(*) FROM pg_tables WHERE schemaname = :schema"),
                {"schema": schema},
            )
            == 3
        )
        await connection.execute(
            text(
                f'ALTER TABLE "{schema}".rag_chunks '
                "ALTER COLUMN embedding TYPE vector(384)"
            )
        )

    document = Document(
        title="GR20 migration fixture",
        uri="gr20-migration.md",
        mime_type="text/markdown",
        content_hash=sha256(b"migration fixture").hexdigest(),
        status=DocumentStatus.INDEXED,
        chunk_count=2,
        embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        created_at=datetime(2026, 1, 1),
        updated_at=datetime(2026, 1, 2),
    )
    await repository.create_document(document)
    await repository.session.commit()
    repository.session.expunge_all()
    chunks = [
        {
            "id": uuid4(),
            "document_id": document.id,
            "content": "### Equipment\n\n- Boots\n- Backpack",
            "embedding": json.dumps([3.0, 4.0] + [0.0] * 382),
            "chunk_index": 0,
            "header_path": "/GR20/Tips/",
            "created_at": datetime(2026, 1, 1),
        },
        {
            "id": uuid4(),
            "document_id": document.id,
            "content": "Introduction without ancestor headings.",
            "embedding": json.dumps([0.0, 2.0] + [0.0] * 382),
            "chunk_index": 1,
            "header_path": "/",
            "created_at": datetime(2026, 1, 1),
        },
    ]
    async with engine.begin() as connection:
        await connection.execute(
            text(
                f'INSERT INTO "{schema}".rag_chunks '
                "(id, document_id, content, embedding, chunk_index, "
                "header_path, level, token_count, created_at) VALUES "
                "(:id, :document_id, :content, CAST(:embedding AS vector), "
                ":chunk_index, :header_path, 0, 0, :created_at)"
            ),
            chunks,
        )
    original = await legacy_state(engine, schema)
    assert original["embedding_type"] == "vector(384)"
    return engine, schema, original


async def should_allow_browsing_legacy_chunks_while_blocking_embedding_operations(
    legacy_vectors, monkeypatch, tmp_path
):
    from app.application import rag_lifespan

    engine, schema, original = legacy_vectors
    # The default folder is the developer's own.
    storage = LocalFileStorageAdapter(str(tmp_path))
    monkeypatch.setattr(dependencies, "get_storage", lambda: storage)
    monkeypatch.setattr(database, "_async_engine", engine)
    monkeypatch.setattr(
        database,
        "_async_session_factory",
        async_sessionmaker(engine, expire_on_commit=False),
    )
    embed_query = AsyncMock(side_effect=AssertionError("Must not embed"))
    embed_documents = AsyncMock(side_effect=AssertionError("Must not embed"))
    monkeypatch.setattr(LiteLLMEmbeddingsClient, "embed_query", embed_query)
    monkeypatch.setattr(LiteLLMEmbeddingsClient, "embed_documents", embed_documents)

    app = FastAPI(lifespan=rag_lifespan)
    app.include_router(rag.router)
    register_error_handlers(app)
    document_id = original["documents"][0]["id"]
    async with app.router.lifespan_context(app):
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://rag.test"
        ) as client:
            listing = await client.get("/rag/documents")
            assert listing.status_code == 200
            assert listing.json()["total"] == 1

            detail = await client.get(f"/rag/documents/{document_id}")
            assert detail.status_code == 200
            chunks = detail.json()["document"]["chunks"]
            assert {chunk["id"]: chunk["content"] for chunk in chunks} == {
                str(chunk["id"]): chunk["content"] for chunk in original["chunks"]
            }

            search = await client.post("/rag/search", json={"query": "Equipment"})
            upload = await client.post(
                "/rag/index",
                data={"title": "Blocked upload"},
                files={"file": ("test.md", b"# Test\nBody", "text/markdown")},
            )
            for response in (search, upload):
                assert response.status_code == 503
                assert "Liquibase migrations" in response.json()["message"]

        for result in (
            await search_tool("Equipment"),
            await index_tool("test.md", "# Test\nBody", mime_type="text/markdown"),
        ):
            assert result["status"] == "error"
            assert "Liquibase migrations" in result["error"]

    embed_query.assert_not_awaited()
    embed_documents.assert_not_awaited()
    assert await legacy_state(engine, schema) == original


async def should_return_413_for_a_heading_larger_than_the_token_budget(
    rag_client, rag_runtime, monkeypatch
):
    from app.adapters.parsing.chunker import HierarchicalChunker

    monkeypatch.setattr(
        dependencies,
        "get_chunker",
        lambda: HierarchicalChunker(chunk_size=16, chunk_overlap=0),
    )
    response = await rag_client.post(
        "/rag/index",
        data={"title": "Long heading"},
        files={
            "file": ("long.md", "# " + "heading " * 40 + "\n\nBody.", "text/markdown")
        },
    )
    assert response.status_code == 413
    assert response.json()["error_code"] == "DOCUMENT_TOO_LARGE"
    assert response.json()["details"]["limit_tokens"] == 16
    assert rag_runtime[2].objects == {}


@pytest.mark.parametrize("status", [DocumentStatus.PENDING, DocumentStatus.FAILED])
async def should_return_conflict_and_allow_forced_reindex_of_unindexed_document(
    repository, rag_client, status
):
    content = b"# Retry\n\nDocument body."
    document = Document(
        title="Retry",
        uri="retry.md",
        mime_type="text/markdown",
        content_hash=sha256(content).hexdigest(),
        status=status,
    )
    document.storage_key = f"{document.id}/{document.content_hash}/retry.md"
    await repository.create_document(document)
    await repository.session.commit()
    response = await rag_client.post(
        "/rag/index",
        data={"title": "Retry"},
        files={"file": ("retry.md", content, "text/markdown")},
    )
    assert response.status_code == 409
    assert response.json()["error_code"] == "DOCUMENT_NOT_INDEXED"
    assert response.json()["details"] == {
        "document_id": str(document.id),
        "status": status.value,
    }
    response = await rag_client.post(
        "/rag/index",
        data={"title": "Retry", "force": "true"},
        files={"file": ("retry.md", content, "text/markdown")},
    )
    assert response.status_code == 200
    assert response.json()["document_id"] == str(document.id)
    repository.session.expunge_all()
    assert (await repository.get_document(document.id)).status == DocumentStatus.INDEXED


@pytest.fixture
def local_sources(rag_runtime, monkeypatch, tmp_path):
    storage = LocalFileStorageAdapter(str(tmp_path))
    monkeypatch.setattr(dependencies, "get_storage", lambda: storage)
    return storage, tmp_path


async def should_commit_http_upload_and_delete_database_and_source(
    rag_client, rag_runtime, local_sources
):
    storage, root = local_sources
    content = b"# Durable source\n\nKeep this until deletion."
    response = await rag_client.post(
        "/rag/index",
        data={"title": "Durable"},
        files={"file": ("durable.md", content, "text/markdown")},
    )
    assert response.status_code == 200
    document_id = UUID(response.json()["document_id"])
    async with database._async_session_factory() as session:
        document = await RagRepository(session).get_document(document_id)
        assert document.chunks
    assert await storage.get(document.storage_key) == content

    response = await rag_client.delete(f"/rag/documents/{document_id}")
    assert response.status_code == 200
    async with database._async_session_factory() as session:
        with pytest.raises(DocumentNotFoundError):
            await RagRepository(session).get_document(document_id)
    assert not [path for path in root.rglob("*") if path.is_file()]
    assert (await rag_client.delete(f"/rag/documents/{document_id}")).status_code == 404
    assert rag_runtime[0]["active"] == 0


@pytest.mark.parametrize("boundary", ["http", "tool"])
async def should_rollback_index_and_remove_source_when_commit_fails(
    repository, rag_client, rag_runtime, local_sources, monkeypatch, boundary
):
    _, root = local_sources
    content = b"# Never committed\n\nRemove the source on failure."

    class FailingCommitSession(AsyncSession):
        async def commit(self):
            raise RuntimeError("Commit unavailable")

    monkeypatch.setattr(
        database,
        "_async_session_factory",
        async_sessionmaker(
            repository.session.bind, class_=FailingCommitSession, expire_on_commit=False
        ),
    )
    if boundary == "http":
        response = await rag_client.post(
            "/rag/index",
            data={"title": "Failed"},
            files={"file": ("failed.md", content, "text/markdown")},
        )
        assert response.status_code == 500
        result = response.json()
    else:
        result = await index_tool(
            "failed.md", content.decode(), mime_type="text/markdown"
        )
        assert result["status"] == "error"
    assert result["error_code"] == "GENERIC_ERROR"
    assert "Commit unavailable" not in str(result)
    async with database._async_session_factory() as session:
        assert (
            await RagRepository(session).get_document_by_hash(
                sha256(content).hexdigest()
            )
            is None
        )
    assert not [path for path in root.rglob("*") if path.is_file()]
    assert rag_runtime[0]["active"] == 0


async def should_restore_deleted_source_and_rows_when_http_commit_fails(
    repository, rag_client, rag_runtime, local_sources, monkeypatch
):
    storage, _ = local_sources
    content = b"# Keep committed data\n\nDeletion must roll back."
    response = await rag_client.post(
        "/rag/index",
        data={"title": "Keep"},
        files={"file": ("keep.md", content, "text/markdown")},
    )
    assert response.status_code == 200
    document_id = UUID(response.json()["document_id"])
    async with database._async_session_factory() as session:
        document = await RagRepository(session).get_document(document_id)

    class FailingCommitSession(AsyncSession):
        async def commit(self):
            raise RuntimeError("Commit unavailable")

    monkeypatch.setattr(
        database,
        "_async_session_factory",
        async_sessionmaker(
            repository.session.bind, class_=FailingCommitSession, expire_on_commit=False
        ),
    )
    response = await rag_client.delete(f"/rag/documents/{document_id}")
    assert response.status_code == 500
    assert response.json()["error_code"] == "GENERIC_ERROR"
    async with database._async_session_factory() as session:
        persisted = await RagRepository(session).get_document(document_id)
        assert {chunk.id for chunk in persisted.chunks} == {
            chunk.id for chunk in document.chunks
        }
    assert await storage.get(document.storage_key) == content
    assert rag_runtime[0]["active"] == 0


@pytest.mark.parametrize("boundary", ["http", "tool"])
async def should_compensate_sources_and_release_sessions_when_request_is_cancelled(
    repository, rag_client, rag_runtime, local_sources, monkeypatch, boundary
):
    _, root = local_sources
    content = b"# Cancelled request\n\nThis must not survive cancellation."
    committing = asyncio.Event()

    class WaitingCommitSession(AsyncSession):
        async def commit(self):
            committing.set()
            await asyncio.Event().wait()

    monkeypatch.setattr(
        database,
        "_async_session_factory",
        async_sessionmaker(
            repository.session.bind, class_=WaitingCommitSession, expire_on_commit=False
        ),
    )

    async def request():
        if boundary == "http":
            return await rag_client.post(
                "/rag/index",
                data={"title": "Cancelled"},
                files={"file": ("cancelled.md", content, "text/markdown")},
            )
        return await index_tool(
            "cancelled.md", content.decode(), mime_type="text/markdown"
        )

    task = asyncio.create_task(request())
    await asyncio.wait_for(committing.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    async with database._async_session_factory() as session:
        assert (
            await RagRepository(session).get_document_by_hash(
                sha256(content).hexdigest()
            )
            is None
        )
    assert not [path for path in root.rglob("*") if path.is_file()]
    assert rag_runtime[0]["active"] == 0
