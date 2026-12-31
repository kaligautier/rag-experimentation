"""Only the holder of the admin token changes the domains."""

from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from app.application import register_error_handlers
from app.config.settings import settings
from app.dependencies import get_domain_service
from app.routes import admin
from app.services.rag.domain_service import DomainService
from app.services.rag.models import DomainRecord

TOKEN = "admin-token"
ADMIN_ROUTES = [
    ("POST", "/rag/admin/domains"),
    ("PATCH", "/rag/admin/domains/gr20"),
    ("DELETE", "/rag/admin/domains/gr20"),
]


@pytest.fixture
def service():
    service = AsyncMock(spec=DomainService)

    def record(name, keywords):
        return DomainRecord(name=name, keywords=keywords)

    service.create_domain.side_effect = service.describe_domain.side_effect = record
    return service


@pytest.fixture
async def client(service):
    app = FastAPI()
    app.include_router(admin.router)
    register_error_handlers(app)
    app.dependency_overrides[get_domain_service] = lambda: service
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://admin.test"
    ) as http:
        yield http


@pytest.mark.parametrize(("method", "path"), ADMIN_ROUTES)
@pytest.mark.parametrize(
    ("configured", "headers"),
    [
        (TOKEN, {}),
        (TOKEN, {"X-Admin-Token": ""}),
        (TOKEN, {"X-Admin-Token": "admin-toke"}),
        (TOKEN, {"X-Admin-Token": b"admin-tok\xe9n"}),
        (TOKEN, {"Authorization": f"Bearer {TOKEN}"}),
        # Without a configured token, no request is an admin's.
        (None, {}),
        (None, {"X-Admin-Token": ""}),
        (None, {"X-Admin-Token": TOKEN}),
    ],
)
async def should_refuse_an_admin_route_without_the_token(
    client, service, monkeypatch, method, path, configured, headers
):
    token = SecretStr(configured) if configured else None
    monkeypatch.setattr(settings, "ADMIN_API_TOKEN", token)

    response = await client.request(
        method, path, json={"name": "gr20", "keywords": "Corse"}, headers=headers
    )

    assert response.status_code == 403
    assert response.json()["error_code"] == "ADMIN_REQUIRED"
    assert TOKEN not in response.text
    assert service.mock_calls == []


async def should_let_the_admin_create_and_delete_a_domain(client, service, monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_API_TOKEN", SecretStr(TOKEN))
    client.headers["X-Admin-Token"] = TOKEN

    created = await client.post("/rag/admin/domains", json={"name": "GR20"})
    refused = [
        await client.post("/rag/admin/domains", json={"name": name})
        for name in ("python ia", "OOD", "hors-sujet")
    ]
    misspelt = await client.post(
        "/rag/admin/domains", json={"name": "gr20", "keyword": "Corse"}
    )
    deleted = await client.delete("/rag/admin/domains/GR20")

    assert (created.status_code, created.json()["domain"]["name"]) == (201, "gr20")
    assert [response.status_code for response in refused] == [422, 422, 422]
    assert misspelt.status_code == 422
    assert deleted.status_code == 200
    service.create_domain.assert_awaited_once_with("gr20", None)
    service.delete_domain.assert_awaited_once_with("gr20")


@pytest.mark.parametrize("keywords", ["randonnée, montagne, Corse", None])
async def should_let_the_admin_describe_a_domain(
    client, service, monkeypatch, keywords
):
    monkeypatch.setattr(settings, "ADMIN_API_TOKEN", SecretStr(TOKEN))

    response = await client.patch(
        "/rag/admin/domains/GR20",
        json={"keywords": keywords},
        headers={"X-Admin-Token": TOKEN},
    )

    assert response.status_code == 200
    assert response.json()["domain"]["keywords"] == keywords
    service.describe_domain.assert_awaited_once_with("gr20", keywords)


@pytest.mark.parametrize(
    "body",
    [
        # Nothing to change, which must not pass for a request to remove the keywords.
        {},
        {"keyword": "Corse"},
        {"keywords": "Corse", "name": "corse"},
        {"keywords": " "},
        {"keywords": "randonnée\x00"},
        {"keywords": "x" * 101},
    ],
)
async def should_refuse_keywords_that_cannot_be_stored(
    client, service, monkeypatch, body
):
    monkeypatch.setattr(settings, "ADMIN_API_TOKEN", SecretStr(TOKEN))

    response = await client.patch(
        "/rag/admin/domains/gr20", json=body, headers={"X-Admin-Token": TOKEN}
    )

    assert (response.status_code, service.mock_calls) == (422, [])
