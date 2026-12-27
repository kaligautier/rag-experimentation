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
    ("DELETE", "/rag/admin/domains/gr20"),
]


@pytest.fixture
def service():
    service = AsyncMock(spec=DomainService)
    service.create_domain.side_effect = lambda name: DomainRecord(name=name)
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
        method, path, json={"name": "gr20"}, headers=headers
    )

    assert response.status_code == 403
    assert response.json()["error_code"] == "ADMIN_REQUIRED"
    assert TOKEN not in response.text
    assert service.mock_calls == []


async def should_let_the_admin_create_and_delete_a_domain(client, service, monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_API_TOKEN", SecretStr(TOKEN))
    client.headers["X-Admin-Token"] = TOKEN

    created = await client.post("/rag/admin/domains", json={"name": "GR20"})
    refused = await client.post("/rag/admin/domains", json={"name": "python ia"})
    deleted = await client.delete("/rag/admin/domains/GR20")

    assert (created.status_code, created.json()["domain"]["name"]) == (201, "gr20")
    assert (refused.status_code, deleted.status_code) == (422, 200)
    service.create_domain.assert_awaited_once_with("gr20")
    service.delete_domain.assert_awaited_once_with("gr20")
