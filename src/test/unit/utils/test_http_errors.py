import pkgutil

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient

from app import application
from app.application import register_error_handlers
from app.components.plugins.domain_router import DomainRouterPlugin
from app.services.rag.models import SearchParameters
from app.utils.error import (
    DocumentNotFoundError,
)


@pytest.fixture
async def client():
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/typed")
    async def typed():
        raise DocumentNotFoundError(details={"document_id": "42"})

    @app.get("/unexpected")
    async def unexpected():
        raise RuntimeError("SELECT secret FROM table [parameters: {...}]")

    @app.post("/search")
    async def search(parameters: SearchParameters):
        raise AssertionError("Must not run")

    @app.get("/adk")
    async def adk():
        raise HTTPException(404, "No agent in /srv/secret", headers={"X-Kept": "yes"})

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://errors.test",
    ) as http:
        yield http


async def should_render_typed_errors_with_their_status(client):
    response = await client.get("/typed")

    assert response.status_code == 404
    assert response.json() == {
        "error_code": "DOCUMENT_NOT_FOUND",
        "message": "Document not found",
        "details": {"document_id": "42"},
    }


HALF_EMOJI = b'{"query": "confidential ' + bytes([92]) + b'ud83d"}'


@pytest.mark.parametrize(
    ("body", "field"),
    [
        (b'{"query": "confidential", "top_k": 0}', "top_k"),
        # A misspelt option is refused, not ignored.
        (b'{"query": "confidential", "topk": 3}', "topk"),
        # Neither value can be written back in a JSON answer.
        (b'{"query": "confidential", "similarity_threshold": 1e999}', None),
        (HALF_EMOJI, "query"),
    ],
)
async def should_render_invalid_requests_without_quoting_them(client, body, field):
    response = await client.post(
        "/search", content=body, headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422
    answer = response.json()
    assert (answer["error_code"], set(answer)) == (
        "INVALID_INPUT",
        {"error_code", "message", "details"},
    )
    [error] = answer["details"]["errors"]
    assert error["loc"] == ["body", field or "similarity_threshold"]
    assert "confidential" not in response.text


async def should_render_the_errors_of_adk_and_the_router_without_their_text(client):
    responses = [await client.get("/adk"), await client.get("/unknown")]

    for response in responses:
        assert response.status_code == 404
        assert response.json() == {
            "error_code": "NOT_FOUND",
            "message": "Not Found",
            "details": {},
        }
    assert responses[0].headers["x-kept"] == "yes"


@pytest.mark.parametrize("enabled", [True, False])
def should_only_serve_the_development_interface_on_request(monkeypatch, enabled):
    options = {}

    def get_fast_api_app(**kwargs):
        options.update(kwargs)
        return FastAPI()

    monkeypatch.setattr(application, "get_fast_api_app", get_fast_api_app)
    monkeypatch.setattr(
        application,
        "settings",
        application.settings.model_copy(update={"DEV_UI": enabled}),
    )

    application.create_app()

    assert options["web"] is enabled


@pytest.mark.parametrize(("model", "count"), [("julia-1", 1), ("", 0)])
def should_only_route_the_domains_with_a_decision_model(monkeypatch, model, count):
    monkeypatch.setattr(
        application,
        "settings",
        application.settings.model_copy(update={"DOMAIN_ROUTER_MODEL": model}),
    )
    options = {}

    def get_fast_api_app(**kwargs):
        options.update(kwargs)
        return FastAPI()

    monkeypatch.setattr(application, "get_fast_api_app", get_fast_api_app)

    application.create_app()

    # ADK only logs a plugin that it cannot import.
    plugins = [pkgutil.resolve_name(name) for name in options["extra_plugins"]]
    assert plugins == [DomainRouterPlugin] * count


async def should_hide_internals_behind_a_generic_500(client):
    response = await client.get("/unexpected")

    assert response.status_code == 500
    body = response.json()
    assert body["error_code"] == "GENERIC_ERROR"
    assert "secret" not in response.text
