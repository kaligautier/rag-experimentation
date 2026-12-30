"""Host check, on the real application: it must also cover the routes of ADK."""

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app import application

READ_ROUTES = ["/rag/documents", "/list-apps", "/openapi.json", "/apps/root/users/me"]


def create_app(monkeypatch, *, token: str = "", allowed_hosts: str = "") -> FastAPI:
    monkeypatch.setenv("ADK_API_TOKEN", token)
    monkeypatch.setattr(
        application,
        "settings",
        application.settings.model_copy(update={"ALLOWED_HOSTS": allowed_hosts}),
    )
    return application.create_app()


def client(app: FastAPI, host: str) -> AsyncClient:
    # The address of a container, as behind `just run`: ADK's check of the Origin
    # accepts there an Origin that is equal to the Host.
    transport = ASGITransport(app=app, client=("172.17.0.1", 5000))
    return AsyncClient(
        transport=transport, base_url="http://172.17.0.2:8000", headers={"Host": host}
    )


@pytest.mark.parametrize("path", READ_ROUTES)
async def should_refuse_a_page_that_points_its_name_at_this_machine(monkeypatch, path):
    async with client(create_app(monkeypatch), "evil.example:8000") as http:
        response = await http.get(path)

    assert response.status_code == 403
    assert response.json()["error_code"] == "HOST_NOT_ALLOWED"
    assert response.json()["details"] == {"host": "evil.example:8000"}


async def should_refuse_its_writes_whose_origin_is_its_own_name(monkeypatch):
    headers = {"Origin": "http://evil.example:8000"}
    async with client(create_app(monkeypatch), "evil.example:8000") as http:
        responses = [
            await http.post("/run", json={}, headers=headers),
            await http.post("/rag/reindex", headers=headers),
            await http.delete("/rag/documents/42", headers=headers),
        ]

    assert [response.json()["error_code"] for response in responses] == [
        "HOST_NOT_ALLOWED"
    ] * 3


@pytest.mark.parametrize(
    "host",
    ["localhost", "localhost:8000", "LocalHost:8012", "127.0.0.1:8000", "[::1]:8000"],
)
async def should_answer_to_the_names_of_this_machine(monkeypatch, host):
    async with client(create_app(monkeypatch), host) as http:
        response = await http.get("/list-apps")

    assert response.status_code == 200
    assert "root" in response.json()


@pytest.mark.parametrize(
    "host",
    [
        "",
        "127.0.0.1.evil.example",
        "127.0.0.1:8000.evil.example",
        "evil.example@127.0.0.1",
        "localhost.evil.example:8000",
        "[::1].evil.example",
        "0.0.0.0:8000",
    ],
)
async def should_not_take_another_name_for_this_machine(monkeypatch, host):
    async with client(create_app(monkeypatch), host) as http:
        response = await http.get("/list-apps")

    assert response.status_code == 403


# One is copied with its port from an error. The last one is not a name: it must open
# the API to nobody, not even to a request without a readable Host.
NAMES = "rag.example.com, API.internal, copied.example:8000,, https://rag.example.com"


async def should_answer_to_the_names_the_operator_allows(monkeypatch):
    app = create_app(monkeypatch, allowed_hosts=NAMES)
    statuses = {}
    for host in (
        "rag.example.com",
        "api.internal:8000",
        "copied.example:8000",
        "localhost",
        "other.example",
        "https",
        "",
    ):
        async with client(app, host) as http:
            statuses[host] = (await http.get("/list-apps")).status_code

    assert statuses == {
        "rag.example.com": 200,
        "api.internal:8000": 200,
        "copied.example:8000": 200,
        "localhost": 200,
        "other.example": 403,
        "https": 403,
        "": 403,
    }


async def should_leave_every_name_to_the_token(monkeypatch):
    """A page cannot know the token, and a deployment has names of its own."""
    app = create_app(monkeypatch, token="a-token")
    async with client(app, "rag.example.com") as http:
        refused = await http.get("/list-apps")
        accepted = await http.get(
            "/list-apps", headers={"Authorization": "Bearer a-token"}
        )

    assert (refused.status_code, accepted.status_code) == (401, 200)


async def should_answer_a_health_check_sent_to_an_address(monkeypatch):
    async with client(create_app(monkeypatch), "10.1.2.3:8000") as http:
        response = await http.get("/health")

    assert response.status_code == 200


async def should_close_a_websocket_opened_under_another_name(monkeypatch):
    app = create_app(monkeypatch)
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "websocket.connect"}

    await app(
        {
            "type": "websocket",
            "path": "/run_live",
            "raw_path": b"/run_live",
            "query_string": b"app_name=root&user_id=me&session_id=first",
            "headers": [(b"host", b"evil.example:8000")],
            "server": ("172.17.0.2", 8000),
            "client": ("172.17.0.1", 5000),
            "scheme": "ws",
            "subprotocols": [],
        },
        receive,
        send,
    )

    assert sent == [{"type": "websocket.close", "code": 1008}]
