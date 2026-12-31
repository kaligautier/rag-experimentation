"""Ask the real application one question and read the trace that Promptfoo judges.

Only the ends are doubles: the model, the database and the embeddings.
"""

import re
import sys
from contextlib import asynccontextmanager
from fnmatch import fnmatchcase
from importlib import import_module
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
import yaml
from google.adk.models import LlmResponse
from google.adk.models.lite_llm import LiteLlm
from google.genai import types
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from starlette.testclient import TestClient

from app import application, dependencies
from app.adapters.llm.litellm_embeddings_service import LiteLLMEmbeddingsClient
from app.config.settings import settings
from app.services.rag.models import SearchHit
from test.unit.fakes import fake_unit_of_work

ROOT = Path(__file__).resolve().parents[4]
QUESTION = "Quelle est l'altitude maximale du GR20 ?"
MODEL = "openai/gemma-4-12b"
# The name the settings give, as a .env may change it.
AGENT = settings.AGENT_NAME
TRACE_ID = "4bf92f3577b34da6a3ce929d0e0e4736"
CASE_SPAN_ID = "00f067aa0ba902b7"
TRACEPARENT = f"00-{TRACE_ID}-{CASE_SPAN_ID}-01"
CAPTURE_CONTENT = "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT"


async def search_then_answer(self, llm_request, stream=False):
    """A model that searches once, then answers from what it read."""
    read = any(
        part.function_response
        for content in llm_request.contents
        for part in content.parts or []
    )
    part = (
        types.Part(text="2 706 m")
        if read
        else types.Part.from_function_call(
            name="search_documents", args={"query": QUESTION}
        )
    )
    yield LlmResponse(content=types.Content(role="model", parts=[part]))


@asynccontextmanager
async def open_unit_of_work():
    uow = fake_unit_of_work()
    uow.rag.search.return_value = [
        SearchHit(
            document_id=uuid4(),
            chunk_id=uuid4(),
            chunk_content="Altitude maximale : 2 706 m",
            similarity_score=0.8,
            document_title="GR20",
            chunk_index=0,
        )
    ]
    yield uow


def embeddings_client():
    """The real client, whose proxy gives every text the same vector."""
    vector = {"index": 0, "embedding": [1.0] + [0.0] * 767}
    client = LiteLLMEmbeddingsClient("http://proxy.test/v1", None, settings.rag)
    client._client = httpx.AsyncClient(
        base_url="http://proxy.test/v1",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"data": [vector]})
        ),
    )
    return client


@pytest.fixture(scope="module")
def _exporter():
    # OpenTelemetry takes one provider per process, and never gives a processor back.
    provider = trace.get_tracer_provider()
    if not isinstance(provider, TracerProvider):
        provider = TracerProvider()
        trace.set_tracer_provider(provider)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


@pytest.fixture
def whole_trace(_exporter):
    """Every span of the process, those of ADK included, unlike ``spans``."""
    _exporter.clear()
    return _exporter


@pytest.fixture
def api(monkeypatch):
    """The whole application, in a process of its own as far as traces can tell."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(LiteLlm, "generate_content_async", search_then_answer)
    monkeypatch.setattr(dependencies, "open_unit_of_work", open_unit_of_work)
    monkeypatch.setattr(dependencies, "get_embeddings_client", embeddings_client)
    monkeypatch.setattr(
        application,
        "settings",
        application.settings.model_copy(
            update={"DOMAIN_ROUTER_MODEL": "", "DEV_UI": False}
        ),
    )
    # The provider's client starts the application: it must never reach a database.
    monkeypatch.setattr(application, "init_db", AsyncMock())
    monkeypatch.setattr(application, "close_db", AsyncMock())
    monkeypatch.setenv("ADK_DISABLE_LOCAL_STORAGE", "1")
    # ADK would read the developer's .env again, over what a test sets or removes.
    monkeypatch.setenv("ADK_DISABLE_LOAD_DOTENV", "1")
    # As `just eval-api` sets it.
    monkeypatch.setenv(CAPTURE_CONTENT, "SPAN_ONLY")
    monkeypatch.delenv("ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS", raising=False)
    app = application.create_app()

    async def other_process(scope, receive, send):
        # Without this, the caller's span would be found without any header.
        token = otel_context.attach(otel_context.Context())
        try:
            await app(scope, receive, send)
        finally:
            otel_context.detach(token)

    return other_process


@pytest.fixture
def provider(monkeypatch, api, whole_trace):
    monkeypatch.syspath_prepend(str(ROOT))
    module = import_module("eval.provider")
    state = module._TracerProviderState(
        trace.get_tracer_provider(), module.DEFAULT_OTLP_ENDPOINT
    )
    monkeypatch.setattr(module, "_tracer_provider_state", state)
    monkeypatch.setattr(
        module.httpx,
        "Client",
        lambda *, base_url, headers, **options: TestClient(
            api, base_url=base_url, headers=headers
        ),
    )
    return module


def ask(provider):
    return provider.call_api(QUESTION, {}, {"traceparent": TRACEPARENT})


def trace_assertions(suite):
    path = ROOT / "eval" / "offline" / suite / "promptfooconfig.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    return [
        assertion
        for assertion in config["defaultTest"]["assert"]
        if assertion["type"].startswith("trace-span-")
    ]


def should_file_every_step_of_the_api_under_the_case(provider, whole_trace):
    result = ask(provider)

    assert result["output"] == "2 706 m"
    done = whole_trace.get_finished_spans()
    assert {f"{span.context.trace_id:032x}" for span in done} == {TRACE_ID}
    names = {span.context.span_id: span.name for span in done}
    names[int(CASE_SPAN_ID, 16)] = "case"
    assert sorted((names[span.parent.span_id], span.name) for span in done) == [
        ("case", "rag_http_provider"),
        ("execute_tool search_documents", "rag.search"),
        (f"invoke_agent {AGENT}", "execute_tool search_documents"),
        (f"invoke_agent {AGENT}", f"generate_content {MODEL}"),
        (f"invoke_agent {AGENT}", f"generate_content {MODEL}"),
        (f"invoke_workflow {AGENT}", f"invoke_agent {AGENT}"),
        ("rag.search", f"embeddings {settings.rag.EMBEDDING_MODEL}"),
        ("rag.search", "rag.merge_parents"),
        ("rag.search", "rag.vector_search"),
        ("rag_http_provider", f"invoke_workflow {AGENT}"),
    ]


def should_file_a_search_without_the_agent_under_the_case(api, whole_trace):
    headers = {"traceparent": TRACEPARENT}
    # Without a token, the API only answers to the names of this machine.
    with TestClient(api, base_url="http://localhost", headers=headers) as client:
        client.post("/rag/search", json={"query": QUESTION}).raise_for_status()

    (search,) = [s for s in whole_trace.get_finished_spans() if s.name == "rag.search"]
    assert f"{search.context.trace_id:032x}" == TRACE_ID
    assert f"{search.parent.span_id:016x}" == CASE_SPAN_ID


@pytest.mark.parametrize("suite", ["generation", "abstention"])
def should_name_in_each_suite_the_spans_that_the_api_sends(
    provider, whole_trace, suite
):
    ask(provider)

    names = [span.name for span in whole_trace.get_finished_spans()]
    assertions = trace_assertions(suite)
    # Without this one, a suite whose API sends no span would still pass.
    assert "invoke_workflow *" in {item["value"]["pattern"] for item in assertions}
    for assertion in assertions:
        value = assertion["value"]
        count = sum(fnmatchcase(name, value["pattern"]) for name in names)
        assert count >= 1, value["pattern"]
        if assertion["type"] == "trace-span-count":
            assert value.get("min", 0) <= count <= value.get("max", count)


def should_show_promptfoo_one_tool_call_with_its_arguments(provider, whole_trace):
    ask(provider)

    # Promptfoo takes any of these attributes for the name of a tool.
    tool_name = re.compile(r"tool.?name|function.?name|(^|[._])tool($|[._])", re.I)
    calls = [
        span
        for span in whole_trace.get_finished_spans()
        if any(
            tool_name.search(key) and not re.search("result|output|definition", key)
            for key in span.attributes
        )
    ]
    assert [span.name for span in calls] == ["execute_tool search_documents"]
    assert calls[0].attributes["gen_ai.tool.name"] == "search_documents"
    assert QUESTION in calls[0].attributes["gen_ai.tool.call.arguments"]


def should_leave_the_question_out_of_the_spans_by_default(
    provider, whole_trace, monkeypatch
):
    monkeypatch.delenv(CAPTURE_CONTENT)

    ask(provider)

    done = whole_trace.get_finished_spans()
    assert "rag.search" in {span.name for span in done}
    for span in done:
        assert "altitude" not in str(dict(span.attributes)).lower(), span.name
        assert "2 706" not in str(dict(span.attributes)), span.name
