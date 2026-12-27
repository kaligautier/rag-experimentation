"""Check the HTTP agent provider: events read, passages kept, spans replayed."""

import json
import re
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.models.rag import AgentPassage

# As the agent's tool writes it: a renamed field must fail these tests.
PASSAGE = AgentPassage(
    document="GR20",
    section="/GR20/Caractéristiques",
    content="## Caractéristiques\n\n### Altitude\n- 2 706 m",
).model_dump(mode="json", exclude_none=True)


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    module = import_module("eval.provider")
    monkeypatch.setattr(module, "_tracer_provider_state", module._TracerProviderState())
    exporter = InMemorySpanExporter()
    monkeypatch.setattr(module, "OTLPSpanExporter", Mock(return_value=exporter))
    monkeypatch.setattr(module.trace, "set_tracer_provider", Mock())
    monkeypatch.setattr(
        module.trace,
        "get_tracer",
        lambda *args: module._tracer_provider_state.provider.get_tracer(*args),
    )
    module.spans = exporter
    yield module
    if module._tracer_provider_state.provider:
        module._tracer_provider_state.provider.shutdown()


def search_call(call_id="call_1", query="Query"):
    return {
        "content": {
            "role": "model",
            "parts": [
                {"text": "thinking", "thought": True},
                {
                    "functionCall": {
                        "id": call_id,
                        "name": "search_documents",
                        "args": {"query": query},
                    }
                },
            ],
        },
        "author": "rag_agent",
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 20,
            "totalTokenCount": 120,
            "cachedContentTokenCount": 10,
        },
    }


def search_response(
    call_id="call_1", results=None, status="success", result_count=None
):
    results = [PASSAGE] if results is None else results
    count = len(results) if result_count is None else result_count
    return {
        "content": {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": call_id,
                        "name": "search_documents",
                        "response": {
                            "status": status,
                            "result_count": count,
                            "results": results,
                        },
                    }
                }
            ],
        },
        "author": "rag_agent",
    }


def answer(text="Answer"):
    return {
        "content": {
            "role": "model",
            "parts": [{"text": "thinking", "thought": True}, {"text": text}],
        },
        "author": "rag_agent",
        "usageMetadata": {"promptTokenCount": 200, "totalTokenCount": 230},
    }


def api(monkeypatch, module, run, *, session=None):
    """Serve the ADK routes the provider calls; return the requests it sent."""
    requests = []

    def handler(request):
        requests.append(request)
        if request.method == "POST" and request.url.path.endswith("/sessions"):
            return httpx.Response(200, json={"id": "s"})
        if request.url.path == "/run":
            return run(request)
        return httpx.Response(200, json=session or {"events": []})

    client = httpx.Client

    def mocked(**kwargs):
        failed = []

        def per_client(request):
            # Like uvicorn, a connection that served a 500 is closed.
            if failed:
                raise httpx.RemoteProtocolError("connection closed", request=request)
            response = handler(request)
            if response.status_code >= 500:
                failed.append(response)
            return response

        return client(transport=httpx.MockTransport(per_client), **kwargs)

    monkeypatch.setattr(module.httpx, "Client", mocked)
    return requests


def should_send_the_question_to_run_in_a_new_session(provider, monkeypatch):
    events = [search_call(), search_response(), answer()]
    requests = api(
        monkeypatch, provider, lambda request: httpx.Response(200, json=events)
    )
    context = {
        "evaluationId": "eval-1",
        "testCaseId": "case-1",
        "vars": {"reference": "REFERENCE_ONLY"},
    }

    result = provider.call_api(
        "Question", {"config": {"api_url": "http://api.test"}}, context
    )

    assert result["output"] == "Answer"
    assert result["metadata"]["documents"] == [
        "[GR20 > Caractéristiques]\n" + PASSAGE["content"]
    ]
    assert result["metadata"]["searches"] == [{"call_id": "call_1", "query": "Query"}]
    assert result["metadata"]["sections"] == [
        "[GR20 > Caractéristiques]",
        "[GR20 > Caractéristiques > Altitude]",
    ]
    assert result["tokenUsage"] == {
        "total": 350,
        "prompt": 300,
        "completion": 20,
        "cached": 10,
    }
    session, run = requests
    assert str(session.url) == "http://api.test/apps/root/users/promptfoo-user/sessions"
    session_id = json.loads(session.content)["session_id"]
    assert re.fullmatch(r"rag-eval-1-case-1-[0-9a-f]{8}", session_id)
    body = json.loads(run.content)
    assert body["session_id"] == session_id
    assert body["new_message"] == {"role": "user", "parts": [{"text": "Question"}]}
    assert "REFERENCE_ONLY" not in str(body)


def should_let_an_answer_without_a_search_be_judged(provider, monkeypatch):
    api(monkeypatch, provider, lambda request: httpx.Response(200, json=[answer()]))

    result = provider.call_api("Question", {"config": {"require_search": False}}, {})

    assert result["output"] == "Answer"
    assert result["metadata"]["searches"] == []
    # Promptfoo refuses an empty context and would turn the case into an error.
    assert result["metadata"]["documents"] == [provider.NO_PASSAGE]


def should_replay_each_tool_call_as_a_span_under_the_case(provider, monkeypatch):
    events = [search_call(), search_response(), answer()]
    api(monkeypatch, provider, lambda request: httpx.Response(200, json=events))

    provider.call_api("Question", {}, {})

    spans = {span.name: span for span in provider.spans.get_finished_spans()}
    tool, case = spans["execute_tool search_documents"], spans[provider.PROVIDER_SPAN]
    assert tool.parent.span_id == case.context.span_id
    assert tool.attributes["gen_ai.tool.name"] == "search_documents"
    assert json.loads(tool.attributes["gen_ai.tool.call.arguments"]) == {
        "query": "Query"
    }


def should_mark_a_tool_call_refused_by_adk_as_a_failed_span(provider, monkeypatch):
    refused = {"error": "Invoking `search_documents()` failed"}
    response = search_response()
    part = response["content"]["parts"][0]["functionResponse"]
    part["response"] = refused
    api(
        monkeypatch,
        provider,
        lambda request: httpx.Response(200, json=[search_call(), response, answer()]),
    )

    provider.call_api("Question", {}, {})

    tool = provider.spans.get_finished_spans()[0]
    assert tool.name == "execute_tool search_documents"
    assert tool.status.status_code is provider.trace.StatusCode.ERROR


@pytest.mark.parametrize("response", [{"result": 4}, {"result": 4, "error": None}, 4])
def should_not_mark_a_completed_tool_call_as_failed(provider, response):
    provider._ensure_tracer_provider("http://one")
    provider._replay_tool_spans(
        [{"id": "c", "name": "calculate", "args": {}, "response": response}]
    )
    (tool,) = provider.spans.get_finished_spans()
    assert tool.status.status_code is provider.trace.StatusCode.UNSET


def should_open_a_new_session_for_each_call_of_a_case(provider):
    context = {"evaluationId": "e", "testCaseId": "t", "repeatIndex": 2}
    first, retry = provider._session_id(context), provider._session_id(context)
    assert re.fullmatch(r"rag-e-t-repeat-2-[0-9a-f]{8}", first)
    # `--retry-errors` and `--resume` send the same context again.
    assert first != retry


def should_require_a_search_only_when_configured(provider):
    with pytest.raises(ValueError):
        provider._capture_documents([])
    assert provider._capture_documents([], require_search=False) == {
        "documents": [],
        "searches": [],
        "sections": [],
    }
    assert provider._require_search({}) is True
    assert provider._require_search({"config": {"require_search": False}}) is False


def should_accept_a_completed_empty_search(provider):
    calls = provider._tool_calls([search_call(), search_response(results=[])])
    assert provider._capture_documents(calls)["documents"] == []


def should_keep_a_passage_without_a_section(provider):
    passage = {"document": "Notes", "content": "Text."}
    calls = provider._tool_calls([search_call(), search_response(results=[passage])])
    captured = provider._capture_documents(calls)
    assert captured["documents"] == ["Text."]
    assert captured["sections"] == []


def should_ignore_tool_calls_other_than_search(provider):
    calls = [{"id": "c", "name": "calculate", "args": {}, "response": {"result": 4}}]
    assert provider._capture_documents(calls, require_search=False)["searches"] == []


@pytest.mark.parametrize(
    "events",
    [
        [search_call()],
        [search_call(), search_response(), search_response()],
    ],
)
def should_reject_a_tool_call_without_exactly_one_response(provider, events):
    with pytest.raises(ValueError):
        provider._tool_calls(events)


@pytest.mark.parametrize(
    ("events", "reason"),
    [
        ([search_response()], "Missing completed search"),
        ([search_call(), search_response(status="error")], "failed search result"),
        ([search_call(query=" "), search_response()], "Missing search query"),
        ([search_call(), search_response(result_count=9)], "Incomplete"),
        (
            [search_call(), search_response(results=[{"content": "no document"}])],
            "Invalid passage",
        ),
        (
            [search_call(), search_response(results=[{**PASSAGE, "content": " "}])],
            "Invalid passage",
        ),
    ],
)
def should_reject_missing_or_invalid_search_evidence(provider, events, reason):
    calls = provider._tool_calls(events)
    with pytest.raises(ValueError, match=reason):
        provider._capture_documents(calls)


@pytest.mark.parametrize(
    "events",
    [[], [search_call()], [{"errorCode": "MALFORMED_FUNCTION_CALL"}, answer()]],
)
def should_reject_a_missing_or_failed_answer(provider, events):
    with pytest.raises(provider.AgentReplyError):
        provider._final_text(events)


def should_ignore_partial_and_thought_text(provider):
    partial = {**answer("Partial"), "partial": True}
    thought = {"content": {"parts": [{"text": "hidden", "thought": True}]}}
    assert provider._final_text([answer(), partial, thought]) == "Answer"


def should_report_the_cause_the_session_recorded_for_a_failed_run(
    provider, monkeypatch
):
    session = {"events": [answer(), {"errorCode": "ContextWindowExceededError"}]}
    requests = api(
        monkeypatch,
        provider,
        lambda request: httpx.Response(500, json={"error_code": "GENERIC_ERROR"}),
        session=session,
    )
    assert provider.call_api("Question", {}, {}) == {
        "error": "API returned HTTP 500 (ContextWindowExceededError)"
    }
    opened, _, lookup = requests
    session_id = json.loads(opened.content)["session_id"]
    assert lookup.url.path == f"{opened.url.path}/{session_id}"


def should_reach_the_local_api_without_a_proxy(provider, monkeypatch):
    api(monkeypatch, provider, lambda request: httpx.Response(500))
    client, mounts = provider.httpx.Client, []

    def recorded(**kwargs):
        mounts.append(kwargs.get("mounts"))
        return client(**kwargs)

    monkeypatch.setattr(provider.httpx, "Client", recorded)
    url = "http://127.0.0.1:8001"

    provider.call_api("Question", {"config": {"api_url": url}}, {})

    # The run, then the lookup of its error.
    assert mounts == [{url: None}, {url: None}]


def should_report_why_a_successful_run_gave_no_answer(provider, monkeypatch):
    events = [search_call(), search_response(), {"errorCode": "MAX_TOKENS"}]
    api(monkeypatch, provider, lambda request: httpx.Response(200, json=events))
    assert provider.call_api("Question", {}, {}) == {"error": "ADK MAX_TOKENS"}


def should_report_a_failure_without_its_raw_message(provider, monkeypatch):
    monkeypatch.setattr(
        provider, "_run_case", Mock(side_effect=RuntimeError("secret detail"))
    )
    assert provider.call_api("Question", {}, {}) == {
        "error": "Agent evaluation failed (RuntimeError)"
    }


def should_reuse_exporter_and_refuse_endpoint_switch(provider, caplog):
    first = provider._ensure_tracer_provider("http://one")
    assert provider._ensure_tracer_provider("http://two") is first
    assert "ignoring http://two" in caplog.text


@pytest.mark.asyncio
async def should_release_embeddings_client_and_database_after_each_call(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    lifecycle = import_module("eval.lifecycle")
    client = SimpleNamespace(close=AsyncMock(side_effect=RuntimeError("closed")))
    close_db = AsyncMock()
    monkeypatch.setattr(lifecycle, "get_embeddings_client", lambda: client)
    monkeypatch.setattr(lifecycle, "close_db", close_db)

    with pytest.raises(RuntimeError):
        await lifecycle.release_loop_resources()

    client.close.assert_awaited_once()
    close_db.assert_awaited_once()


def should_keep_trace_assertions_on_the_provider_span(provider):
    for suite in ("generation", "abstention"):
        config = Path(__file__).resolve().parents[4] / "eval" / "offline" / suite
        text = (config / "promptfooconfig.yaml").read_text(encoding="utf-8")
        assert f"pattern: {provider.PROVIDER_SPAN}" in text
