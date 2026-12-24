"""Promptfoo provider that asks the running API's agent, over HTTP, one question.

Each case opens its own ADK session (``POST /apps/{app}/users/{user}/sessions/{id}``)
and sends the question to ``POST /run``, as any client would. The events it returns
carry the answer, the agent's ``search_documents`` calls with their passages, and the
token usage. The search calls are replayed as OpenTelemetry tool spans under the
case's trace, so Promptfoo's trajectory assertions see what the agent did.

The API must run on the evaluation database: each suite starts its own, unless
``RAG_EVAL_API_URL`` names one that is already running.
"""

import json
import logging
import os
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator
from uuid import uuid4

import httpx
from opentelemetry import context as otel_context
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.propagate import extract
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from eval.proxies import direct_mounts
from eval.sections import chunk_section_parts, covered_section_labels, section_label

APP_NAME = "root"
DEFAULT_USER_ID = "promptfoo-user"
DEFAULT_API_URL = "http://127.0.0.1:8001"
DEFAULT_OTLP_ENDPOINT = "http://localhost:4318"
DEFAULT_TIMEOUT_SECONDS = 180.0
PROVIDER_SPAN = "rag_http_provider"
SEARCH_TOOL = "search_documents"

_logger = logging.getLogger(__name__)


class AgentReplyError(RuntimeError):
    """The run ended without an answer: an ADK error code or a fixed text."""


class AgentRunError(RuntimeError):
    """POST /run failed; ``cause`` is the error code the session recorded, if any."""

    def __init__(self, status_code: int, cause: str | None):
        super().__init__(
            f"API returned HTTP {status_code}" + (f" ({cause})" if cause else "")
        )


@dataclass
class _TracerProviderState:
    provider: TracerProvider | None = None
    otlp_endpoint: str | None = None


_tracer_provider_state = _TracerProviderState()


def _config(options: dict[str, Any]) -> dict[str, Any]:
    return options.get("config", {})


def _api_url(options: dict[str, Any]) -> str:
    url = _config(options).get("api_url") or os.environ.get("RAG_EVAL_API_URL")
    return str(url or DEFAULT_API_URL).rstrip("/")


def _otlp_endpoint(options: dict[str, Any]) -> str:
    return str(_config(options).get("otlp_endpoint") or DEFAULT_OTLP_ENDPOINT)


def _timeout(options: dict[str, Any]) -> float:
    milliseconds = _config(options).get("timeout")
    return milliseconds / 1000 if milliseconds else DEFAULT_TIMEOUT_SECONDS


def _require_search(options: dict[str, Any]) -> bool:
    """Answerable suites fail without a search; abstention cases may skip it."""
    return _config(options).get("require_search", True) is not False


def _ensure_tracer_provider(otlp_endpoint: str) -> TracerProvider:
    """Install, once, a TracerProvider that exports to Promptfoo's OTLP receiver.

    OpenTelemetry's global provider is set-once, so a later endpoint is refused
    rather than stacking a second exporter that would send every span twice.
    """
    if _tracer_provider_state.provider is not None:
        if _tracer_provider_state.otlp_endpoint != otlp_endpoint:
            _logger.warning(
                "TracerProvider already configured for %s; ignoring %s",
                _tracer_provider_state.otlp_endpoint,
                otlp_endpoint,
            )
        return _tracer_provider_state.provider

    exporter = OTLPSpanExporter(endpoint=f"{otlp_endpoint.rstrip('/')}/v1/traces")
    provider = TracerProvider(resource=Resource.create({"service.name": "rag-eval"}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    _tracer_provider_state.provider = provider
    _tracer_provider_state.otlp_endpoint = otlp_endpoint
    return provider


@contextmanager
def _provider_span(context: dict[str, Any], otlp_endpoint: str) -> Iterator[None]:
    """One span per case, child of the trace Promptfoo opened for it."""
    provider = _ensure_tracer_provider(otlp_endpoint)
    parent_context = extract({"traceparent": context.get("traceparent", "")})
    token = otel_context.attach(parent_context)
    try:
        with trace.get_tracer("rag.eval").start_as_current_span(
            PROVIDER_SPAN,
            attributes={
                "promptfoo.eval.id": str(context.get("evaluationId") or ""),
                "promptfoo.test.id": str(context.get("testCaseId") or ""),
            },
        ):
            yield
    finally:
        otel_context.detach(token)
        provider.force_flush()


def _client(options: dict[str, Any]) -> httpx.Client:
    url = _api_url(options)
    return httpx.Client(
        base_url=url, timeout=_timeout(options), mounts=direct_mounts(url)
    )


def _session_id(context: dict[str, Any]) -> str:
    """Unique for each call, because ADK opens a session ID only once.

    ``--retry-errors`` and ``--resume`` run a case again with the same context.
    """
    evaluation_id = context.get("evaluationId", "local-eval")
    test_case_id = context.get("testCaseId", "default-test")
    repeat_index = context.get("repeatIndex")
    suffix = "" if repeat_index is None else f"-repeat-{repeat_index}"
    return f"rag-{evaluation_id}-{test_case_id}{suffix}-{uuid4().hex[:8]}"


def _final_text(events: list[dict]) -> str:
    """The agent's last non-partial text, after refusing any failed event."""
    for event in events:
        if event.get("errorCode"):
            raise AgentReplyError(f"ADK {event['errorCode']}")
    for event in reversed(events):
        if event.get("partial") or event.get("author") == "user":
            continue
        parts = (event.get("content") or {}).get("parts") or []
        if any("functionCall" in part for part in parts):
            continue
        text = "".join(
            part.get("text") or "" for part in parts if not part.get("thought")
        )
        if text.strip():
            return text.strip()
    raise AgentReplyError("ADK returned no final model response")


def _token_usage(events: list[dict]) -> dict[str, int]:
    """Sum the token usage the API reports for the agent's model calls."""
    keys = {
        "total": "totalTokenCount",
        "prompt": "promptTokenCount",
        "completion": "candidatesTokenCount",
        "cached": "cachedContentTokenCount",
    }
    usage = dict.fromkeys(keys, 0)
    for event in events:
        meta = event.get("usageMetadata") or {}
        for name, key in keys.items():
            usage[name] += meta.get(key) or 0
    return usage


def _parts(events: list[dict], kind: str) -> list[dict]:
    return [
        part[kind]
        for event in events
        for part in (event.get("content") or {}).get("parts") or []
        if kind in part
    ]


def _passage_for_judge(content: str, metadata: dict) -> str:
    """Passage as the judge reads it: its heading path, then its text.

    The agent sees each hit's heading metadata; without it a judge reads
    "17 refuges" without knowing which trail the section is about.
    """
    parts = chunk_section_parts(metadata)
    return f"{section_label(parts)}\n{content}" if parts else content


def _tool_calls(events: list[dict]) -> list[dict]:
    """Every tool call with its arguments and response, in call order."""
    responses = {}
    for response in _parts(events, "functionResponse"):
        call_id = response.get("id")
        if not isinstance(call_id, str) or call_id in responses:
            raise ValueError("Invalid or repeated tool response ID")
        responses[call_id] = response.get("response")
    calls = []
    for call in _parts(events, "functionCall"):
        call_id = call.get("id")
        if not isinstance(call_id, str) or call_id not in responses:
            raise ValueError("Tool call without its response")
        calls.append(
            {
                "id": call_id,
                "name": call.get("name"),
                "args": call.get("args") or {},
                "response": responses[call_id],
            }
        )
    return calls


def _search_query(call: dict) -> str:
    query = call["args"].get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Missing search query")
    return query


def _search_hits(response: Any) -> list[dict]:
    """The passages of a successful search, after checking that none is missing."""
    if not isinstance(response, dict) or response.get("status") != "success":
        raise ValueError("Missing or failed search result")
    results, count = response.get("results"), response.get("result_count")
    if not isinstance(results, list) or type(count) is not int:
        raise ValueError("Incomplete search results")
    if count != len(results):
        raise ValueError("Incomplete search results")
    if not all(map(_is_passage, results)):
        raise ValueError("Invalid passage")
    return results


def _is_passage(hit: Any) -> bool:
    return isinstance(hit, dict) and all(
        isinstance(hit.get(key), str) and hit[key].strip()
        for key in ("document_id", "chunk_id", "content")
    )


def _capture_documents(calls: list[dict], *, require_search: bool = True) -> dict:
    """Passages, searches and covered sections of the agent's completed searches."""
    searches, documents, sections = [], [], []
    for call in calls:
        if call["name"] != SEARCH_TOOL:
            continue
        searches.append({"call_id": call["id"], "query": _search_query(call)})
        for hit in _search_hits(call["response"]):
            metadata = hit.get("metadata")
            metadata = metadata if isinstance(metadata, dict) else {}
            documents.append(_passage_for_judge(hit["content"], metadata))
            sections += covered_section_labels(hit["content"], metadata)
    if require_search and not searches:
        raise ValueError("Missing completed search")
    return {
        "documents": documents,
        "searches": searches,
        # Each section once, in the order the agent read them.
        "sections": list(dict.fromkeys(sections)),
    }


def _replay_tool_spans(calls: list[dict]) -> None:
    """One child span per tool call, so trajectory assertions can count them."""
    tracer = trace.get_tracer("rag.eval")
    for call in calls:
        with tracer.start_as_current_span(f"execute_tool {call['name']}") as span:
            span.set_attributes(
                {
                    "gen_ai.tool.name": str(call["name"]),
                    "gen_ai.tool.call.id": call["id"],
                    "gen_ai.tool.call.arguments": json.dumps(call["args"]),
                }
            )
            response = call["response"]
            # The application's tools answer a status; ADK answers an ``error`` alone
            # for a call it refuses (unknown tool, missing argument).
            if isinstance(response, dict) and (
                response.get("error") or response.get("status") == "error"
            ):
                span.set_status(trace.StatusCode.ERROR)


def _recorded_error(options: dict[str, Any], session_path: str) -> str | None:
    """The run's error code: a 500 body hides it, the stored session keeps it.

    A new client, because the server closes the connection that served the 500.
    """
    try:
        with _client(options) as client:
            response = client.get(session_path)
        response.raise_for_status()
        events = response.json().get("events") or []
    except (httpx.HTTPError, ValueError, AttributeError):
        return None
    codes = [event.get("errorCode") for event in events if event.get("errorCode")]
    return str(codes[-1]) if codes else None


def _ask_agent(prompt: str, options: dict[str, Any], session_id: str) -> list[dict]:
    """Open the case's session, then send the question to POST /run."""
    user_id = str(_config(options).get("user_id") or DEFAULT_USER_ID)
    sessions = f"/apps/{APP_NAME}/users/{user_id}/sessions"
    # One client per case: after a failed run the server may drop a kept-alive
    # connection, which would fail the next case.
    with _client(options) as client:
        client.post(sessions, json={"session_id": session_id}).raise_for_status()
        response = client.post(
            "/run",
            json={
                "app_name": APP_NAME,
                "user_id": user_id,
                "session_id": session_id,
                "new_message": {"role": "user", "parts": [{"text": prompt}]},
            },
        )
    if response.is_error:
        cause = _recorded_error(options, f"{sessions}/{session_id}")
        raise AgentRunError(response.status_code, cause)
    events = response.json()
    if not isinstance(events, list):
        raise ValueError("POST /run did not return an event list")
    return events


def _run_case(prompt: str, options: dict[str, Any], context: dict[str, Any]) -> dict:
    events = _ask_agent(prompt, options, _session_id(context))
    calls = _tool_calls(events)
    _replay_tool_spans(calls)
    return {
        "output": _final_text(events),
        "metadata": {
            **_capture_documents(calls, require_search=_require_search(options)),
            "event_count": len(events),
        },
        "tokenUsage": _token_usage(events),
    }


def call_api(prompt, options, context):
    """Ask the agent one question; the reference never leaves the dataset."""
    try:
        with _provider_span(context, _otlp_endpoint(options)):
            return _run_case(prompt, options, context)
    except (AgentRunError, AgentReplyError) as error:
        return {"error": str(error)}
    except httpx.HTTPStatusError as error:
        return {"error": f"API returned HTTP {error.response.status_code}"}
    except Exception as error:
        return {"error": f"Agent evaluation failed ({type(error).__name__})"}
