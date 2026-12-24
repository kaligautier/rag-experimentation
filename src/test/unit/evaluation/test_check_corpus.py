"""Check the corpus control that runs before a suite, against a fake API."""

import runpy
import sys
from importlib import import_module
from pathlib import Path

import httpx
import pytest

API_URL = "http://127.0.0.1:8001"


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[4]))
    return import_module("eval.offline.check_corpus")


@pytest.fixture
def corpus(check):
    return [check.corpus_uri(path) for path in check.CORPUS_FILES]


def serve(monkeypatch, check, answer):
    """Answer every request with ``answer``; return the clients' options."""
    options = []
    client = httpx.Client

    def mocked(**kwargs):
        options.append(kwargs)
        return client(transport=httpx.MockTransport(answer), **kwargs)

    monkeypatch.setattr(check.httpx, "Client", mocked)
    return options


def documents(uris):
    """GET /rag/documents as the API answers it, page limit included."""

    def answer(request):
        assert request.url.path == "/rag/documents"
        limit = int(request.url.params.get("limit", 100))
        page = [{"title": uri, "uri": uri} for uri in uris[:limit]]
        return httpx.Response(
            200,
            json={"status": "success", "total": len(uris), "documents": page},
        )

    return answer


def should_name_the_documents_as_the_indexation_does(check, corpus):
    assert len(corpus) == 5
    assert corpus[0] == f"eval-corpus/{check.CORPUS_VERSION}/gr20.md"


def should_accept_exactly_the_evaluation_corpus(check, corpus, monkeypatch):
    options = serve(monkeypatch, check, documents(corpus[::-1]))
    assert check.corpus_problem(API_URL) is None
    assert options[0]["mounts"] == {API_URL: None}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda corpus: [], "it lists 0, missing 'eval-corpus/"),
        (lambda corpus: corpus[1:], "it lists 4, missing 'eval-corpus/"),
        (lambda corpus: [*corpus, "notes.md"], "it lists 6, unexpected 'notes.md'"),
        (lambda corpus: [*corpus, corpus[0]], "it lists 6, unexpected 'eval-corpus/"),
        (
            lambda corpus: [f"eval-corpus/2020-01-01/{n}.md" for n in range(5)],
            "it lists 5, unexpected 'eval-corpus/2020-01-01/0.md'",
        ),
        (lambda corpus: ["dev.md"] * 300, "it lists 300, unexpected 'dev.md'"),
    ],
)
def should_refuse_any_other_document_list(check, corpus, monkeypatch, change, reason):
    serve(monkeypatch, check, documents(change(corpus)))
    problem = check.corpus_problem(API_URL)
    assert API_URL in problem
    assert reason in problem
    assert "just eval-index" in problem


def should_say_that_no_api_answers(check, monkeypatch):
    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    serve(monkeypatch, check, refuse)
    problem = check.corpus_problem(API_URL)
    assert problem.startswith(f"No RAG API at {API_URL} (ConnectError)")


@pytest.mark.parametrize(
    ("response", "reason"),
    [
        (httpx.Response(503, json={"error_code": 5001}), "HTTP 503"),
        (httpx.Response(200, text="<html>"), "no document list"),
        (httpx.Response(200, json={"documents": [{}]}), "no document list"),
        (httpx.Response(200, json=[]), "no document list"),
    ],
)
def should_refuse_an_api_without_a_document_list(check, monkeypatch, response, reason):
    serve(monkeypatch, check, lambda request: response)
    assert reason in check.corpus_problem(API_URL)


def should_stop_the_suite_only_when_there_is_a_problem(check, corpus, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["check_corpus", API_URL])
    monkeypatch.delitem(sys.modules, check.__name__)

    def exit_code(uris):
        with monkeypatch.context() as patch:
            serve(patch, check, documents(uris))
            with pytest.raises(SystemExit) as stop:
                runpy.run_module(check.__name__, run_name="__main__")
        return stop.value.code

    assert exit_code(corpus) is None
    # Python prints a message on stderr and exits with status 1.
    assert "just eval-index" in exit_code([])
