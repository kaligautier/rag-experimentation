"""The spans that the application adds to those of ADK."""

import subprocess
import sys

import pytest

from app.utils.tracing import model_call_span, traced


def should_nest_the_steps_with_their_attributes(spans):
    with traced("search", {"top_k": 5}) as span:
        span.set_attribute("result_count", 2)
        with model_call_span("embeddings", "embeddinggemma-2"):
            pass

    call, search = spans.get_finished_spans()
    assert (search.name, dict(search.attributes)) == (
        "search",
        {"top_k": 5, "result_count": 2},
    )
    assert call.name == "embeddings embeddinggemma-2"
    assert call.parent.span_id == search.context.span_id


@pytest.mark.parametrize("error", [ValueError("a secret"), KeyboardInterrupt()])
def should_only_record_the_type_of_a_failure(spans, error):
    with pytest.raises(type(error)), traced("search"):
        raise error

    [span] = spans.get_finished_spans()
    assert span.attributes["error.type"] == type(error).__name__
    assert "a secret" not in span.to_json()


def should_not_load_adk_for_the_services():
    # The lint only sees direct imports, and the services import this module.
    code = "import sys, app.utils.tracing; sys.exit('google.adk' in sys.modules)"

    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
