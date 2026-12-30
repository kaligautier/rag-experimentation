"""Spans of the steps that ADK does not trace itself.

ADK traces the agent, its tools and the agent's model, and nothing else. These spans
join the trace of the question being answered, so the Trace tab of /dev-ui shows them.
The services use this module: it must not import ADK.
"""

from collections.abc import Generator, Mapping
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.trace import Span, StatusCode

type AttributeValue = str | bool | int | float

tracer = trace.get_tracer("app")


@contextmanager
def traced(
    name: str, attributes: Mapping[str, AttributeValue] | None = None
) -> Generator[Span]:
    """Run a block in a span, child of the current one.

    A failure is recorded by its type only: its message can quote a question or a key.
    The attributes must not hold them either.
    """
    with tracer.start_as_current_span(
        name,
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        # A step that takes too long is cancelled, which is not an Exception.
        except BaseException as error:
            span.set_attribute("error.type", type(error).__name__)
            span.set_status(StatusCode.ERROR)
            raise


@contextmanager
def model_call_span(operation: str, model: str) -> Generator[Span]:
    """Trace one call to a model, named as OpenTelemetry names those of ADK."""
    attributes = {"gen_ai.operation.name": operation, "gen_ai.request.model": model}
    with traced(f"{operation} {model}", attributes) as span:
        yield span
