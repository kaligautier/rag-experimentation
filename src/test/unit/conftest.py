"""Pytest configuration and shared fixtures for unit tests."""

from unittest.mock import MagicMock

import pytest
from google.adk.tools import ToolContext
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.utils import tracing


@pytest.fixture
def mock_tool_context():
    """Mock ToolContext for testing ADK tools."""
    context = MagicMock(spec=ToolContext)
    context.state = {}
    return context


@pytest.fixture
def spans(monkeypatch):
    """What the application traces, without the process-wide provider."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "tracer", provider.get_tracer("test"))
    return exporter
