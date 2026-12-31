"""Callbacks that run before and after every tool call of the agent."""

import logging
from typing import Any

from google.adk.tools import BaseTool, ToolContext

logger = logging.getLogger(__name__)


def log_before_tool(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext
) -> dict | None:
    """
    Log before tool execution.

    Args:
        tool: The tool being called
        args: Tool arguments
        tool_context: Tool execution context

    Returns:
        None: Proceed with tool execution
        dict: Skip execution and return this dict as result
    """
    # Names only: the values hold the user's questions and documents.
    logger.info("Tool '%s' called with arguments: %s", tool.name, ", ".join(args))
    return None  # Proceed with execution


def log_after_tool(
    tool: BaseTool, args: dict[str, Any], tool_context: ToolContext, tool_response: dict
) -> dict | None:
    """
    Log after tool execution.

    Args:
        tool: The tool that was called
        args: Tool arguments
        tool_context: Tool execution context
        tool_response: Tool response

    Returns:
        None: Use original response
        dict: Replace the tool response with this dict
    """
    logger.info("Tool '%s' completed", tool.name)
    return None  # Use original response
