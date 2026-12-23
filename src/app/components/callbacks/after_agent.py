"""Callback that runs after the agent."""

import logging

from google.adk.agents.callback_context import CallbackContext

logger = logging.getLogger(__name__)


def log_agent_end(callback_context: CallbackContext) -> None:
    """
    Log when agent execution completes.

    Args:
        callback_context: ADK callback context
    """
    agent_name = callback_context.agent_name
    logger.info(f"Agent '{agent_name}' execution completed")
