"""
The agent that answers questions from the indexed documents.

ADK serves ``root_agent``, a workflow with a single node: ``assistant_agent``.
"""

import logging

from google.adk import Workflow
from google.adk.agents import LlmAgent

from app.adapters.llm.agent_model import create_agent_model
from app.components.callbacks.after_agent import log_agent_end
from app.components.callbacks.before_agent import log_agent_start
from app.components.callbacks.tool_callbacks import log_after_tool, log_before_tool
from app.components.tools.custom.create_domain import create_domain_tool
from app.components.tools.custom.example_tool import (
    calculate_tool,
    get_current_time_tool,
)
from app.components.tools.custom.index_document import index_document_tool
from app.components.tools.custom.list_documents import list_documents
from app.components.tools.custom.list_domains import list_domains
from app.components.tools.custom.search_documents import search_documents
from app.config.constants import SINGLE_AGENT_DESCRIPTION, SINGLE_AGENT_INSTRUCTION
from app.config.settings import settings

logger = logging.getLogger(__name__)

assistant_agent = LlmAgent(
    name=settings.AGENT_NAME,
    model=create_agent_model(),
    mode="single_turn",
    description=SINGLE_AGENT_DESCRIPTION,
    instruction=SINGLE_AGENT_INSTRUCTION,
    tools=[
        # The abstention evaluation expects these two for questions that need no
        # search: see eval/offline/datasets/unanswerable.yaml.
        calculate_tool,
        get_current_time_tool,
        create_domain_tool,
        index_document_tool,
        list_documents,
        list_domains,
        search_documents,
    ],
    before_agent_callback=log_agent_start,  # Log when agent starts
    after_agent_callback=log_agent_end,  # Log when agent completes
    before_tool_callback=log_before_tool,  # Log before each tool call
    after_tool_callback=log_after_tool,  # Log after each tool call
)

# CAUTION: this variable should always be called `root_agent` to be discovered by ADK.
# Keep the ADK 2.0 workflow as the composition root; add nodes and edges here as
# the application grows instead of coupling the API to individual agents.
root_agent = Workflow(
    name=settings.AGENT_NAME,
    edges=[("START", assistant_agent)],
)
