"""Application constants."""

from app.instructions.loader import load_instructions

SINGLE_AGENT_DESCRIPTION = """
Agent that answers questions from the indexed documents.
"""

SINGLE_AGENT_INSTRUCTION = load_instructions("agent_instruction")
