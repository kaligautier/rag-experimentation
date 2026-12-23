"""Application constants."""

from app.instructions.instructions_manager import InstructionsManager

instructions_manager = InstructionsManager()

SINGLE_AGENT_DESCRIPTION = """
Agent that answers questions from the indexed documents.
"""

SINGLE_AGENT_INSTRUCTION = instructions_manager.get_instructions("agent_instruction")
