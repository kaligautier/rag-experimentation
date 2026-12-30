"""ADK tools for arithmetic and the current time."""

import logging
from contextlib import suppress

from google.adk.tools import ToolContext
from google.adk.tools.function_tool import FunctionTool

from app.components.tools.custom._errors import tool_error_result
from app.services.calculator_service import Operation, calculator_client
from app.services.time_service import time_client
from app.utils.error import InvalidInputError
from app.utils.tool_message import ToolAction

logger = logging.getLogger(__name__)


def calculate(
    operation: Operation,
    a: float,
    b: float,
    tool_context: ToolContext,
) -> dict:
    """
    Compute one arithmetic operation on two numbers.

    Args:
        operation: "add", "subtract", "multiply" or "divide"
        a: First number
        b: Second number

    Returns:
        dict: The result, or an error with status "error"
    """
    # ADK passes an ``Operation`` member, or the raw string when the model sent an
    # operation that does not exist. Errors are returned, not raised: the agent can
    # correct its call. They repeat only what was checked, because they are logged and
    # a model can send a text of the question instead of an operation or a number.
    try:
        operation = Operation(operation)
    except ValueError:
        known = ", ".join(known.value for known in Operation)
        error = InvalidInputError(f"Unknown operation; use one of: {known}")
        return tool_error_result(error, ToolAction.CALCULATE, logger)
    logger.info(f"Calculate tool called: {operation.value}")

    try:
        return calculator_client.calculate(operation, _read_number(a), _read_number(b))
    except InvalidInputError as error:
        return tool_error_result(error, ToolAction.CALCULATE, logger)
    except ValueError as e:
        details = {"operation": operation.value, "a": a, "b": b}
        error = InvalidInputError(str(e), details=details)
        return tool_error_result(error, ToolAction.CALCULATE, logger)


def _read_number(value: float) -> float:
    """Read "10" as 10: ADK passes what the model sent without checking its type.

    Any other value stays as it is: the service refuses it.
    """
    if isinstance(value, str):
        with suppress(ValueError):
            return float(value)
    return value


def get_current_time(
    timezone: str | None = None,
    tool_context: ToolContext | None = None,
) -> dict:
    """
    Get the current date and time.

    Args:
        timezone: IANA name such as "Asia/Tokyo"; leave it out for UTC
        tool_context: ADK tool context (optional)

    Returns:
        dict: The time in that timezone, or an error with status "error"
    """
    logger.info(f"Get current time tool called: {timezone or 'UTC'}")

    try:
        return time_client.get_current_time_info(timezone)
    except InvalidInputError as error:
        # Returned, not raised: the agent can correct the name or explain the error.
        return tool_error_result(error, ToolAction.GET_CURRENT_TIME, logger)


# ADK Tool definitions
calculate_tool = FunctionTool(
    func=calculate,
)

get_current_time_tool = FunctionTool(
    func=get_current_time,
)
