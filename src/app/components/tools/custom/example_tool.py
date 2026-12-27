"""ADK tools for arithmetic and the current time."""

import logging
import sys
from contextlib import suppress
from typing import Optional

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
    # ADK passes an ``Operation`` member, or the raw string when the model sent
    # an operation that does not exist. Logs and error details carry the value.
    name = operation.value if isinstance(operation, Operation) else operation
    logger.info(f"Calculate tool called: {name}({a}, {b})")

    try:
        return calculator_client.calculate(
            Operation(operation), _number("a", a), _number("b", b)
        )
    except ValueError as e:
        # Returned, not raised: the agent can correct its call or explain the error.
        error = InvalidInputError(str(e), details={"operation": name, "a": a, "b": b})
        return tool_error_result(error, ToolAction.CALCULATE, logger)


def _number(name: str, value: object) -> float:
    """Read "10" as 10: ADK passes what the model sent without checking its type."""
    if isinstance(value, str):
        with suppress(ValueError):
            value = float(value)
    # A NaN fails this comparison too.
    if isinstance(value, int | float) and abs(value) <= sys.float_info.max:
        return value
    raise ValueError(f"{name} is not a finite number: {value!r}")


def get_current_time(
    timezone: Optional[str] = None,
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
