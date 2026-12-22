"""ADK tool wrappers for custom Python functions."""

import logging
from typing import Optional

from google.adk.tools import ToolContext
from google.adk.tools.function_tool import FunctionTool

from app.components.tools.custom._errors import tool_error_result
from app.services.calculator_service import Operation, calculator_client
from app.services.time_service import time_client
from app.utils.error import ToolExecutionError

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
        return calculator_client.calculate(Operation(operation), a, b)
    except ValueError as e:
        # Returned, not raised: the agent can correct its call or explain the error.
        error = ToolExecutionError(
            message=str(e), details={"operation": name, "a": a, "b": b}
        )
        return tool_error_result(error, "Calculation", logger)


def get_current_time(
    timezone: Optional[str] = None,
    tool_context: ToolContext | None = None,
) -> dict:
    """
    ADK tool wrapper for time service.

    Args:
        timezone: Optional timezone name
        tool_context: ADK tool context (optional)

    Returns:
        dict: Current time information from service
    """
    logger.info(f"Get current time tool called: {timezone or 'UTC'}")

    # Call business logic client
    result = time_client.get_current_time_info(timezone)
    return result


# ADK Tool definitions
calculate_tool = FunctionTool(
    func=calculate,
)

get_current_time_tool = FunctionTool(
    func=get_current_time,
)
