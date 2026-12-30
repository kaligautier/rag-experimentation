"""Calculator service - Business logic for mathematical operations."""

import logging
import math
from enum import Enum

from app.utils.error import InvalidInputError

logger = logging.getLogger(__name__)


class Operation(str, Enum):
    """Supported mathematical operations."""

    ADD = "add"
    SUBTRACT = "subtract"
    MULTIPLY = "multiply"
    DIVIDE = "divide"


def _is_finite(value: float) -> bool:
    try:
        return math.isfinite(value)
    except OverflowError:  # an integer that no float can hold
        return False


def _require_number(name: str, value: object) -> None:
    """Refuse what the operators would accept without computing: "x" * 10**10.

    The value comes from a model, which can ignore the declared type. The error names
    the type only: the value can be a text of the question.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        kind = type(value).__name__
        raise InvalidInputError(
            f"'{name}' must be a number, not {kind}",
            details={"argument": name, "type": kind},
        )
    if not _is_finite(value):
        raise InvalidInputError(
            f"'{name}' is not a finite number, or is too large",
            details={"argument": name},
        )


class CalculatorClient:
    """Calculator client for mathematical operations."""

    def add(self, a: float, b: float) -> float:
        """Add two numbers."""
        return a + b

    def subtract(self, a: float, b: float) -> float:
        """Subtract b from a."""
        return a - b

    def multiply(self, a: float, b: float) -> float:
        """Multiply two numbers."""
        return a * b

    def divide(self, a: float, b: float) -> float:
        """
        Divide a by b.

        Args:
            a: Numerator
            b: Denominator

        Returns:
            Result of division

        Raises:
            ValueError: If b is zero
        """
        if b == 0:
            raise ValueError("Division by zero is not allowed")
        return a / b

    def calculate(self, operation: Operation, a: float, b: float) -> dict:
        """
        Perform mathematical calculation.

        This is the core business logic method.

        Args:
            operation: Operation to perform (Operation enum)
            a: First number
            b: Second number

        Returns:
            dict: Calculation result with operation details

        Raises:
            InvalidInputError: If a or b is not a finite number
            ValueError: If operation fails
        """
        _require_number("a", a)
        _require_number("b", b)
        logger.debug(f"Calculating: {operation.value}({a}, {b})")

        # Map operations to methods
        operations = {
            Operation.ADD: self.add,
            Operation.SUBTRACT: self.subtract,
            Operation.MULTIPLY: self.multiply,
            Operation.DIVIDE: self.divide,
        }

        # Execute operation
        try:
            result = operations[operation](a, b)
            if isinstance(result, float) and not math.isfinite(result):
                raise ValueError("The result is too large")
        except ValueError as e:
            # Re-raise with operation context
            raise ValueError(f"Operation '{operation.value}' failed: {e}") from e

        return {
            "operation": operation.value,
            "a": a,
            "b": b,
            "result": result,
        }


# Singleton instance for convenience
calculator_client = CalculatorClient()
