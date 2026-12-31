"""Unit tests for custom ADK tools."""

from unittest.mock import patch

import pytest

from app.components.tools.custom.example_tool import calculate, get_current_time
from app.services.calculator_service import Operation


class TestCalculateTool:
    """Tests for calculate ADK tool."""

    def should_perform_addition(self, mock_tool_context):
        """Test calculate tool with addition operation."""
        result = calculate(Operation.ADD, 5, 3, mock_tool_context)

        assert result["operation"] == "add"
        assert result["a"] == 5
        assert result["b"] == 3
        assert result["result"] == 8

    def should_perform_subtraction(self, mock_tool_context):
        """Test calculate tool with subtraction operation."""
        result = calculate(Operation.SUBTRACT, 10, 3, mock_tool_context)

        assert result["operation"] == "subtract"
        assert result["result"] == 7

    def should_perform_multiplication(self, mock_tool_context):
        """Test calculate tool with multiplication operation."""
        result = calculate(Operation.MULTIPLY, 5, 3, mock_tool_context)

        assert result["operation"] == "multiply"
        assert result["result"] == 15

    def should_perform_division(self, mock_tool_context):
        """Test calculate tool with division operation."""
        result = calculate(Operation.DIVIDE, 10, 2, mock_tool_context)

        assert result["operation"] == "divide"
        assert result["result"] == 5

    def should_return_an_error_the_agent_can_read_on_division_by_zero(
        self, mock_tool_context
    ):
        result = calculate(Operation.DIVIDE, 10, 0, mock_tool_context)

        assert result["status"] == "error"
        assert result["error_code"] == "INVALID_INPUT"
        assert result["error"] == (
            "Operation 'divide' failed: Division by zero is not allowed"
        )
        assert result["details"] == {"operation": "divide", "a": 10, "b": 0}

    def should_describe_the_operations_by_the_values_it_accepts(self):
        """Models copy the names they read in the description."""
        for operation in Operation:
            assert f'"{operation.value}"' in calculate.__doc__
        assert "Operation." not in calculate.__doc__

    def should_accept_string_operation_and_convert_to_enum(self, mock_tool_context):
        """Test calculate accepts string operation."""
        # Tool should convert string to Operation enum
        result = calculate(Operation.ADD, 5, 3, mock_tool_context)

        assert result["operation"] == "add"

    def should_handle_float_numbers(self, mock_tool_context):
        """Test calculate with float numbers."""
        result = calculate(Operation.ADD, 2.5, 3.7, mock_tool_context)

        assert result["result"] == pytest.approx(6.2)

    def should_call_calculator_service(self, mock_tool_context):
        """Test tool delegates to calculator service."""
        with patch(
            "app.components.tools.custom.example_tool.calculator_client"
        ) as mock_client:
            mock_client.calculate.return_value = {"result": 42}

            calculate(Operation.ADD, 1, 1, mock_tool_context)

            mock_client.calculate.assert_called_once()

    async def should_log_and_report_the_operation_as_adk_passes_it(
        self, mock_tool_context, caplog
    ):
        import logging

        from app.components.tools.custom.example_tool import calculate_tool

        # Through ADK, as the model calls it: the operation arrives as a string
        # and ADK 2.14 hands the function an ``Operation`` member.
        with caplog.at_level(logging.INFO):
            result = await calculate_tool.run_async(
                args={"operation": "add", "a": 1, "b": 2},
                tool_context=mock_tool_context,
            )
            error = await calculate_tool.run_async(
                args={"operation": "divide", "a": 1, "b": 0},
                tool_context=mock_tool_context,
            )

        assert result["result"] == 3
        assert type(error["details"]["operation"]) is str
        assert error["details"]["operation"] == "divide"
        assert [
            record.getMessage()
            for record in caplog.records
            if record.name == "app.components.tools.custom.example_tool"
            and record.levelno == logging.INFO
        ] == ["Calculate tool called: add", "Calculate tool called: divide"]

    async def should_read_the_numbers_that_the_model_sends_as_strings(
        self, mock_tool_context
    ):
        from app.components.tools.custom.example_tool import calculate_tool

        result = await calculate_tool.run_async(
            args={"operation": "multiply", "a": "10", "b": " 2.5 "},
            tool_context=mock_tool_context,
        )

        assert (result["a"], result["b"], result["result"]) == (10, 2.5, 25)

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ("ten", "'b' must be a number, not str"),
            ("", "'b' must be a number, not str"),
            (None, "'b' must be a number, not NoneType"),
            ([1], "'b' must be a number, not list"),
            ("nan", "'b' is not a finite number, or is too large"),
            ("1e999", "'b' is not a finite number, or is too large"),
            (float("inf"), "'b' is not a finite number, or is too large"),
            (10**400, "'b' is not a finite number, or is too large"),
        ],
    )
    async def should_return_an_error_the_agent_can_read_on_a_value_that_is_no_number(
        self, mock_tool_context, value, message
    ):
        from app.components.tools.custom.example_tool import calculate_tool

        # An exception here would stop the whole answer of the agent.
        result = await calculate_tool.run_async(
            args={"operation": "divide", "a": 1, "b": value},
            tool_context=mock_tool_context,
        )

        assert result["error_code"] == "INVALID_INPUT"
        assert result["error"] == message

    async def should_reject_an_operation_that_does_not_exist(self, mock_tool_context):
        from app.components.tools.custom.example_tool import calculate_tool

        # ADK cannot convert it and passes the string the model sent.
        result = await calculate_tool.run_async(
            args={"operation": "modulo", "a": 1, "b": 2},
            tool_context=mock_tool_context,
        )

        assert result["status"] == "error"
        assert result["error_code"] == "INVALID_INPUT"
        assert result["error"] == (
            "Unknown operation; use one of: add, subtract, multiply, divide"
        )

    @pytest.mark.parametrize(
        ("operation", "a", "message"),
        [
            ("multiply", "confidential", "'a' must be a number, not str"),
            ("multiply", ["confidential"], "'a' must be a number, not list"),
            ("concat", "confidential", "Unknown operation"),
            ("confidential", 1, "Unknown operation"),
        ],
    )
    async def should_refuse_to_repeat_a_text_and_keep_it_out_of_our_logs(
        self, mock_tool_context, caplog, operation, a, message
    ):
        import logging

        from app.components.tools.custom.example_tool import calculate_tool

        # ADK does not check the type. A small factor: if the check disappears, the
        # test must fail without filling the memory.
        with caplog.at_level(logging.DEBUG, logger="app"):
            result = await calculate_tool.run_async(
                args={"operation": operation, "a": a, "b": 3},
                tool_context=mock_tool_context,
            )

        assert result["status"] == "error"
        assert result["error_code"] == "INVALID_INPUT"
        assert result["error"].startswith(message)
        assert "confidential" not in str(result)
        # ADK itself logs an unknown operation: F-a210d375e9 in docs/security-audit.
        assert "confidential" not in "".join(
            record.getMessage()
            for record in caplog.records
            if record.name.startswith("app.")
        )


class TestGetCurrentTimeTool:
    """Tests for get_current_time ADK tool."""

    def should_return_time_info_with_default_timezone(self, mock_tool_context):
        """Test get_current_time with default timezone."""
        result = get_current_time(tool_context=mock_tool_context)

        assert "timezone" in result
        assert "timestamp" in result
        assert "unix_timestamp" in result
        assert "formatted" in result

    def should_accept_custom_timezone(self, mock_tool_context):
        """Test get_current_time with custom timezone."""
        result = get_current_time(
            timezone="America/New_York", tool_context=mock_tool_context
        )

        assert result["timezone"] == "America/New_York"

    def should_return_a_typed_error_for_an_unknown_timezone(self, mock_tool_context):
        """The agent reads which name was refused instead of the wrong time."""
        result = get_current_time(
            timezone="Mars/Olympus", tool_context=mock_tool_context
        )

        assert result["status"] == "error"
        assert result["error_code"] == "INVALID_INPUT"
        assert "Mars/Olympus" in result["error"]

    @pytest.mark.parametrize("timezone", [["Europe/Paris", "Asia/Tokyo"], 2])
    async def should_return_a_typed_error_for_a_timezone_that_is_not_a_string(
        self, mock_tool_context, timezone
    ):
        from app.components.tools.custom.example_tool import get_current_time_tool

        # ADK does not check the type and passes the value the model sent.
        result = await get_current_time_tool.run_async(
            args={"timezone": timezone}, tool_context=mock_tool_context
        )

        assert result["status"] == "error"
        assert result["error_code"] == "INVALID_INPUT"
        assert result["error"] == f"Unknown timezone: {timezone}"
        assert result["details"] == {"timezone": timezone}

    def should_work_without_tool_context(self):
        """Test get_current_time when tool_context is None."""
        result = get_current_time(timezone="UTC", tool_context=None)

        assert result["timezone"] == "UTC"
        assert "timestamp" in result

    def should_return_current_utc_time_by_default(self, mock_tool_context):
        """Test default returns UTC time."""
        result = get_current_time(tool_context=mock_tool_context)

        assert result["timezone"] == "UTC"

    def should_call_time_service(self, mock_tool_context):
        """Test tool delegates to time service."""
        with patch(
            "app.components.tools.custom.example_tool.time_client"
        ) as mock_client:
            mock_client.get_current_time_info.return_value = {"timezone": "UTC"}

            get_current_time(timezone="UTC", tool_context=mock_tool_context)

            mock_client.get_current_time_info.assert_called_once_with("UTC")

    def should_return_iso_format_timestamp(self, mock_tool_context):
        """Test timestamp format."""
        result = get_current_time(tool_context=mock_tool_context)

        # Verify it's a valid ISO format
        from datetime import datetime

        datetime.fromisoformat(result["timestamp"].replace("Z", "+00:00"))

    def should_return_integer_unix_timestamp(self, mock_tool_context):
        """Test unix timestamp type."""
        result = get_current_time(tool_context=mock_tool_context)

        assert isinstance(result["unix_timestamp"], int)
        assert result["unix_timestamp"] > 0
