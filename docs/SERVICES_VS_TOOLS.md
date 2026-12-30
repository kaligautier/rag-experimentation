# Services vs Tools

## Architecture

Separate business logic (services) from ADK adapters (tools).

```
┌─────────────────────────────────────┐
│ tools/                               │  ADK Tool Adapters
│ - Handle ToolContext                 │
│ - Return errors the agent can read   │
└──────────────┬──────────────────────┘
               │ calls
               ▼
┌─────────────────────────────────────┐
│ services/                            │  Business Logic
│ - Pure Python                        │
│ - No ADK dependencies                │
└─────────────────────────────────────┘
```

## Why Separate?

**Benefits:**
1. **Testable** - Services test without ADK
2. **Reusable** - Use in routes, CLI, other contexts
3. **Framework Independent** - Survives framework changes
4. **Clear Boundaries** - Tools = thin adapters, Services = business logic

## Implementation

### Service Layer (Pure Python)

```python
# services/time_service.py, shortened
class TimeClient:
    def get_current_time_info(self, timezone_name: str | None = None) -> dict:
        name = timezone_name or "UTC"
        now = datetime.now(_find_timezone(name))  # Raises InvalidInputError
        return {"timezone": name, "timestamp": now.isoformat()}

time_client = TimeClient()
```

### Tool Layer (ADK Adapter)

```python
# components/tools/custom/example_tool.py, shortened
def get_current_time(
    timezone: str | None = None,
    tool_context: ToolContext | None = None,
) -> dict:
    """Get the current date and time."""
    try:
        return time_client.get_current_time_info(timezone)
    except InvalidInputError as error:
        # Returned, not raised: the agent can correct the name or explain the error.
        return tool_error_result(error, ToolAction.GET_CURRENT_TIME, logger)

get_current_time_tool = FunctionTool(func=get_current_time)
```

The RAG tools do the same with `async with open_interrogation_service() as service`, because
their services need adapters: see [Architecture](ARCHITECTURE.md).

## Enums

`calculate` declares `operation: Operation`: the model sees the allowed values. ADK passes an
`Operation` member, or the raw string when the model sent another value, so the tool converts
it with `Operation(operation)` and returns an `INVALID_INPUT` error for an unknown one.

ADK does not check the other types: the tool reads a text such as `"10"` as a number, and the
service refuses an `a` or a `b` that is not a finite number, because `"x" * 10**10` would fill
the memory.

## Testing Strategy

Test functions are named `should_*`: pytest does not collect `test_*` functions here.

```python
# src/test/unit/services/test_calculator_service.py, shortened
def should_perform_addition_operation(self):
    result = CalculatorClient().calculate(Operation.ADD, 5, 3)
    assert result["result"] == 8

# src/test/unit/components/tools/test_example_tool.py, shortened
def should_return_an_error_the_agent_can_read_on_division_by_zero(self, mock_tool_context):
    result = calculate(Operation.DIVIDE, 10, 0, mock_tool_context)
    assert result["error_code"] == "INVALID_INPUT"
```

## When to Use This Pattern

**Use when:**
- Business logic can be reused
- Testing without ADK is important
- Logic may live outside ADK agents

**Skip when:**
- Tool is pure ADK integration (e.g., calling another agent)
- Logic is trivial (1-2 lines)
- Tool is prototype/temporary
