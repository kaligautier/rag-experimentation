# Contributing to RAG experimentation

## Setup

You need Python 3.12+, [uv](https://docs.astral.sh/uv/), [just](https://just.systems), and
Docker for PostgreSQL and the migrations. Running the API also takes a LiteLLM proxy that
serves Gemma 4 and EmbeddingGemma 2: see [Setup](docs/SETUP.md). The tests need no model.

```bash
git clone https://github.com/kaligautier/rag-experimentation.git
cd rag-experimentation
just install
cp .env.example .env   # docs/SETUP.md says when to change its values
```

## Commands

```bash
just api          # Run the API with reload
just format       # Format with ruff
just lint         # Lint with ruff, including the import rules of the architecture
just typecheck    # Type-check src/app and eval with ty
just test         # Tests with a coverage report
just pre-commit   # format, lint, typecheck, test: run it before each commit
```

`just --list` shows the others. The [README](README.md#tests) gives the command of the
integration tests, which need PostgreSQL.

## Changes

1. Work on a branch, and keep each change focused.
2. Test new code. The coverage report has no minimum: read it to find what you missed.
3. Update the documentation that your change makes wrong.
4. Write commit messages as [Conventional Commits](https://www.conventionalcommits.org/):
   `feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`.
5. In the pull request, say what changes, why, and how you tested it. The CI workflow must
   pass: lint, format, types, unit and integration tests, package, dependency audit, image.

## Code

[Architecture](docs/ARCHITECTURE.md) describes the layers. To add:

- **a tool**, follow [Services vs tools](docs/SERVICES_VS_TOOLS.md) and
  [Tool guidelines](docs/TOOL_GUIDELINES.md), then add it to the agent in
  `components/agents/root/agent.py`;
- **an agent**, create `components/agents/<name>/agent.py` with a variable called
  `root_agent`: ADK looks for that name in every folder;
- **a dependency**, read the [dependency policy](docs/dependency-security.md) first.

## Tests

Test functions are named `should_*`. Pytest does not collect a `test_*` function here, so
it would never run. Files are still named `test_*.py`.

```python
# src/test/unit/services/test_calculator_service.py, shortened
def should_perform_addition_operation(self):
    result = CalculatorClient().calculate(Operation.ADD, 5, 3)

    assert result["result"] == 8
```

`src/test/unit/` mirrors `src/app/`; `src/test/integration/` needs PostgreSQL. Paths given
to `just test` are relative to `src/`:

```bash
just test test/unit/services/test_calculator_service.py
```
