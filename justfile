#!/usr/bin/env -S just --justfile
# ADK Agent Template

# Load environment variables from .env file
set dotenv-load

# Internal helper to check UV is available
_check-uv:
    #!/usr/bin/env bash
    if ! command -v uv &> /dev/null; then
        echo "ERROR: UV is required but not installed."
        echo "Please install UV from: https://docs.astral.sh/uv/"
        exit 1
    fi

# Install dependencies using UV
[group('setup')]
install: _check-uv
    echo "Installing dependencies with UV..."
    cd {{ source_directory() }} && uv sync

# Apply Liquibase migrations to the docker-compose database
[group('setup')]
migrate:
    cd {{ source_directory() }} && docker compose run --rm liquibase

# Apply Liquibase migrations to any PostgreSQL: LIQUIBASE_COMMAND_URL, _USERNAME and _PASSWORD come from the environment
[group('setup')]
migrate-external:
    #!/usr/bin/env bash
    set -euo pipefail
    : "${LIQUIBASE_COMMAND_URL:?Set LIQUIBASE_COMMAND_URL (jdbc:postgresql://host:port/database)}"
    : "${LIQUIBASE_COMMAND_USERNAME:?Set LIQUIBASE_COMMAND_USERNAME}"
    : "${LIQUIBASE_COMMAND_PASSWORD:?Export LIQUIBASE_COMMAND_PASSWORD from a secret store}"
    # The three values reach Liquibase through the environment, never on a command line.
    docker run --rm -e LIQUIBASE_COMMAND_URL -e LIQUIBASE_COMMAND_USERNAME -e LIQUIBASE_COMMAND_PASSWORD         -v "{{ source_directory() }}/src/liquibase:/liquibase/changelog:ro" -w /liquibase/changelog         liquibase/liquibase:4.33 --changelog-file=db.changelog-master.yaml update         -Drag.embedding.dimensions="${RAG_EMBEDDING_DIMENSIONS:-3072}"

# Install dependencies plus LiteLLM, for an agent model served outside Gemini
[group('setup')]
install-litellm: _check-uv
    cd {{ source_directory() }} && uv sync --extra litellm

# Launch agent as API server
[group('run')]
api port="8000": _check-uv
    cd {{ source_directory() }}/src && uv run uvicorn app.main:app --reload --host 127.0.0.1 --port {{ port }}

# Launch the API with its agent model on LiteLLM, configured only by the settings (LITELLM_*, RAG_*)
[group('run')]
api-litellm port="8000": _check-uv
    #!/usr/bin/env bash
    set -euo pipefail
    : "${LITELLM_MODEL:?Set LITELLM_MODEL, e.g. openai/<model on the proxy> with LITELLM_API_BASE, or vertex_ai/<model>}"
    cd {{ source_directory() }}/src && uv run --extra litellm uvicorn app.main:app --reload --host 127.0.0.1 --port {{ port }}

# Format code with ruff
[group('quality')]
format: _check-uv
    cd {{ source_directory() }} && uv run ruff format src/

[group('quality')]
sort-imports: _check-uv
    cd {{ source_directory() }} && uv run ruff check --select I --fix src/

# Lint code with ruff
[group('quality')]
lint: _check-uv
    cd {{ source_directory() }} && uv run ruff check src/

# Type-check the application with ty
[group('quality')]
typecheck: _check-uv
    cd {{ source_directory() }} && uv run ty check

# Run full test suite with coverage
[group('quality')]
test *args: _check-uv
    cd {{ source_directory() }}/src && uv run pytest --cov=app --cov-report=term-missing {{ args }}

# Integration tests use isolated schemas in the local pgvector database.
[group('quality')]
test-integration *args: _check-uv
    cd {{ source_directory() }}/src && RAG_TEST_DB_URL="${RAG_TEST_DB_URL:-${RAG_DB_URL}}" uv run pytest test/integration -q {{ args }}

# Run all quality checks (format + lint + typecheck + test) - required before commit
[group('quality')]
pre-commit: format lint typecheck test

# Build Docker image
[group('docker')]
build:
    cd {{ source_directory() }} && docker build --no-cache -t adk-agent-template:latest .

# Run Docker container with environment variables from .env
[group('docker')]
run:
    cd {{ source_directory() }} && docker run -p 8000:8000 \
        -e GOOGLE_GENAI_USE_VERTEXAI="${GOOGLE_GENAI_USE_VERTEXAI}" \
        -e GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT}" \
        -e GOOGLE_CLOUD_LOCATION="${GOOGLE_CLOUD_LOCATION}" \
        adk-agent-template:latest local
