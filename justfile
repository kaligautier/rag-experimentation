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

# Install dependencies plus LiteLLM, for an agent model served outside Gemini
[group('setup')]
install-local: _check-uv
    cd {{ source_directory() }} && uv sync --extra litellm

# Launch agent as API server
[group('run')]
api port="8000": _check-uv
    cd {{ source_directory() }}/src && uv run uvicorn app.main:app --reload --host 127.0.0.1 --port {{ port }}

# Serve a local chat model (GGUF) with llama.cpp; --jinja enables tool calls
[group('local')]
local-llm port="8081":
    #!/usr/bin/env bash
    set -euo pipefail
    : "${LOCAL_LLM_GGUF:?Set LOCAL_LLM_GGUF to the chat model GGUF file}"
    exec llama-server -m "$LOCAL_LLM_GGUF" -ngl 99 --port {{ port }} --jinja -c "${LOCAL_LLM_CONTEXT:-8192}"

# Serve a local embedding model (GGUF) with llama.cpp
[group('local')]
local-embeddings port="8090":
    #!/usr/bin/env bash
    set -euo pipefail
    : "${LOCAL_EMBEDDING_GGUF:?Set LOCAL_EMBEDDING_GGUF to the embedding model GGUF file}"
    exec llama-server -m "$LOCAL_EMBEDDING_GGUF" -ngl 99 --port {{ port }} --embedding

# Launch the API on the two local servers; needs a database migrated at 768 dimensions
[group('local')]
api-local port="8000" llm_port="8081" embeddings_port="8090": _check-uv
    #!/usr/bin/env bash
    set -euo pipefail
    # Required by the settings, unused when both models are local.
    export GOOGLE_GENAI_USE_VERTEXAI="${GOOGLE_GENAI_USE_VERTEXAI:-true}"
    export GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:-local}"
    export GOOGLE_CLOUD_LOCATION="${GOOGLE_CLOUD_LOCATION:-global}"
    export LITELLM_MODEL="${LITELLM_MODEL:-openai/local}"
    export LITELLM_API_BASE="http://127.0.0.1:{{ llm_port }}/v1"
    export RAG_EMBEDDING_PROVIDER=local
    export RAG_EMBEDDING_API_BASE="http://127.0.0.1:{{ embeddings_port }}/v1"
    export RAG_EMBEDDING_MODEL="${RAG_EMBEDDING_MODEL_LOCAL:-embeddinggemma-2}"
    export RAG_EMBEDDING_DIMENSIONS="${RAG_EMBEDDING_DIMENSIONS_LOCAL:-768}"
    cd {{ source_directory() }}/src && uv run --extra litellm uvicorn app.main:app --reload --host 127.0.0.1 --port {{ port }}

# Launch the API on a LiteLLM proxy, local or remote, configured only by the settings (LITELLM_*, RAG_*)
[group('run')]
api-litellm port="8000": _check-uv
    #!/usr/bin/env bash
    set -euo pipefail
    : "${LITELLM_API_BASE:?Set LITELLM_API_BASE to the proxy address, e.g. http://127.0.0.1:4000/v1}"
    : "${LITELLM_MODEL:?Set LITELLM_MODEL, e.g. openai/actif}"
    cd {{ source_directory() }}/src && uv run --extra litellm uvicorn app.main:app --reload --host 127.0.0.1 --port {{ port }}

# Create the lab database in the lab's PostgreSQL and migrate it at 768 dimensions (safe to run again)
[group('local')]
lab-db:
    #!/usr/bin/env bash
    set -euo pipefail
    container="${LAB_PG_CONTAINER:-llm-lab-postgres-1}"
    db="${LAB_RAG_DB:-rag_local}"
    docker inspect "$container" >/dev/null 2>&1 || { echo "ERROR: $container is not running: start the lab first (just start)"; exit 1; }
    docker exec "$container" psql -U litellm -d litellm -Atc "SELECT 1 FROM pg_database WHERE datname = '$db'" | grep -q 1 \
        || docker exec "$container" createdb -U litellm "$db"
    # The password goes from the keychain to Liquibase through the environment, never on a command line.
    LIQUIBASE_COMMAND_PASSWORD="$(security find-generic-password -a "$USER" -s "${LAB_PG_KEYCHAIN_ITEM:-llm-lab-pg-password}" -w)" \
    docker run --rm --network "${LAB_PG_NETWORK:-llm-lab_default}" -e LIQUIBASE_COMMAND_PASSWORD \
        -v "{{ source_directory() }}/src/liquibase:/liquibase/changelog:ro" -w /liquibase/changelog \
        liquibase/liquibase:4.33 --url="jdbc:postgresql://postgres:5432/$db" --username=litellm \
        --changelog-file=db.changelog-master.yaml update -Drag.embedding.dimensions=768

# Index the GR20 fixture and search it through a running api-lab
[group('local')]
lab-check port="8000":
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{ source_directory() }}
    curl -sS -m 300 -F 'file=@docs/fixtures/gr20.md;type=text/markdown' -F 'title=GR20' http://127.0.0.1:{{ port }}/rag/index
    echo
    curl -sS -m 60 -H 'Content-Type: application/json' -d '{"query": "Combien de jours faut-il pour le GR20 ?"}' http://127.0.0.1:{{ port }}/rag/search

# Launch the API on the LLM lab: agent and embeddings through its LiteLLM proxy, data in its PostgreSQL (run lab-db once)
[group('local')]
api-lab port="8000" proxy="http://127.0.0.1:4000/v1": _check-uv
    #!/usr/bin/env bash
    set -euo pipefail
    # Never written to a file or printed: read from the keychain at start.
    key="$(security find-generic-password -a "$USER" -s "${LITELLM_KEYCHAIN_ITEM:-llm-lab-litellm-master-key}" -w)"
    export LITELLM_API_KEY="$key"
    pg_password="$(security find-generic-password -a "$USER" -s "${LAB_PG_KEYCHAIN_ITEM:-llm-lab-pg-password}" -w)"
    export RAG_DB_URL="postgresql+asyncpg://litellm:${pg_password}@127.0.0.1:${LAB_PG_PORT:-5433}/${LAB_RAG_DB:-rag_local}"
    # Source files are kept for reindexing: not under /tmp, which a reboot clears.
    export RAG_STORAGE_PATH="${RAG_STORAGE_PATH:-$HOME/.local/share/rag-experimentation/lab-storage}"
    # Local models have no price list to download.
    export LITELLM_LOCAL_MODEL_COST_MAP=True
    export GOOGLE_GENAI_USE_VERTEXAI="${GOOGLE_GENAI_USE_VERTEXAI:-true}"
    export GOOGLE_CLOUD_PROJECT="${GOOGLE_CLOUD_PROJECT:-local}"
    export GOOGLE_CLOUD_LOCATION="${GOOGLE_CLOUD_LOCATION:-global}"
    export LITELLM_MODEL="${LITELLM_MODEL:-openai/actif}"
    export LITELLM_API_BASE="{{ proxy }}"
    export RAG_EMBEDDING_PROVIDER=litellm
    export RAG_EMBEDDING_MODEL="${RAG_EMBEDDING_MODEL_LOCAL:-embeddinggemma-2}"
    export RAG_EMBEDDING_DIMENSIONS="${RAG_EMBEDDING_DIMENSIONS_LOCAL:-768}"
    cd {{ source_directory() }}/src && uv run --extra litellm uvicorn app.main:app --reload --host 127.0.0.1 --port {{ port }}

# Launch the API on Gemma 4 served by Vertex AI, with local embeddings; needs a database migrated at 768 dimensions
[group('local')]
api-vertex-gemma port="8000" embeddings_port="8090": _check-uv
    #!/usr/bin/env bash
    set -euo pipefail
    : "${GOOGLE_CLOUD_PROJECT:?Set GOOGLE_CLOUD_PROJECT to the project that serves Gemma 4}"
    export LITELLM_MODEL="${LITELLM_MODEL:-vertex_ai/google/gemma-4-26b-a4b-it-maas}"
    export LITELLM_API_BASE=""
    export RAG_EMBEDDING_PROVIDER=local
    export RAG_EMBEDDING_API_BASE="http://127.0.0.1:{{ embeddings_port }}/v1"
    export RAG_EMBEDDING_MODEL="${RAG_EMBEDDING_MODEL_LOCAL:-embeddinggemma-2}"
    export RAG_EMBEDDING_DIMENSIONS="${RAG_EMBEDDING_DIMENSIONS_LOCAL:-768}"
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
