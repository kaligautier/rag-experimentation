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

# Launch agent as API server
[group('run')]
api port="8000": _check-uv
    cd {{ source_directory() }}/src && uv run uvicorn app.main:app --reload --host 127.0.0.1 --port {{ port }}

# Format code with ruff
[group('quality')]
format: _check-uv
    cd {{ source_directory() }} && uv run ruff format src/ eval/

[group('quality')]
sort-imports: _check-uv
    cd {{ source_directory() }} && uv run ruff check --select I --fix src/ eval/

# Lint code with ruff
[group('quality')]
lint: _check-uv
    cd {{ source_directory() }} && uv run ruff check src/ eval/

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

# Offline RAG evaluation: generation, abstention, then retrieval, on the rag_eval corpus.
# Run `just eval-index` first. Every suite calls Vertex models and incurs costs.
[group('eval')]
eval:
    #!/usr/bin/env bash
    set -uo pipefail
    status=0
    for suite in generation abstention retrieval; do
        just _eval-suite "$suite" || status=$?
    done
    exit "$status"

# One agent run per case, judged on correctness, recall, groundedness and relevance
[group('eval')]
eval-generation: (_eval-suite "generation")

# Refusals, false premises and questions for other tools
[group('eval')]
eval-abstention: (_eval-suite "abstention")

# hit@k for top_k 1/3/5 and hierarchical search against a random baseline
[group('eval')]
eval-retrieval: (_eval-suite "retrieval")

# Recreate the rag_eval database, migrate it and index the evaluation corpus (calls Vertex embeddings)
[group('eval')]
eval-index: _check-uv
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{ source_directory() }}
    docker compose up -d --wait postgres
    docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U rag_user -d rag_db \
        -c "DROP DATABASE IF EXISTS rag_eval WITH (FORCE)" -c "CREATE DATABASE rag_eval"
    docker compose run --rm liquibase \
        --url=jdbc:postgresql://postgres:5432/rag_eval --username=rag_user --password=secret \
        --changelog-file=db.changelog-master.yaml update \
        "-Drag.embedding.dimensions=${RAG_EMBEDDING_DIMENSIONS:-3072}"
    export RAG_DB_URL="${RAG_EVAL_DB_URL:-postgresql+asyncpg://rag_user:secret@127.0.0.1:15433/rag_eval}"
    export RAG_STORAGE_PATH="$PWD/eval/.promptfoo/storage"
    PYTHONPATH="$PWD/src:$PWD" uv run --frozen python -m eval.offline.index_corpus

# Validate every Promptfoo configuration without calling a model
[group('eval')]
eval-check:
    #!/usr/bin/env bash
    set -euo pipefail
    for suite in generation abstention retrieval; do
        just _promptfoo validate config -c "eval/offline/$suite/promptfooconfig.yaml"
    done

[group('eval')]
eval-view ui_port="15500":
    just _promptfoo view --no --host 127.0.0.1 --port {{ ui_port }}

_promptfoo +args: _check-uv
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{ source_directory() }}
    mkdir -p eval/.promptfoo/results
    export PROMPTFOO_CONFIG_DIR="$PWD/eval/.promptfoo"
    export PROMPTFOO_DISABLE_TELEMETRY=1 PROMPTFOO_DISABLE_UPDATE=1
    export PROMPTFOO_ENABLE_OTEL=false
    # Datasets carry list vars (expected_sections): never expand them into extra tests.
    export PROMPTFOO_DISABLE_VAR_EXPANSION=true
    export PROMPTFOO_PYTHON="$PWD/.venv/bin/python"
    export PYTHONPATH="$PWD/src:$PWD"
    # Suites read the dedicated evaluation database, never the development one.
    export RAG_DB_URL="${RAG_EVAL_DB_URL:-postgresql+asyncpg://rag_user:secret@127.0.0.1:15433/rag_eval}"
    export VERTEX_PROJECT_ID="${GOOGLE_CLOUD_PROJECT:-}"
    export VERTEX_REGION="${GOOGLE_CLOUD_LOCATION:-global}"
    export PROMPTFOO_GRADER_MODEL="${PROMPTFOO_GRADER_MODEL:-gemini-3.8-flash}"
    export PROMPTFOO_EMBEDDING_MODEL="${PROMPTFOO_EMBEDDING_MODEL:-gemini-embedding-001}"
    export PROMPTFOO_EMBEDDING_REGION="${PROMPTFOO_EMBEDDING_REGION:-europe-west1}"
    export LOG_LEVEL=info
    uv run --project "$PWD" --frozen npx --yes promptfoo@0.128.0 {{ args }}

_eval-suite suite:
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{ source_directory() }}
    case "{{ suite }}" in generation|abstention|retrieval) ;; *) exit 2 ;; esac
    # Delete only this campaign's generated report, so stale results cannot mask failure.
    rm -f "eval/.promptfoo/results/{{ suite }}.json"
    just _promptfoo eval -c eval/offline/{{ suite }}/promptfooconfig.yaml --no-cache --max-concurrency 1 -o eval/.promptfoo/results/{{ suite }}.json
