#!/usr/bin/env -S just --justfile
# RAG experimentation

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

# Apply Liquibase migrations to any PostgreSQL: LIQUIBASE_COMMAND_URL, _USERNAME and _PASSWORD come from the environment. The CA certificate of PGSSLROOTCERT is /liquibase/postgres-ca.pem for the URL. For a database on this machine, see docs/SETUP.md
[group('setup')]
migrate-external network="bridge":
    #!/usr/bin/env bash
    set -euo pipefail
    : "${LIQUIBASE_COMMAND_URL:?Set LIQUIBASE_COMMAND_URL (jdbc:postgresql://host:port/database)}"
    : "${LIQUIBASE_COMMAND_USERNAME:?Set LIQUIBASE_COMMAND_USERNAME}"
    : "${LIQUIBASE_COMMAND_PASSWORD:?Export LIQUIBASE_COMMAND_PASSWORD from a secret store}"
    # The three values reach Liquibase through the environment, never on a command line.
    docker run --rm --network "{{ network }}" \
        -e LIQUIBASE_COMMAND_URL -e LIQUIBASE_COMMAND_USERNAME -e LIQUIBASE_COMMAND_PASSWORD \
        ${PGSSLROOTCERT:+--mount "type=bind,source=$PGSSLROOTCERT,target=/liquibase/postgres-ca.pem,readonly"} \
        -v "{{ source_directory() }}/src/liquibase:/liquibase/changelog:ro" -w /liquibase/changelog \
        liquibase/liquibase:4.33 --changelog-file=db.changelog-master.yaml update

# Launch agent as API server, with ADK's chat at /dev-ui
[group('run')]
api port="8000": _check-uv
    cd {{ source_directory() }}/src && DEV_UI="${DEV_UI:-true}" uv run uvicorn app.main:app --reload --host 127.0.0.1 --port {{ port }}

# Phoenix, to search and replay the traces of the API, at http://127.0.0.1:6006 until Ctrl+C. The API sends them when OTEL_EXPORTER_OTLP_TRACES_ENDPOINT is set: see docs/SETUP.md
[group('run')]
traces:
    cd {{ source_directory() }} && docker compose up phoenix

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

# Type-check the application and the evaluation with ty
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
    cd {{ source_directory() }} && docker build --no-cache -t rag-experimentation:latest .

# Run the Docker container, for this machine only, with ADK_API_TOKEN, ADMIN_API_TOKEN, ALLOWED_HOSTS, DEV_UI, PGSSLMODE, the CA certificate of PGSSLROOTCERT and every LITELLM_, RAG_ and DOMAIN_ROUTER_ setting, except the storage folder: the original files go to the rag_storage volume. From the container, this machine is host.docker.internal, not 127.0.0.1
[group('docker')]
run:
    docker run -p 127.0.0.1:8000:8000 \
        $(env | sed -nE '/^RAG_STORAGE_PATH=/d; s/^((LITELLM|RAG|DOMAIN_ROUTER)_[A-Z_]+|ADK_API_TOKEN|ADMIN_API_TOKEN|ALLOWED_HOSTS|DEV_UI|PGSSLMODE)=.*/-e \1/p') \
        ${PGSSLROOTCERT:+--mount "type=bind,source=$PGSSLROOTCERT,target=/app/postgres-ca.pem,readonly" -e PGSSLROOTCERT=/app/postgres-ca.pem} \
        -v rag_storage:/app/storage -e RAG_STORAGE_PATH=/app/storage \
        rag-experimentation:latest local

# Every suite calls the RAG models and the judge behind LiteLLM, through the HTTP
# endpoints of an API that it starts on this checkout, port RAG_EVAL_API_PORT (8001),
# and stops at the end: run `just eval-index` once before.
# Offline RAG evaluation: generation, abstention, then retrieval, on the rag_eval corpus
[group('eval')]
eval:
    #!/usr/bin/env bash
    set -uo pipefail
    # Without it, Ctrl-C ends one suite and the loop starts the next one.
    trap 'exit 130' INT
    status=0
    for suite in generation abstention retrieval; do
        just _eval-suite "$suite" || status=$?
    done
    exit "$status"

# One agent run per case, judged on every dimension; extra args go to promptfoo (e.g. --repeat 3)
[group('eval')]
[positional-arguments]
eval-generation *args:
    @just _eval-suite generation "$@"

# Refusals, false premises and questions for other tools; extra args go to promptfoo
[group('eval')]
[positional-arguments]
eval-abstention *args:
    @just _eval-suite abstention "$@"

# hit@k, recall@k and key fact for dense k=1..5, hierarchical, BM25, hybrid RRF and random
[group('eval')]
[positional-arguments]
eval-retrieval *args:
    @just _eval-suite retrieval "$@"

# Recreate the rag_eval database, migrate it and index the evaluation corpus with EmbeddingGemma 2 (or RAG_EVAL_EMBEDDING_MODEL). A database of your own (RAG_EVAL_DB_URL) is never erased: it must be migrated and empty
[group('eval')]
eval-index: _check-uv
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{ source_directory() }}
    if [ -z "${RAG_EVAL_DB_URL:-}" ]; then
        docker compose up -d --wait postgres
        docker compose exec -T postgres psql -v ON_ERROR_STOP=1 -U rag_user -d rag_db \
            -c "DROP DATABASE IF EXISTS rag_eval WITH (FORCE)" -c "CREATE DATABASE rag_eval"
        docker compose run --rm liquibase \
            --url=jdbc:postgresql://postgres:5432/rag_eval --username=rag_user --password=secret \
            --changelog-file=db.changelog-master.yaml update
    fi
    export RAG_DB_URL="${RAG_EVAL_DB_URL:-postgresql+asyncpg://rag_user:secret@127.0.0.1:15433/rag_eval}"
    export RAG_STORAGE_PATH="$PWD/eval/.promptfoo/storage"
    # The same model as eval-api: a search is refused on vectors of another one.
    export RAG_EMBEDDING_MODEL="${RAG_EVAL_EMBEDDING_MODEL:-embeddinggemma-2}"
    PYTHONPATH="$PWD/src:$PWD" uv run --frozen python -m eval.offline.index_corpus

# Serve the API on the rag_eval database, as each suite does for itself. To debug a suite, run it in another terminal and give the suite RAG_EVAL_API_URL=http://127.0.0.1:8001
[group('eval')]
eval-api port="8001": _check-uv
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{ source_directory() }}
    # The evaluation database, never the development one.
    export RAG_DB_URL="${RAG_EVAL_DB_URL:-postgresql+asyncpg://rag_user:secret@127.0.0.1:15433/rag_eval}"
    export RAG_STORAGE_PATH="$PWD/eval/.promptfoo/storage"
    # Pinned local models, so a .env that names a paid one cannot be evaluated by mistake;
    # override with RAG_EVAL_MODEL / RAG_EVAL_EMBEDDING_MODEL (then run eval-index again).
    export LITELLM_MODEL="${RAG_EVAL_MODEL:-openai/gemma-4-12b}"
    export RAG_EMBEDDING_MODEL="${RAG_EVAL_EMBEDDING_MODEL:-embeddinggemma-2}"
    # Pinned search settings, so a stale .env (e.g. an old 0.6 threshold) cannot filter
    # the agent's results; override with RAG_EVAL_TOP_K / RAG_EVAL_SIMILARITY_THRESHOLD.
    export RAG_TOP_K="${RAG_EVAL_TOP_K:-5}"
    export RAG_SIMILARITY_THRESHOLD="${RAG_EVAL_SIMILARITY_THRESHOLD:-0}"
    # Sessions stay in memory: a campaign leaves nothing in the .adk/ of `just api`.
    export ADK_DISABLE_LOCAL_STORAGE=1
    # The suites send no token, and this server listens on this machine only. Empty, not
    # unset: the application would read it again from .env.
    export ADK_API_TOKEN=
    # The spans of the agent and of the search go to Promptfoo's receiver, which files
    # them under the case named by the request's traceparent.
    export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="http://127.0.0.1:4318/v1/traces"
    export OTEL_SERVICE_NAME=rag-api
    # Promptfoo reads the trace just after the answer and stops waiting once two reads,
    # 250 ms apart, see as many spans. The default delay between exports is 5 s.
    export OTEL_BSP_SCHEDULE_DELAY=100
    # Tool arguments, prompts and answers go in the spans: the corpus and the questions
    # are test data. Without this variable, ADK leaves them out.
    export OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=SPAN_ONLY
    cd src && uv run --frozen uvicorn app.main:app --host 127.0.0.1 --port {{ port }}

# ADK evaluation of the answers, judged on Vertex AI (billable): rag_correctness or rag_correctness_gr20
[group('eval')]
eval-adk dataset="rag_correctness": _check-uv
    cd {{ source_directory() }} && PYTHONPATH=src:. uv run --group adk-eval adk eval \
        src/app/components/agents/root "eval/rag/correctness/datasets/{{ dataset }}.test.json" \
        --config_file_path eval/rag/correctness/eval_config.json --print_detailed_results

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
    NODE_OPTIONS="--require={{ source_directory() }}/eval/view/localhost.cjs" just _promptfoo view --no --port {{ ui_port }}

[positional-arguments]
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
    # The judge goes through the LiteLLM proxy of LITELLM_API_BASE under these aliases,
    # with its own key (PROMPTFOO_GRADER_API_KEY, e.g. a budget-capped team key); the API
    # under test keeps LITELLM_API_KEY. Without a judge key, the judge falls back to
    # LITELLM_API_KEY.
    export PROMPTFOO_GRADER_API_KEY="${PROMPTFOO_GRADER_API_KEY:-${LITELLM_API_KEY:-}}"
    export PROMPTFOO_GRADER_MODEL="${PROMPTFOO_GRADER_MODEL:-gemini-judge}"
    export PROMPTFOO_EMBEDDING_MODEL="${PROMPTFOO_EMBEDDING_MODEL:-gemini-embedding}"
    export LOG_LEVEL=info
    uv run --project "$PWD" --frozen npx --yes promptfoo@0.128.0 "$@"

[positional-arguments]
_eval-suite suite *args: _check-uv
    #!/usr/bin/env bash
    set -euo pipefail
    cd {{ source_directory() }}
    case "{{ suite }}" in generation|abstention|retrieval) ;; *) exit 2 ;; esac
    if [ -n "${RAG_EVAL_API_URL:-}" ]; then
        for name in RAG_EVAL_MODEL RAG_EVAL_EMBEDDING_MODEL RAG_EVAL_TOP_K RAG_EVAL_SIMILARITY_THRESHOLD RAG_EVAL_DB_URL; do
            if [ -n "${!name:-}" ]; then
                echo "$name acts only on an API that the suite starts: give it to the server at $RAG_EVAL_API_URL instead, and run the suite with $name= if .env sets it" >&2
                exit 1
            fi
        done
    else
        port="${RAG_EVAL_API_PORT:-8001}"
        export RAG_EVAL_API_URL="http://127.0.0.1:$port"
        if (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
            echo "Port $port is taken: stop its server, choose another port with RAG_EVAL_API_PORT, or set RAG_EVAL_API_URL=$RAG_EVAL_API_URL to evaluate that server on purpose" >&2
            exit 1
        fi
        mkdir -p eval/.promptfoo
        log="eval/.promptfoo/api-{{ suite }}.log"
        stop_api() {
            status=$?
            trap '' INT TERM HUP
            kill -TERM -- "-$server" 2>/dev/null || true
            # A run cut short can hold the server open: 10 s, then kill it.
            for _ in {1..100}; do
                kill -0 -- "-$server" 2>/dev/null || exit "$status"
                sleep 0.1
            done
            kill -KILL -- "-$server" 2>/dev/null || true
            exit "$status"
        }
        # `set -m` gives the server its own process group: Ctrl-C does not reach it
        # before promptfoo has stopped, and stop_api ends just, uv and uvicorn at once.
        # The title of /docs is APP_NAME: no other server can be mistaken for this one.
        # /health is answered by ADK, without any name.
        app="rag-eval-$$"
        set -m
        APP_NAME="$app" just eval-api "$port" </dev/null >"$log" 2>&1 &
        server=$!
        set +m
        trap stop_api EXIT
        deadline=$((SECONDS + 60))
        until [[ "$(curl -fs --max-time 2 --noproxy 127.0.0.1 "$RAG_EVAL_API_URL/docs")" == *"<title>$app - "* ]]; do
            if ! kill -0 "$server" 2>/dev/null || [ "$SECONDS" -ge "$deadline" ]; then
                cat "$log" >&2
                echo "The evaluation API did not start: its log is above and in $log. If rag_eval is missing or out of date, run just eval-index" >&2
                exit 1
            fi
            sleep 0.5
        done
    fi
    PYTHONPATH="$PWD" uv run --frozen python -m eval.offline.check_corpus
    # Delete only this campaign's generated report, so stale results cannot mask failure.
    rm -f "eval/.promptfoo/results/{{ suite }}.json"
    just _promptfoo eval -c eval/offline/{{ suite }}/promptfooconfig.yaml --no-cache --max-concurrency 1 -o "eval/.promptfoo/results/{{ suite }}.json" "${@:2}"
