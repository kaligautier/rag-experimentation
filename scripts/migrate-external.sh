#!/usr/bin/env bash
# Apply the Liquibase migrations to any PostgreSQL. Called by `just migrate-external`.
#
# Usage: scripts/migrate-external.sh [docker network, "bridge" by default]
#
# Environment:
#   LIQUIBASE_COMMAND_URL, _USERNAME, _PASSWORD  the database; they reach Liquibase
#                             through the environment, never on a command line
#   RAG_DB_SCHEMA             optional: the PostgreSQL schema to create and migrate,
#                             so that one database holds one schema per embedding model
#   RAG_EMBEDDING_DIMENSIONS  vector width, 3072 by default
set -euo pipefail

network="${1:-bridge}"
schema="${RAG_DB_SCHEMA:-}"
changelog_dir="$(cd "$(dirname "$0")/../src/liquibase" && pwd)"

: "${LIQUIBASE_COMMAND_URL:?Set LIQUIBASE_COMMAND_URL (jdbc:postgresql://host:port/database)}"
: "${LIQUIBASE_COMMAND_USERNAME:?Set LIQUIBASE_COMMAND_USERNAME}"
: "${LIQUIBASE_COMMAND_PASSWORD:?Export LIQUIBASE_COMMAND_PASSWORD from a secret store}"

liquibase() {
    docker run --rm --network "$network" \
        -e LIQUIBASE_COMMAND_URL -e LIQUIBASE_COMMAND_USERNAME -e LIQUIBASE_COMMAND_PASSWORD \
        -v "$changelog_dir:/liquibase/changelog:ro" -w /liquibase/changelog \
        liquibase/liquibase:4.33 "$@"
}

schema_options=()
if [[ -n "$schema" ]]; then
    # The same rule as RagSettings.DB_SCHEMA: the name is written into the SQL below.
    if ! [[ "$schema" =~ ^[a-z_][a-z0-9_]{0,62}$ ]]; then
        echo "RAG_DB_SCHEMA must hold lowercase letters, digits and underscores only" >&2
        exit 1
    fi
    # Liquibase keeps its history in the schema it migrates, so the schema comes
    # first. pgvector is shared by all of them: install it in public.
    liquibase execute-sql \
        --sql="CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public; CREATE SCHEMA IF NOT EXISTS $schema"
    separator="?"
    [[ "$LIQUIBASE_COMMAND_URL" == *\?* ]] && separator="&"
    export LIQUIBASE_COMMAND_URL="$LIQUIBASE_COMMAND_URL${separator}currentSchema=$schema,public"
    schema_options=("--default-schema-name=$schema")
fi

# The expansion of an empty array fails with `set -u` in the bash 3.2 of macOS.
liquibase --changelog-file=db.changelog-master.yaml \
    ${schema_options[@]+"${schema_options[@]}"} \
    update -Drag.embedding.dimensions="${RAG_EMBEDDING_DIMENSIONS:-3072}"
