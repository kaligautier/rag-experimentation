#!/bin/bash

# Startup script of the RAG API: one uvicorn process, with auto-reload in development

set -e  # Exit on error

# Configuration
APP_MODULE="app.main:app"
HOST="0.0.0.0"
PORT="8000"
LOG_CONFIG="logging.conf"

# Change to src directory (where app module is located)
cd /app/src || cd src

# Determine mode: production or development
if [ "$1" = "local" ]; then
    echo "Starting in DEVELOPMENT mode..."

    exec uvicorn ${APP_MODULE} \
        --host ${HOST} \
        --port ${PORT} \
        --log-config ${LOG_CONFIG} \
        --reload
else
    echo "Starting in PRODUCTION mode..."
    if [[ -z "${ADK_API_TOKEN:-}" ]]; then
        echo "WARNING: ADK_API_TOKEN is not set: anyone who reaches port ${PORT} can" \
            "read the sessions and delete documents. Set it, or put an" \
            "authenticating proxy in front, with the names it sends in" \
            "ALLOWED_HOSTS: the API refuses the others." >&2
    fi

    # A single process needs no manager in front of it, such as gunicorn.
    exec uvicorn ${APP_MODULE} \
        --host ${HOST} \
        --port ${PORT} \
        --workers 1 \
        --log-config ${LOG_CONFIG} \
        --timeout-graceful-shutdown 30
fi
