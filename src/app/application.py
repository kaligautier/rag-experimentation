"""FastAPI application factory."""

import logging
import os
from contextlib import asynccontextmanager
from http import HTTPStatus

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from google.adk.cli.fast_api import get_fast_api_app
from starlette.exceptions import HTTPException

from app.adapters.llm import get_embeddings_client
from app.adapters.persistence.database import close_db, init_db
from app.config.settings import settings
from app.middleware.host_check import HostCheckMiddleware
from app.routes import admin, rag
from app.utils.error import AppError, ErrorCode

logger = logging.getLogger(__name__)

DOMAIN_ROUTER = "app.components.plugins.domain_router.DomainRouterPlugin"


@asynccontextmanager
async def rag_lifespan(app: FastAPI):
    """Check the migrated RAG schema and dispose transports on shutdown."""
    try:
        await init_db()
        yield
    finally:
        try:
            await get_embeddings_client().close()
        finally:
            await close_db()


async def app_error_handler(request: Request, error: AppError) -> JSONResponse:
    """Map typed application errors to their HTTP status without leaking internals."""
    log = logger.warning if error.status_code < 500 else logger.error
    log(
        "%s %s failed: %s",
        request.method,
        request.url.path,
        error,
        exc_info=error.status_code >= 500,
    )
    payload = error.to_dict()
    payload.pop("status_code")
    return JSONResponse(status_code=error.status_code, content=payload)


async def validation_error_handler(
    request: Request, error: RequestValidationError
) -> JSONResponse:
    """Say which fields are wrong, without quoting what they hold."""
    errors = [
        {"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]}
        for item in error.errors()
    ]
    logger.warning(
        "%s %s refused: %s invalid fields",
        request.method,
        request.url.path,
        len(errors),
    )
    return JSONResponse(
        status_code=422,
        content={
            "error_code": ErrorCode.INVALID_INPUT.name,
            "message": "Invalid input provided",
            "details": {"errors": errors},
        },
    )


async def http_error_handler(request: Request, error: HTTPException) -> JSONResponse:
    """Render the errors of ADK and of the router, named after their HTTP status.

    ADK's own text is left out: it can hold a path of the server.
    """
    try:
        status = HTTPStatus(error.status_code)
        code, message = status.name, status.phrase
    except ValueError:
        code, message = "HTTP_ERROR", "The request failed"
    logger.warning(
        "%s %s answered %s", request.method, request.url.path, error.status_code
    )
    return JSONResponse(
        status_code=error.status_code,
        content={"error_code": code, "message": message, "details": {}},
        headers=error.headers,
    )


async def unexpected_error_handler(request: Request, error: Exception) -> JSONResponse:
    """Return a generic 500; the traceback stays in the logs."""
    # Starlette re-raises unexpected errors; the ASGI server logs the traceback.
    logger.error("%s %s failed unexpectedly", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "error_code": "GENERIC_ERROR",
            "message": "An unexpected error occurred",
            "details": {},
        },
    )


def register_error_handlers(app: FastAPI) -> None:
    """Apply to all app routes, including ADK: typed status or a generic 500."""
    # Starlette types handlers as taking ``Exception``; it only calls this one
    # with the registered class.
    app.add_exception_handler(AppError, app_error_handler)  # ty: ignore[invalid-argument-type]
    app.add_exception_handler(RequestValidationError, validation_error_handler)  # ty: ignore[invalid-argument-type]
    app.add_exception_handler(HTTPException, http_error_handler)  # ty: ignore[invalid-argument-type]
    app.add_exception_handler(Exception, unexpected_error_handler)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance.

    ADK provides ``/health``, and asks for a bearer token on every other route when
    ADK_API_TOKEN is set. Without a token, only the names of this machine and those of
    ALLOWED_HOSTS are answered, so that a web page cannot use the API through its own.
    """

    # Create FastAPI app with ADK integration
    app: FastAPI = get_fast_api_app(
        agents_dir=settings.AGENT_DIR,
        web=settings.DEV_UI,
        lifespan=rag_lifespan,
        extra_plugins=[DOMAIN_ROUTER] if settings.DOMAIN_ROUTER_MODEL else [],
    )

    # Set application metadata
    app.title = settings.APP_NAME
    app.description = settings.APP_DESCRIPTION
    app.version = settings.APP_VERSION

    # Include RAG routes and the shared error handlers
    app.include_router(rag.router)
    app.include_router(admin.router)
    register_error_handlers(app)

    # ADK reads the token from the environment too: it is not a setting. A web page
    # cannot know it, so the names need no check then. ADK's own check, ``bind_host``,
    # does not suit a container, which listens on every address.
    if not os.environ.get("ADK_API_TOKEN"):
        names = [name.strip() for name in settings.ALLOWED_HOSTS.split(",")]
        app.add_middleware(
            HostCheckMiddleware,
            allowed_hosts=[name for name in names if name],
            refuse=app_error_handler,
        )

    logger.info(
        f"FastAPI application created: {settings.APP_NAME} v{settings.APP_VERSION}"
    )
    logger.info(f"Agent directory: {settings.AGENT_DIR}")
    logger.info("Web UI enabled: %s", settings.DEV_UI)
    logger.info("Domain router: %s", settings.DOMAIN_ROUTER_MODEL or "off")

    return app
