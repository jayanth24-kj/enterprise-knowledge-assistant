import logging
import re
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.routing import Route

from app.api.routes.documents import router as documents_router
from app.api.routes.extraction import router as extraction_router
from app.api.routes.health import router as health_router
from app.api.routes.retrieval import router as retrieval_router
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.security.entra import (
    EntraAuthenticationError,
    EntraTokenValidator,
    EntraValidationUnavailable,
)
from app.tools.mcp_server import create_mcp_server

settings = get_settings()
configure_logging(settings.log_level)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    logger.info(
        "Application startup | environment=%s",
        settings.app_env,
    )

    server = create_mcp_server()
    mcp_starlette_app = server.streamable_http_app()

    mcp_endpoint = next(
        (route.endpoint for route in mcp_starlette_app.routes if isinstance(route, Route)),
        None,
    )

    if mcp_endpoint is None:
        raise RuntimeError("Could not initialize the MCP ASGI endpoint.")

    application.state.mcp_server = server
    application.state.mcp_endpoint = mcp_endpoint

    try:
        async with server.session_manager.run():
            yield
    finally:
        application.state.mcp_endpoint = None
        application.state.mcp_server = None
        logger.info("Application shutdown")


app = FastAPI(
    title=settings.app_name,
    description=(
        "Agentic enterprise document intelligence and retrieval-augmented question answering."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.state.settings = settings
app.state.mcp_server = None
app.state.mcp_endpoint = None


async def mcp_asgi_dispatcher(scope, receive, send):
    """Forward MCP requests without mounting its nested Starlette lifespan."""

    endpoint = getattr(app.state, "mcp_endpoint", None)

    if endpoint is None:
        response = JSONResponse(
            {"detail": "MCP server is not initialized."},
            status_code=503,
        )
        await response(scope, receive, send)
        return

    await endpoint(scope, receive, send)


app.mount("/mcp", mcp_asgi_dispatcher)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    supplied_id = request.headers.get("X-Request-ID", "")
    request_id = (
        supplied_id if re.fullmatch(r"[A-Za-z0-9._-]{1,128}", supplied_id) else str(uuid4())
    )

    request.state.request_id = request_id
    started = time.perf_counter()

    try:
        path = request.url.path
        protected_path = (
            path == "/documents"
            or path.startswith("/documents/")
            or path == "/retrieval"
            or path.startswith("/retrieval/")
            or path == "/mcp"
            or path.startswith("/mcp/")
        )

        # Allow CORS preflight requests through.
        if protected_path and request.method != "OPTIONS":
            current_settings = getattr(
                request.app.state,
                "settings",
                None,
            )

            if current_settings is None or not current_settings.entra_auth_configured:
                response = JSONResponse(
                    status_code=503,
                    content={
                        "error": "authentication_unavailable",
                        "message": "Authentication is not configured.",
                        "request_id": request_id,
                    },
                )
            else:
                authorization = request.headers.get("Authorization", "")

                bearer_match = re.fullmatch(
                    r"(?i:Bearer) ([^\s]+)",
                    authorization,
                )

                if bearer_match is None:
                    response = JSONResponse(
                        status_code=401,
                        headers={"WWW-Authenticate": "Bearer"},
                        content={
                            "error": "authentication_required",
                            "message": "A valid bearer access token is required.",
                            "request_id": request_id,
                        },
                    )
                else:
                    try:
                        validator = getattr(
                            request.app.state,
                            "entra_token_validator",
                            None,
                        )

                        if validator is None:
                            validator = EntraTokenValidator(current_settings)
                            request.app.state.entra_token_validator = validator

                        principal = await run_in_threadpool(
                            validator.validate,
                            bearer_match.group(1),
                        )

                        request.state.principal = principal
                        response = await call_next(request)

                    except EntraValidationUnavailable as exc:
                        logger.warning(
                            "Entra validation unavailable | request_id=%s | error_type=%s",
                            request_id,
                            type(exc).__name__,
                        )

                        response = JSONResponse(
                            status_code=503,
                            content={
                                "error": "authentication_unavailable",
                                "message": "Authentication validation is temporarily unavailable.",
                                "request_id": request_id,
                            },
                        )

                    except EntraAuthenticationError as exc:
                        logger.info(
                            "Entra authentication rejected | request_id=%s | error_type=%s",
                            request_id,
                            type(exc).__name__,
                        )

                        response = JSONResponse(
                            status_code=401,
                            headers={"WWW-Authenticate": "Bearer"},
                            content={
                                "error": "invalid_access_token",
                                "message": "The access token is invalid or expired.",
                                "request_id": request_id,
                            },
                        )
        else:
            response = await call_next(request)

    except Exception:
        logger.exception(
            "Request processing failed | request_id=%s | method=%s | path=%s",
            request_id,
            request.method,
            request.url.path,
        )

        response = JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "message": "An unexpected server error occurred.",
                "request_id": request_id,
            },
        )

    duration_ms = (time.perf_counter() - started) * 1000

    response.headers["X-Request-ID"] = request_id

    logger.info(
        "HTTP request | request_id=%s | method=%s | path=%s | status=%s | duration_ms=%.2f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )

    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(
    request: Request,
    exc: HTTPException,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", str(uuid4()))

    return JSONResponse(
        status_code=exc.status_code,
        headers=exc.headers,
        content={
            "error": "http_error",
            "message": str(exc.detail),
            "request_id": request_id,
        },
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", str(uuid4()))

    return JSONResponse(
        status_code=422,
        content={
            "error": "validation_error",
            "message": "The request contains invalid or missing fields.",
            "request_id": request_id,
        },
    )


@app.exception_handler(Exception)
async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    request_id = getattr(request.state, "request_id", str(uuid4()))

    logger.exception(
        "Unhandled application error | request_id=%s | path=%s",
        request_id,
        request.url.path,
    )

    return JSONResponse(
        status_code=500,
        content={
            "error": "internal_server_error",
            "message": "An unexpected server error occurred.",
            "request_id": request_id,
        },
    )


@app.get("/", tags=["Root"])
async def root() -> dict:
    return {
        "application": settings.app_name,
        "status": "running",
        "version": app.version,
    }


app.include_router(health_router)
app.include_router(documents_router)
app.include_router(retrieval_router)
app.include_router(extraction_router)
