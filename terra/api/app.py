"""FastAPI application factory for the Terra engine (WS6).

The app is constructed via :func:`create_app`, which takes a
:class:`~terra.api.routes.TerraService` implementation. This keeps the HTTP
layer fully decoupled from the concrete engine: production wires the real
service (WS1 write path + WS2 traversal + WS3 retrieval) via
:func:`build_default_service`; tests inject an in-memory fake.

Run in production with::

    uvicorn --factory terra.api.app:get_asgi_app

(The ``--factory`` form defers service construction to runtime so importing this
module never requires the rest of the engine to be installed.)
"""

from __future__ import annotations

import logging
import secrets
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from terra.api.routes import (
    ErrorResponse,
    HealthResponse,
    InvalidRequestError,
    TerraAPIError,
    TerraService,
    build_desktop_router,
    build_router,
)
from terra.core.interfaces import (
    ConcurrencyError,
    LockHeldError,
    LockLostError,
    NoteNotFoundError,
    StoreError,
    TerraError,
)

__all__ = ["create_app", "build_default_service", "get_asgi_app", "main"]

logger = logging.getLogger("terra.api")

API_VERSION = "0.1.0"

# Returned to clients for any 5xx. The real exception (which may carry DB DSNs,
# file paths, or other internal detail) is written to the server log only —
# never to the response body (Reviewer 2: str(exc) leaks internals).
_GENERIC_5XX_MESSAGE = "An internal engine error occurred; see server logs."

# The macOS Tauri webview origin (docs/desktop.md §2). The engine binds loopback
# only, so allowing this cross-origin caller is safe for the single-user desktop.
DEFAULT_CORS_ORIGINS = ["tauri://localhost", "http://localhost", "http://127.0.0.1"]

# Paths reachable without a bearer token even when auth is enabled: readiness
# polling (the desktop splash polls /health before it has wired the token) and
# the self-documenting OpenAPI surface.
_AUTH_EXEMPT_PATHS = frozenset(
    {"/health", "/healthz", "/v1/info", "/docs", "/redoc", "/openapi.json"}
)

# Map core engine errors (terra.core.interfaces.TerraError subclasses) onto the
# HTTP status + stable error code the API returns. Order matters: most specific
# first. Anything not listed falls back to 500 via the TerraError base handler.
_CORE_ERROR_MAP: list[tuple[type[TerraError], int, str]] = [
    (NoteNotFoundError, status.HTTP_404_NOT_FOUND, "not_found"),
    (LockHeldError, status.HTTP_423_LOCKED, "note_locked"),
    (ConcurrencyError, status.HTTP_409_CONFLICT, "conflict"),
    (LockLostError, status.HTTP_409_CONFLICT, "lock_lost"),
    (StoreError, status.HTTP_503_SERVICE_UNAVAILABLE, "store_error"),
]


def _envelope(status_code: int, code: str, message: str, details: dict[str, Any]) -> JSONResponse:
    payload = ErrorResponse(code=code, message=message, details=details)
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def _map_core_error(exc: TerraError) -> JSONResponse:
    for err_type, http_status, code in _CORE_ERROR_MAP:
        if isinstance(exc, err_type):
            if http_status >= 500:
                # 5xx: log the real error, return a generic message (no leak).
                logger.error("Terra engine error [%s]", code, exc_info=exc)
                return _envelope(http_status, code, _GENERIC_5XX_MESSAGE, {})
            # 4xx: the domain message (e.g. "Note 'x' not found") is safe to return.
            return _envelope(http_status, code, str(exc), {})
    # Unknown engine error: treat as 500 — log internally, generic to the client.
    logger.error("Unhandled Terra engine error", exc_info=exc)
    return _envelope(
        status.HTTP_500_INTERNAL_SERVER_ERROR, "internal_error", _GENERIC_5XX_MESSAGE, {}
    )


def create_app(
    service: TerraService | None = None,
    *,
    title: str = "Terra API",
    enable_docs: bool = True,
    auth_token: str | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Build the Terra FastAPI application.

    Args:
        service: The engine facade the API delegates to. If ``None``, requests
            that need the engine fail with a clear 503 until one is configured
            (useful for serving docs before the foundation is wired).
        title: OpenAPI title.
        enable_docs: Whether to expose ``/docs`` and ``/redoc``.
        auth_token: Optional per-launch bearer token. When set, every route
            except the readiness/doc paths requires ``Authorization: Bearer
            <token>``. When ``None`` (the single-user desktop default), auth is
            disabled. The Tauri shell passes this via ``--token``/env so another
            local user cannot reach the loopback engine.
        cors_origins: Allowed CORS origins; defaults to the Tauri webview origin
            plus loopback (docs/desktop.md §2).

    Returns:
        A configured :class:`fastapi.FastAPI` instance.
    """

    @asynccontextmanager
    async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Open the engine's stores on the serving event loop (async-store
        # connections are loop-bound, so this can't happen at construction time).
        # The in-memory test fake has no initialize/aclose — guarded with getattr.
        svc = app.state.service
        initialize = getattr(svc, "initialize", None)
        if initialize is not None:
            await initialize()
        try:
            yield
        finally:
            aclose = getattr(svc, "aclose", None)
            if aclose is not None:
                await aclose()

    app = FastAPI(
        title=title,
        version=API_VERSION,
        summary="Local-first, git-auditable memory layer for AI agents.",
        docs_url="/docs" if enable_docs else None,
        redoc_url="/redoc" if enable_docs else None,
        lifespan=_lifespan,
    )
    app.state.service = service
    app.state.auth_token = auth_token

    # -- CORS (desktop webview origin) --------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins if cors_origins is not None else DEFAULT_CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -- per-launch bearer token (enforced only when configured) ------------
    @app.middleware("http")
    async def _enforce_auth(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        token = app.state.auth_token
        if token is not None and request.method != "OPTIONS":
            path = request.url.path
            if path not in _AUTH_EXEMPT_PATHS:
                header = request.headers.get("authorization", "")
                presented = header[7:] if header.lower().startswith("bearer ") else ""
                # constant-time compare to avoid leaking the token via timing.
                if not presented or not secrets.compare_digest(presented, token):
                    return _envelope(
                        status.HTTP_401_UNAUTHORIZED,
                        "unauthorized",
                        "Missing or invalid bearer token.",
                        {},
                    )
        return await call_next(request)

    # -- exception handlers: uniform JSON envelopes for every error class ----
    @app.exception_handler(TerraAPIError)
    async def _handle_api_error(_: Request, exc: TerraAPIError) -> JSONResponse:
        return _envelope(exc.status_code, exc.code, exc.message, exc.details)

    @app.exception_handler(TerraError)
    async def _handle_core_error(_: Request, exc: TerraError) -> JSONResponse:
        return _map_core_error(exc)

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Surface pydantic validation issues through the same envelope shape.
        return _envelope(
            InvalidRequestError.status_code,
            InvalidRequestError.code,
            "Request validation failed.",
            {"errors": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(_: Request, exc: Exception) -> JSONResponse:
        # Last-resort handler for non-Terra bugs: log the traceback server-side,
        # return a generic 500 so no internal detail (stack, paths) reaches the
        # client. Terra* handlers above are more specific and take precedence.
        logger.error("Unhandled exception", exc_info=exc)
        return _envelope(
            status.HTTP_500_INTERNAL_SERVER_ERROR,
            "internal_error",
            _GENERIC_5XX_MESSAGE,
            {},
        )

    # -- health -------------------------------------------------------------
    @app.get("/healthz", response_model=HealthResponse, tags=["meta"])
    async def healthz() -> HealthResponse:
        ready = app.state.service is not None
        return HealthResponse(
            status="ok" if ready else "degraded",
            service_ready=ready,
            version=API_VERSION,
        )

    # Desktop readiness endpoint (docs/desktop.md §2): {status, version}.
    # Adds a `degraded_embedder` flag when the non-semantic hashing fallback is
    # active (TERRA_EMBEDDER_DIR unset) so degraded search quality is never
    # silent. The base shape stays {status, version} when the embedder is fine.
    @app.get("/health", tags=["meta"])
    async def health() -> dict[str, Any]:
        body: dict[str, Any] = {"status": "ok", "version": API_VERSION}
        svc = app.state.service
        if svc is not None and getattr(svc, "has_semantic_embedder", True) is False:
            body["degraded_embedder"] = True
            body["embedder"] = getattr(svc, "embedder_model_id", "unknown")
        return body

    @app.get("/v1/info", tags=["meta"])
    async def info() -> dict[str, Any]:
        return {
            "name": "terra",
            "version": API_VERSION,
            "service_ready": app.state.service is not None,
            "principles": "markdown=truth; vector=derived index; relational=ops",
        }

    app.include_router(build_router(), prefix="/v1")
    # Desktop UI surface (docs/desktop.md §2), unprefixed, same facade.
    app.include_router(build_desktop_router())
    return app


def build_default_service(
    *, data_dir: str | None = None, distribution: str | None = None
) -> TerraService:
    """Construct the production service by wiring WS1/WS2/WS3/WS5.

    This is the single integration seam between WS6 and the rest of the engine.
    The concrete wiring lives in WS9's ``terra.core.service.build_service`` (which
    the same author owns). Imports are deferred so this module can be imported
    (and docs served, and WS6 unit-tested) before the engine is wired.

    Args:
        data_dir: Root data directory (markdown tree + embedded stores) for the
            desktop distribution. Passed through to ``build_service``.
        distribution: ``"server"`` or ``"desktop"`` store selection; ``None``
            lets ``build_service`` decide from config/env.

    Raises:
        ServiceUnavailableError: with an actionable message if the engine
            service is not yet importable.
    """

    from terra.api.routes import ServiceUnavailableError

    try:
        from terra.core import service as core_service
    except ImportError as exc:  # engine service not wired yet
        raise ServiceUnavailableError(
            "Terra engine service is not available yet (WS1 write path / "
            "WS3 retrieval not wired). Provide a TerraService to create_app(), "
            "or wait for the core build."
        ) from exc

    return core_service.build_service(data_dir=data_dir, distribution=distribution)


def get_asgi_app() -> FastAPI:
    """ASGI factory for ``uvicorn --factory terra.api.app:get_asgi_app``.

    Attempts to wire the real engine; if it is not available yet, serves the API
    with no service configured (health reports ``degraded`` and engine routes
    return 503) so the surface is still inspectable.
    """

    from terra.api.routes import ServiceUnavailableError

    try:
        service: TerraService | None = build_default_service()
    except ServiceUnavailableError:
        service = None
    return create_app(service)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the engine sidecar (docs/desktop.md §2 & §4).

    The Tauri shell launches the engine as
    ``terra-engine --host 127.0.0.1 --port <port> --data-dir <dir>`` (and may
    pass ``--token`` so another local user cannot reach the loopback engine).

    Returns the process exit code.
    """

    import argparse
    import logging
    import os

    import uvicorn

    parser = argparse.ArgumentParser(prog="terra.api", description="Terra engine server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (loopback only on desktop).")
    parser.add_argument("--port", type=int, default=8787, help="Bind port.")
    parser.add_argument(
        "--data-dir", default=None, help="Root data dir (markdown + embedded stores)."
    )
    parser.add_argument(
        "--distribution",
        choices=["server", "desktop"],
        default=None,
        help="Store selection; defaults to config/env.",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("TERRA_AUTH_TOKEN"),
        help="Per-launch bearer token; falls back to $TERRA_AUTH_TOKEN.",
    )
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args(argv)

    log = logging.getLogger("terra.api")
    logging.basicConfig(level=args.log_level.upper())

    from terra.api.routes import ServiceUnavailableError

    try:
        service: TerraService | None = build_default_service(
            data_dir=args.data_dir, distribution=args.distribution
        )
    except ServiceUnavailableError as exc:
        # The engine service (WS9) is not wired yet — start degraded rather than
        # crash, so the desktop splash still gets a healthy /health and a clear
        # 503 on engine routes.
        log.warning("Starting in DEGRADED mode: %s", exc)
        service = None

    app = create_app(service, auth_token=args.token)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0
