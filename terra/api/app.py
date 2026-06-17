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

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from terra.api.routes import (
    ErrorResponse,
    HealthResponse,
    InvalidRequestError,
    TerraAPIError,
    TerraService,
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

__all__ = ["create_app", "build_default_service", "get_asgi_app"]

API_VERSION = "0.1.0"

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
            return _envelope(http_status, code, str(exc), {})
    # Unknown engine error: do not leak internals, but stay honest about failure.
    return _envelope(
        status.HTTP_500_INTERNAL_SERVER_ERROR, "internal_error", str(exc), {}
    )


def create_app(
    service: TerraService | None = None,
    *,
    title: str = "Terra API",
    enable_docs: bool = True,
) -> FastAPI:
    """Build the Terra FastAPI application.

    Args:
        service: The engine facade the API delegates to. If ``None``, requests
            that need the engine fail with a clear 503 until one is configured
            (useful for serving docs before the foundation is wired).
        title: OpenAPI title.
        enable_docs: Whether to expose ``/docs`` and ``/redoc``.

    Returns:
        A configured :class:`fastapi.FastAPI` instance.
    """

    app = FastAPI(
        title=title,
        version=API_VERSION,
        summary="Local-first, git-auditable memory layer for AI agents.",
        docs_url="/docs" if enable_docs else None,
        redoc_url="/redoc" if enable_docs else None,
    )
    app.state.service = service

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

    # -- health -------------------------------------------------------------
    @app.get("/healthz", response_model=HealthResponse, tags=["meta"])
    async def healthz() -> HealthResponse:
        ready = app.state.service is not None
        return HealthResponse(
            status="ok" if ready else "degraded",
            service_ready=ready,
            version=API_VERSION,
        )

    @app.get("/v1/info", tags=["meta"])
    async def info() -> dict[str, Any]:
        return {
            "name": "terra",
            "version": API_VERSION,
            "service_ready": app.state.service is not None,
            "principles": "markdown=truth; vector=derived index; relational=ops",
        }

    app.include_router(build_router(), prefix="/v1")
    return app


def build_default_service() -> TerraService:
    """Construct the production service by wiring WS1/WS2/WS3.

    This is the single integration seam between WS6 and the rest of the engine.
    Imports are deferred so this module can be imported (and docs served, and
    WS6 unit-tested) before the dependent workstreams are committed.

    Raises:
        ServiceUnavailableError: with an actionable message if the engine
            modules are not yet available.
    """

    from terra.api.routes import ServiceUnavailableError

    try:
        # NOTE(WS6->engine): the concrete service that wires WS1's write path,
        # WS2's traversal/layout, and WS3's hybrid retrieval onto the
        # ``TerraService`` Protocol is owned outside WS6. When it lands, expose a
        # ``build_service()`` factory and import it here. Until then we fail
        # loudly rather than silently writing the stores incorrectly.
        from terra.core import service as core_service  # type: ignore[attr-defined]
    except ImportError as exc:  # engine service not wired yet
        raise ServiceUnavailableError(
            "Terra engine service is not available yet (WS1 write path / "
            "WS3 retrieval not wired). Provide a TerraService to create_app(), "
            "or wait for the core build."
        ) from exc

    return core_service.build_service()  # type: ignore[no-any-return]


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
