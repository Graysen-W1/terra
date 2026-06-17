"""Terra public API + SDK (WS6).

This package is the model-agnostic boundary of the Terra engine:

* :mod:`terra.api.app` — FastAPI application factory.
* :mod:`terra.api.routes` — typed pydantic request/response models (reusing the
  canonical :mod:`terra.core.models` types), the ``TerraService`` facade
  Protocol, and the HTTP router.
* :mod:`terra.api.sdk` — synchronous, typed Python client.
* :mod:`terra.api.adapters` — model-agnostic agent integration adapters.

All store mutations go through the ``TerraService`` facade, which in production
routes note writes through WS1's write path only.
"""

from __future__ import annotations

from terra.api.app import create_app
from terra.api.routes import (
    ResourceNotFoundError,
    ServiceUnavailableError,
    TerraAPIError,
    TerraService,
)
from terra.api.sdk import TerraClient, TerraClientError

__all__ = [
    "create_app",
    "TerraService",
    "TerraClient",
    "TerraClientError",
    "TerraAPIError",
    "ResourceNotFoundError",
    "ServiceUnavailableError",
]
