"""Run the Terra engine server: ``python -m terra.api [--host --port --data-dir --token]``.

This is the entrypoint the Tauri desktop shell spawns as the engine sidecar
(see docs/desktop.md §2 & §4). All logic lives in :func:`terra.api.app.main`.
"""

from __future__ import annotations

import sys

from terra.api.app import main

if __name__ == "__main__":
    sys.exit(main())
