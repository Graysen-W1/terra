"""Model-agnostic agent integration adapters for Terra (WS6)."""

from __future__ import annotations

from terra.api.adapters.agent_adapter import TOOL_DEFINITIONS, TerraMemoryAdapter

__all__ = ["TerraMemoryAdapter", "TOOL_DEFINITIONS"]
