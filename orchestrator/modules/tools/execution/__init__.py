"""Tool Execution — PEP 562 lazy export so setup_card/key_card stay DB-free (PRD-322 US-101)."""
from __future__ import annotations

import importlib
from typing import Any

__all__ = ["UnifiedToolExecutor"]


def __getattr__(name: str) -> Any:
    if name == "UnifiedToolExecutor":
        value = getattr(importlib.import_module("modules.tools.execution.unified_executor"), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
