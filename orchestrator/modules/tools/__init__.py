"""
Tools Module
============

Tool registry, execution, and management.

Uses PEP 562 lazy exports (PRD-322 Wave 1, US-101) so importing stdlib-only
submodules like ``modules.tools.execution.setup_card`` or ``key_card`` does
not eagerly trigger database or router imports.
"""
from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_LAZY_EXPORTS: Dict[str, Tuple[str, str]] = {
    # Registry
    "ToolRegistry": ("modules.tools.registry", "ToolRegistry"),
    "ToolCategory": ("modules.tools.registry", "ToolCategory"),
    "SecurityLevel": ("modules.tools.registry", "SecurityLevel"),
    "ToolParameter": ("modules.tools.registry", "ToolParameter"),
    "ToolSpec": ("modules.tools.registry", "ToolSpec"),
    "ToolDefinition": ("modules.tools.registry", "ToolDefinition"),
    # Execution
    "UnifiedToolExecutor": ("modules.tools.execution", "UnifiedToolExecutor"),
    # Tool Router (shared layer — PRD-50)
    "ToolRouter": ("modules.tools.tool_router", "ToolRouter"),
    "get_tool_router": ("modules.tools.tool_router", "get_tool_router"),
    "get_tools_for_agent": ("modules.tools.tool_router", "get_tools_for_agent"),
    "get_tools_for_agent_async": ("modules.tools.tool_router", "get_tools_for_agent_async"),
    "execute_tool": ("modules.tools.tool_router", "execute_tool"),
    "execute_tool_with_validation": ("modules.tools.tool_router", "execute_tool_with_validation"),
    "validate_action_for_intent": ("modules.tools.tool_router", "validate_action_for_intent"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
