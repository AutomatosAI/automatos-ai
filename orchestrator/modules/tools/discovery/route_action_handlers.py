"""PRD-299 Wave 4: the handlers of the actions written so every route has one, by action name.

Each part of wave 4 keeps its own table (``route_handlers_<part>.HANDLERS``); this is their union, which
``platform_executor.PLATFORM_HANDLERS`` takes in. A name in two tables stops the import: one action has one
handler.
"""
from __future__ import annotations

from typing import Callable, Dict, Mapping, Tuple

from modules.tools.discovery import (
    handlers_changes,
    handlers_dashboard_manage,
    handlers_rooms,
    route_handlers_agents_a,
    route_handlers_agents_b,
    route_handlers_knowledge_a,
    route_handlers_knowledge_b,
    route_handlers_marketplace_a,
    route_handlers_marketplace_b,
    route_handlers_memory,
    route_handlers_missions_a,
    route_handlers_missions_b,
    route_handlers_playbooks,
    route_handlers_sites_a,
    route_handlers_sites_b,
    route_handlers_sites_c,
    route_handlers_socials_a,
    route_handlers_socials_b,
)

_TABLES: Tuple[Mapping[str, Callable], ...] = (
    handlers_changes.HANDLERS,  # PRD-316
    handlers_dashboard_manage.HANDLERS,  # PRD-300, 15 Dec 2026
    handlers_rooms.HANDLERS,             # PRD-312 US-312-02: platform_create_room
    route_handlers_agents_a.HANDLERS,
    route_handlers_agents_b.HANDLERS,
    route_handlers_knowledge_a.HANDLERS,
    route_handlers_knowledge_b.HANDLERS,
    route_handlers_marketplace_a.HANDLERS,
    route_handlers_marketplace_b.HANDLERS,
    route_handlers_memory.HANDLERS,
    route_handlers_missions_a.HANDLERS,
    route_handlers_missions_b.HANDLERS,
    route_handlers_playbooks.HANDLERS,
    route_handlers_sites_a.HANDLERS,
    route_handlers_sites_b.HANDLERS,
    route_handlers_sites_c.HANDLERS,
    route_handlers_socials_a.HANDLERS,
    route_handlers_socials_b.HANDLERS,
)


def _union(tables: Tuple[Mapping[str, Callable], ...]) -> Dict[str, Callable]:
    """Every table's handlers in one; a name two tables hold is an error."""
    merged: Dict[str, Callable] = {}
    for table in tables:
        twice = sorted(set(table) & set(merged))
        if twice:
            raise RuntimeError(f"wave 4 action handlers named twice: {twice}")
        merged.update(table)
    return merged


ROUTE_ACTION_HANDLERS: Dict[str, Callable] = _union(_TABLES)

__all__ = ["ROUTE_ACTION_HANDLERS"]
