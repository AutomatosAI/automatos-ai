"""PRD-299 wave 4: ``platform_list_routing_rules``, the workspace's active routing rules as
``GET /api/routing/rules`` lists them (``services.routing_rules.active_rules``), at most ``limit`` (1 to 200, 100
by default).

A rule gives the agent or Playbook it routes to by id only, as the route does; the owner's pattern and keywords
are given as written. Every caller reads the same answer, a server key holding ``routing:read`` included. A
listing that fails is logged and answered with one sentence.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from starlette.concurrency import run_in_threadpool

from modules.tools.discovery.agent_read_args import bounded_limit

logger = logging.getLogger(__name__)

RULES_DEFAULT, RULES_MOST = 100, 200
RULES_UNREAD = "The routing rules could not be read just now. Try again later."


async def list_routing_rules(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The workspace's active routing rules: ``{"rules": [...], "count"}``."""
    from services.routing_rules import active_rules

    limit, refusal = bounded_limit((params or {}).get("limit"), RULES_DEFAULT, RULES_MOST)
    if refusal:
        return {"success": False, "error": refusal}
    try:
        rules = await run_in_threadpool(active_rules, db, workspace_id, limit)
    except Exception:  # noqa: BLE001 — logged; answered with one sentence
        logger.exception("[routing] the routing rules of workspace %s could not be read", workspace_id)
        return {"success": False, "error": RULES_UNREAD}
    return {"success": True, "rules": rules, "count": len(rules)}


__all__ = ["RULES_DEFAULT", "RULES_MOST", "RULES_UNREAD", "list_routing_rules"]
