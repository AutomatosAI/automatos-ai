"""PRD-299 wave 4: ``platform_uninstall_skill``, a Marketplace skill switched off for the workspace.

It calls the one function ``DELETE /api/workspaces/{id}/skills/{skill_id}`` calls
(``services.workspace_skill_switch.disable_skill``): the workspace's switch for the skill is deleted and every
agent of the workspace that held it loses it, in one commit. A skill the workspace has not switched on changes
nothing and is answered in the route's words. On a server key's turn the key's rule is held again on the run
after the yes (``skill_uninstall_key_writes``). The database work runs in the threadpool; a call that fails is
rolled back, logged and answered with one sentence.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

SKILL_ID = "skill_id"
NOT_ENABLED = "Skill is not enabled for this workspace"  # the route's own words for its 404
NOT_SWITCHED_OFF = "The skill could not be switched off just now. Try again later."


def _failed(error: str) -> Dict[str, Any]:
    return {"success": False, "error": error}


def _switch_off(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    from core.security.surface import server_key_turn
    from modules.tools.discovery.agent_read_args import whole_number
    from modules.tools.discovery.skill_uninstall_key_writes import NAME_THE_SKILL, uninstall_refusal
    from services.workspace_skill_switch import disable_skill

    if server_key_turn():
        refused = uninstall_refusal(db, workspace_id, params)
        if refused:
            return _failed(refused)
    skill_id = whole_number(params.get(SKILL_ID))
    if skill_id is None or skill_id < 1:
        return _failed(NAME_THE_SKILL)
    switched_off = disable_skill(db, workspace_id, skill_id)
    if switched_off is None:
        return _failed(NOT_ENABLED)
    return {"success": True, "skill_id": skill_id, "agents_unassigned": switched_off["agents_unassigned"]}


async def uninstall_skill(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """Switch a Marketplace skill off for the workspace; every agent that held it loses it."""
    try:
        return await run_in_threadpool(_switch_off, db, workspace_id, dict(params or {}))
    except Exception:  # noqa: BLE001 — logged and rolled back; answered with one sentence
        logger.exception("[skill-uninstall] a skill could not be switched off in workspace %s", workspace_id)
        db.rollback()
        return _failed(NOT_SWITCHED_OFF)


__all__ = ["NOT_ENABLED", "NOT_SWITCHED_OFF", "uninstall_skill"]
