"""PRD-299 wave 4 (memory): ``platform_list_memory_profiles``'s handler.

It answers what ``GET /api/v1/memory/profiles`` answers, from the same function
(``modules.memory.memory_profiles.profiles_for_workspace``): each profile the workspace can pick, by slug, with
its name, description, focus, what to keep and skip, its examples and whether the platform seeded it, and
whether profiles apply on this install yet (``enabled``). Only the seeded profiles and the calling workspace's
own are read. The answer is the same on every turn: a profile's text is the workspace's own words, and the
table records no person.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from starlette.concurrency import run_in_threadpool

logger = logging.getLogger(__name__)

PROFILES_UNREAD = "The memory profiles could not be read just now. Try again later."


async def list_memory_profiles(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The memory profiles this workspace can pick, and whether profiles apply yet."""
    from modules.memory.memory_profiles import profiles_enabled, profiles_for_workspace

    try:
        profiles = await run_in_threadpool(profiles_for_workspace, db, workspace_id)
    except Exception:  # noqa: BLE001 — logged; the caller is told only that the list could not be read
        logger.exception("[memory-profiles] the profiles of workspace %s could not be read", workspace_id)
        return {"success": False, "error": PROFILES_UNREAD}
    return {"success": True, "profiles": profiles, "count": len(profiles), "enabled": profiles_enabled()}


__all__ = ["PROFILES_UNREAD", "list_memory_profiles"]
