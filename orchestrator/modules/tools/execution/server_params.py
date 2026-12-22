"""The parameters the platform executor sets itself on a call (``PlatformActionExecutor.execute``).

The executor (with ``exec_platform``, for ``_agent_id`` and ``_agent_name``) strips each of these from what
the model sent and puts its own value back, so a value under
one of these names is never the model's. Every other name, including one with a leading underscore, is the
caller's. Stdlib only.
"""
from __future__ import annotations

SERVER_PARAMS = frozenset({
    "_agent_id", "_agent_name", "_assign_lane", "_caller_is_admin", "_caller_is_super_admin", "_created_by",
    "_dashboard_maker", "_driving_super_admin", "_driving_user_id", "_held_dashboard", "_origin_chat_id", "_turn_drafts", "_turn_id",
    "_user_id",
})

__all__ = ["SERVER_PARAMS"]
