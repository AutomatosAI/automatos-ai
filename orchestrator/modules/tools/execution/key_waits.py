"""PRD-299 Wave 3 (section 5.5): a server key's call that waits for a person only when the call says so.

Most actions that wait for a person wait on every call of a key's (``WAITS_FOR_A_PERSON``, or the registry's
own confirmation). A few wait only for what a person must see first: a blog post that goes live, a change to
a post already public. ``core.security.server_key_actions.WAITS_WHEN_ITS_CALL_SAYS`` names them, and each
one's category module says, for one call, whether it waits: its ``key_waits(db, workspace_id, action,
params) -> bool`` (``WHEN_HOMES``). The confirmation gate asks here after its own rule
(``confirmation_gate._a_keys_call_that_says_so``), so such a call raises its approval, is opened only by its
resume and runs once, as every waiting call of a key's does (``key_asks``).

A call that cannot be judged waits. Every other turn, and every other action, is untouched.
"""
from __future__ import annotations

import importlib
import logging
from typing import Any, Mapping

logger = logging.getLogger(__name__)

KEY_WAITS = "key_waits"
BLOG = "modules.tools.discovery.blog_key_writes"
# The module whose ``key_waits`` judges each action's call.
WHEN_HOMES: Mapping[str, str] = {
    "platform_publish_blog_post": BLOG,
    "platform_update_blog_post": BLOG,
    # PRD-299 Wave 4
    "platform_create_site": "modules.tools.discovery.site_key_writes",
    "platform_generate_document": "modules.tools.discovery.document_generate_key_view",
    "platform_set_agent_plugins": "modules.tools.discovery.agent_config_key_writes",
    "platform_set_blog_post_status": "modules.tools.discovery.blog_status_key_writes",
    "platform_set_social_plan_status": "modules.tools.discovery.social_plan_key_writes",
    "platform_update_scheduled_task_status": "modules.tools.discovery.scheduled_task_status_key_writes",
    "platform_update_site": "modules.tools.discovery.site_key_writes",
    "platform_update_social_plan": "modules.tools.discovery.social_plan_key_writes",
}


def this_call_waits(db: Any, workspace_id: Any, action: str, params: Any) -> bool:
    """On a server key's turn, whether this call of ``action`` waits for a person because of what it says.
    False on every other turn and for every action not on ``WAITS_WHEN_ITS_CALL_SAYS``; True when the call
    cannot be judged."""
    from core.security.server_key_actions import WAITS_WHEN_ITS_CALL_SAYS
    from core.security.surface import server_key_turn

    if action not in WAITS_WHEN_ITS_CALL_SAYS or not server_key_turn():
        return False
    try:
        judge = getattr(importlib.import_module(WHEN_HOMES[action]), KEY_WAITS)
        return bool(judge(db, workspace_id, action, params if isinstance(params, dict) else {}))
    except Exception:  # noqa: BLE001 — logged; a call that cannot be judged waits for a person
        logger.exception("[key-waits] could not judge %s on a server key's turn; it waits for a person", action)
        return True


__all__ = ["KEY_WAITS", "WHEN_HOMES", "this_call_waits"]
