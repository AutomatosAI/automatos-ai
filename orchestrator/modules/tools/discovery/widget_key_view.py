"""PRD-299 wave 3: ``platform_get_widget_config`` as a server key holding ``widgets:read`` reads it.

On a server key's turn the answer is the public config the widget is served (``api.widgets.config
.resolve_widget_config``: the oldest Site's settings when they are not empty, else the workspace's, with the AI notice
the server builds), so a key reads what visitors get and what its own change set (``widget_key_source``). The
answer leaves out:

- **the callback block** (``callback``): where the widget's callbacks go (a webhook address, a chat's id) is the
  owner's, and a key reads none of it;
- **the keys a key does not set**: ``configurable_keys`` names the two visitor settings a key holding
  ``widgets:write`` may set (``widget_key_writes.KEYS_SETTINGS``), not the owner's.

The AI notice is given as the handler builds it. A failed read reads as one fixed sentence (``NOT_READ``); its text
goes to the server's log. Pure: each answer is a new one, built from the one given. Every other turn reads the
answer exactly as before.
"""
from __future__ import annotations

import functools
import logging
from typing import Any, Awaitable, Callable, Dict, Mapping

logger = logging.getLogger(__name__)

Handler = Callable[[Any, Any, Dict[str, Any]], Awaitable[Dict[str, Any]]]

CONFIG_FIELD = "widget_config"
KEYS_FIELD = "configurable_keys"
CALLBACK = "callback"
NOT_READ = "The widget's settings could not be read. The details are in the server's log."


def config_as_a_key_reads_it(answer: Any) -> Any:
    """``platform_get_widget_config``'s answer as a server key's turn reads it (see the module); any other turn's,
    as it is."""
    from core.security.surface import server_key_turn
    from modules.tools.discovery.widget_key_writes import KEYS_SETTINGS

    if not server_key_turn() or not isinstance(answer, Mapping):
        return answer
    if answer.get("success") is not True:
        logger.warning("[prd299-widgets] a key's read of the widget settings failed: %s", answer.get("error"))
        return {"success": False, "error": NOT_READ}
    config = answer.get(CONFIG_FIELD)
    seen = {k: v for k, v in config.items() if k != CALLBACK} if isinstance(config, Mapping) else {}
    return {**answer, CONFIG_FIELD: seen, KEYS_FIELD: list(KEYS_SETTINGS)}


def _served_answer(db: Any, workspace_id: Any) -> Dict[str, Any]:
    from modules.tools.discovery.widget_key_source import served_config

    try:
        return served_config(db, workspace_id)
    except Exception:
        logger.exception("[prd299-widgets] a key's read of the widget settings failed")
        return {"success": False, "error": NOT_READ}


def read_as_a_key_reads_it(handler: Handler) -> Handler:
    """Wrap ``platform_get_widget_config``: on a server key's turn the answer is the config the widget is served
    (``widget_key_source.served_config``), through ``config_as_a_key_reads_it``; every other turn's is the
    handler's."""
    @functools.wraps(handler)
    async def wrapped(db: Any, workspace_id: Any, params: Dict[str, Any]) -> Dict[str, Any]:
        from core.security.surface import server_key_turn

        if not server_key_turn():
            return await handler(db, workspace_id, params)
        return config_as_a_key_reads_it(_served_answer(db, workspace_id))
    return wrapped


__all__ = ["CALLBACK", "CONFIG_FIELD", "KEYS_FIELD", "NOT_READ", "config_as_a_key_reads_it", "read_as_a_key_reads_it"]
