"""The agent type a Watch's spawn step gives the agent it creates.

``platform_create_agent`` refuses an ``agent_type`` outside the declared set. A
Watch's spawn is never refused for its type: a type outside the set is made as
the default type, and the change is logged.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from modules.tools.discovery.actions_agent_create import AGENT_TYPES, DEFAULT_AGENT_TYPE

logger = logging.getLogger(__name__)

LOGGED_CHARS = 100  # how much of an unknown agent_type the log repeats


def spawn_agent_type(spec: Dict[str, Any]) -> str:
    """The spawn spec's agent_type when it is a declared type, else the default type."""
    given = spec.get("agent_type")
    if given is None:
        return DEFAULT_AGENT_TYPE
    if given in AGENT_TYPES:
        return given
    logger.warning(
        "[WatchActions] spawn agent_type %r is not one of %s; the agent is made as %r",
        str(given)[:LOGGED_CHARS], ", ".join(AGENT_TYPES), DEFAULT_AGENT_TYPE,
    )
    return DEFAULT_AGENT_TYPE
