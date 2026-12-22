"""Whether a connected app's action only reads, for the policy plane (PRD-192).

The registry holds no permission level for a Composio action, so ``classify_action`` takes every one as an external
side effect: with the plane enforcing, listing an inbox would wait for a person's yes as a send does. The Balanced
policy lets a read run. What a read is was decided for dashboards (PRD-300 D6), and that rule is asked here as it is
(``services.dashboards.feeds.read_rule``): the provider's marks and the action's name, both from the action cache.

Only an action the cache holds under exactly this name, in the app the call names, is a read. The Composio executor
runs such a name as it is; a name it does not hold may be resolved onto another action (``core.composio.resolved_action``),
so it stays an external side effect, as does one the cache could not be asked about.
"""
from __future__ import annotations

import logging
from typing import Any, List, Optional, Tuple

logger = logging.getLogger(__name__)

READ = "read"


def read_level(db: Any, action: str, parameters: Any) -> Optional[str]:
    """``"read"`` when the action only reads by the read rule, else None: its class stays the caller's to say."""
    from services.dashboards.feeds.read_rule import read_only_problem

    try:
        rows = _cached(db, action, _app_named(parameters))
    except Exception:  # noqa: BLE001 — logged; a call that cannot be told apart is an external side effect
        logger.warning("[composio-reads] the action cache could not be read for %s", action, exc_info=True)
        return None
    if rows and all(read_only_problem(action, app, tags) is None for app, tags in rows):
        return READ
    return None


def _app_named(parameters: Any) -> Optional[str]:
    """The app the call names beside its action, upper case, or None when it names none."""
    named = (parameters.get("app_name") or parameters.get("app")) if isinstance(parameters, dict) else None
    return str(named).strip().upper() or None if named else None


def _cached(db: Any, action: str, app: Optional[str]) -> List[Tuple[str, Any]]:
    """(app, marks) of every cached action with exactly this name, in ``app`` when the call names one."""
    from sqlalchemy import func

    from core.models.composio_cache import ComposioActionCache as Cached

    with db.begin_nested():  # a failed read never poisons the caller's transaction
        rows = db.query(Cached.app_name, Cached.tags).filter(func.upper(Cached.action_name) == action.upper()).all()
    return [(name, tags) for name, tags in rows if app is None or str(name).upper() == app]


__all__ = ["READ", "read_level"]
