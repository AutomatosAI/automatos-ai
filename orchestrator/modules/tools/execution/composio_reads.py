"""What the action cache says about a connected app's action, for the policy plane (PRD-192).

The registry holds no permission level for a Composio action, so ``classify_action`` takes every one as an external
side effect: with the plane enforcing, listing an inbox would wait for a person's yes as a send does. The Balanced
policy lets a read run. What a read is was decided for dashboards (PRD-300 D6), and that rule is asked here as it is
(``services.dashboards.feeds.read_rule``): the provider's marks and the action's name, both from the action cache.

The Composio executor runs a name the cache holds as it is. A name it does not hold may be resolved onto another
action (``core.composio.resolved_action``: a suffix, a near-miss), so such a name is never a read, and a person is
never asked about it: their yes would be for a name that is not the action that runs (``runs_as_named``).
"""
from __future__ import annotations

import logging
from typing import Any, List, NamedTuple, Optional

logger = logging.getLogger(__name__)

READ = "read"


class Held(NamedTuple):
    """One cached action: its app, the name the executor runs it under, and the provider's marks."""

    app: str
    runs: str
    marks: Any


def read_level(db: Any, action: str, parameters: Any) -> Optional[str]:
    """``"read"`` when the action only reads by the read rule, else None: its class stays the caller's to say."""
    from services.dashboards.feeds.read_rule import read_only_problem

    try:
        held = _held(db, action, parameters)
    except Exception:  # noqa: BLE001 — logged; a call that cannot be told apart is an external side effect
        logger.warning("[composio-reads] the action cache could not be read for %s", action, exc_info=True)
        return None
    if held and all(read_only_problem(row.runs, row.app, row.marks) is None for row in held):
        return READ
    return None


def runs_as_named(db: Any, action: str, parameters: Any) -> bool:
    """Whether the executor runs this action under the name the call gives it. A cache that cannot be read raises."""
    return bool(_held(db, action, parameters))


def _held(db: Any, action: str, parameters: Any) -> List[Held]:
    """The cached actions this name finds (by name or slug, in the app the call names when it names one), when every
    one of them runs under this name; none otherwise, because the executor may take any of them."""
    from sqlalchemy import func, or_

    from core.models.composio_cache import ComposioActionCache as Cached

    lower, app = action.strip().lower(), _app_named(parameters)
    name, slug = lower.replace("-", "_"), lower.replace("_", "-")
    with db.begin_nested():  # a failed read never poisons the caller's transaction
        rows = (db.query(Cached.app_name, Cached.action_name, Cached.tags)
                .filter(or_(func.lower(Cached.action_name).in_([lower, name]),
                            func.lower(Cached.action_slug).in_([lower, slug]))).all())
    held = [_as_run(row_app, row_name, marks) for row_app, row_name, marks in rows
            if app in (None, str(row_app).upper())]
    return held if all(row.runs == name.upper() for row in held) else []


def _as_run(app: Any, action: Any, marks: Any) -> Held:
    """A cached row as the executor runs it: a name without its app's in front (a display name) gets it."""
    app, action = str(app).upper(), str(action).upper()
    return Held(app, action if action.startswith(f"{app}_") else f"{app}_{action.replace(' ', '_')}", marks)


def _app_named(parameters: Any) -> Optional[str]:
    """The app the call names beside its action, upper case, or None when it names none."""
    named = (parameters.get("app_name") or parameters.get("app")) if isinstance(parameters, dict) else None
    return str(named).strip().upper() if named else None


__all__ = ["READ", "read_level", "runs_as_named"]
