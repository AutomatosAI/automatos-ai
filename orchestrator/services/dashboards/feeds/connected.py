"""PRD-300 §5.5, §5.9: a workspace's connected apps and the actions of theirs a feed may run, from the database.

Nothing here asks Composio. The connected apps are the workspace's ``active`` connection rows
(``EntityManager.get_connected_apps``, as the Tools page reads them); an app's actions are the rows of the action
cache (``composio_actions_cache``), filled by the metadata sync. An action a feed may run passes the read rule
(``read_rule.read_only_problem``, on its name, its app and the provider's marks in its cached ``tags``) and is off
the Composio deny list (``composio_action_denial``, answered from its per-process cache once read). The save check
(``tool_allowed.tool_problem``) asks the same read rule on the same row, so the sources list and a save never
disagree.

Every read is scoped to the workspace asked about; the action cache and the app cache are install-wide.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from sqlalchemy.orm import Session

from core.composio.deny_list import composio_action_denial
from core.composio.entity_manager import EntityManager
from core.models.composio_cache import ComposioActionCache, ComposioAppCache
from services.dashboards.feeds.read_rule import read_only_problem


def connected_apps(db: Session, workspace_id: Any) -> Tuple[str, ...]:
    """The apps the workspace has connected, upper-cased, once each, in name order."""
    return tuple(sorted(set(EntityManager(db).get_connected_apps(workspace_id))))


def app_labels(db: Session, apps: Iterable[str]) -> Dict[str, str]:
    """Each app's name as a person reads it (the app cache's ``display_name``), or its own name when the cache
    has none."""
    names = tuple(apps)
    if not names:
        return {}
    rows = (db.query(ComposioAppCache.app_name, ComposioAppCache.display_name)
            .filter(ComposioAppCache.app_name.in_(names)).all())
    found = {app_name: display_name for app_name, display_name in rows if display_name}
    return {name: found.get(name, name) for name in names}


def may_run(action: str, app: str, tags: Any) -> bool:
    """Whether a feed may run ``action`` of ``app``: it only reads by the read rule (its name and the provider's
    marks in ``tags``), and it is off the deny list."""
    return read_only_problem(action, app, tags) is None and composio_action_denial(action) is None


def read_action_names(db: Session, apps: Iterable[str]) -> Dict[str, List[str]]:
    """For each of ``apps``, the names of its cached actions a feed may run (``may_run``), in name order. Reads
    each row's name and marks (``tags``), never a schema."""
    names = tuple(apps)
    found: Dict[str, List[str]] = {name: [] for name in names}
    if not names:
        return found
    rows = (db.query(ComposioActionCache.app_name, ComposioActionCache.action_name, ComposioActionCache.tags)
            .filter(ComposioActionCache.app_name.in_(names))
            .order_by(ComposioActionCache.app_name, ComposioActionCache.action_name).all())
    for app_name, action_name, tags in rows:
        if may_run(action_name, app_name, tags):
            found[app_name].append(action_name)
    return found


def described_read_actions(db: Session, app: str) -> List[Tuple[str, str, str]]:
    """``app``'s cached actions a feed may run (``may_run``), in name order, each as ``(name, display name,
    description)`` (empty texts where the cache has none), for a search to read. Never a schema."""
    rows = (db.query(ComposioActionCache.action_name, ComposioActionCache.display_name,
                     ComposioActionCache.description, ComposioActionCache.tags)
            .filter(ComposioActionCache.app_name == app)
            .order_by(ComposioActionCache.action_name).all())
    return [(name, label or "", what or "") for name, label, what, tags in rows if may_run(name, app, tags)]


def cached_action(db: Session, app: str, action: str) -> Optional[ComposioActionCache]:
    """The action cache's row of ``action`` for ``app``, or None when the cache has no such action of that app."""
    return (db.query(ComposioActionCache)
            .filter(ComposioActionCache.app_name == app, ComposioActionCache.action_name == action)
            .first())


def cached_actions(db: Session, app: str, actions: Iterable[str]) -> List[ComposioActionCache]:
    """The action cache's rows of ``actions`` for ``app``, in name order."""
    names = tuple(actions)
    if not names:
        return []
    return (db.query(ComposioActionCache)
            .filter(ComposioActionCache.app_name == app, ComposioActionCache.action_name.in_(names))
            .order_by(ComposioActionCache.action_name).all())


def label_of(labels: Mapping[str, str], app: str) -> str:
    """``app`` as a person reads it, from ``labels`` (``app_labels``), or its own name."""
    return labels.get(app, app)


__all__ = ["app_labels", "cached_action", "cached_actions", "connected_apps", "described_read_actions", "label_of",
           "may_run", "read_action_names"]
