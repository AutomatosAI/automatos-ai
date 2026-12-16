"""Shared helpers for the PRD-300 Wave 1 feed tests (§5.5, §5.9).

* ``app_name`` gives an app name no other test uses, so a row of the install-wide app cache never collides.
* ``cache_app`` and ``cache_action`` add rows of ``composio_apps_cache`` and ``composio_actions_cache`` as the
  metadata sync stores them (an action with the provider's marks in ``tags`` when a test gives them); ``connect``
  adds the workspace's Composio entity (when it has none) and an ``active`` connection to each app, as a finished
  sign-in leaves them. Each only flushes: the test's savepoint session is
  rolled back at the end.
* ``deny`` sets the Composio deny list to ``actions`` by its one reading seam (``deny_list._read_denied_actions``,
  as ``test_prd251_deny_list_cache.py`` does), restored by ``monkeypatch``; conftest empties its cache around
  every test.
* ``tool_feed``, ``module_feed`` and ``automatos_feed`` build a checked ``Feed`` of each kind.
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Mapping, Optional

import core.composio.deny_list as deny_list
from core.models.composio import ComposioConnection, ComposioEntity
from core.models.composio_cache import ComposioActionCache, ComposioAppCache
from services.dashboards.feeds.definition import Feed, checked_feed

ACTIVE = "active"
COUNT_ORDERS = {"kind": "count", "rows": "/orders"}
COUNT_RECORDS = {"kind": "count", "rows": "/records"}
TOTAL_TASKS = {"kind": "value", "field": "/total_tasks"}
ORDERS_SCHEMA = {"type": "object", "properties": {"limit": {"type": "integer"},
                                                  "created_at_min": {"type": "string"}}}
ORDERS_OUTPUT = {"type": "object", "properties": {"orders": {"type": "array"}}}


def app_name() -> str:
    """An app name no other test uses: ``TESTSHOP`` and eight hex digits, in upper case."""
    return f"TESTSHOP{uuid.uuid4().hex[:8].upper()}"


def cache_app(db, app: str, label: str = "Test Shop") -> None:
    """The app's row of the app cache."""
    db.add(ComposioAppCache(app_name=app, app_slug=app.lower(), display_name=label, categories=[], auth_schemes=[]))
    db.flush()


def cache_action(db, app: str, action: str, *, parameters: Any = None, response_schema: Any = None,
                 description: str = "Lists the shop's orders.", tags: Any = None, metadata: Any = None) -> None:
    """One action of the app in the action cache, with its input and output schemas, the provider's marks
    (``tags``: none when left out, as a row the sync found no marks for) and the rest of what the catalogue gave
    (``metadata``, where a synced row holds ``input_parameters`` and ``output_parameters``)."""
    db.add(ComposioActionCache(
        app_name=app, action_name=action, action_slug=action.lower().replace("_", "-"),
        display_name=action.replace("_", " ").title(), description=description,
        parameters={} if parameters is None else parameters,
        response_schema={} if response_schema is None else response_schema,
        tags=[] if tags is None else tags, action_metadata=metadata or {},
    ))
    db.flush()


def connect(db, ws, *apps: str, status: str = ACTIVE) -> None:
    """The workspace's Composio entity (made when it has none) and a connection to each app with ``status``."""
    entity = db.query(ComposioEntity).filter(ComposioEntity.workspace_id == ws).first()
    if entity is None:
        entity = ComposioEntity(workspace_id=ws, composio_entity_id=str(ws))
        db.add(entity)
        db.flush()
    for app in apps:
        db.add(ComposioConnection(entity_id=entity.id, app_name=app, status=status,
                                  connection_id=f"ca_test_{app.lower()}"))
    db.flush()


def deny(monkeypatch, *actions: str) -> None:
    """The Composio deny list holds ``actions`` (none: an empty list), read afresh."""
    monkeypatch.setattr(deny_list, "_read_denied_actions", lambda: json.dumps(list(actions)))
    deny_list.reset_cache()


def tool_feed(app: str, action: str, params: Optional[Mapping[str, Any]] = None, key: str = "orders",
              every: Optional[int] = None) -> Feed:
    """A checked tool feed of ``app``'s ``action`` that counts its orders."""
    source: dict = {"kind": "tool", "app": app, "action": action}
    if params is not None:
        source["params"] = dict(params)
    definition: dict = {"source": source, "shape": dict(COUNT_ORDERS)}
    if every is not None:
        definition["every"] = every
    return checked_feed(key, definition)


def module_feed(module_id: str, type_name: str = "incident", where: Optional[Mapping[str, Any]] = None,
                key: str = "incidents") -> Feed:
    """A checked module feed that counts the type's records."""
    source: dict = {"kind": "module", "module": module_id, "type": type_name}
    if where is not None:
        source["where"] = dict(where)
    return checked_feed(key, {"source": source, "shape": dict(COUNT_RECORDS)})


def automatos_feed(read: str = "board.stats", params: Optional[Mapping[str, Any]] = None,
                   key: str = "board") -> Feed:
    """A checked automatos feed of one of core's reads that takes one value of its answer."""
    source: dict = {"kind": "automatos", "read": read}
    if params is not None:
        source["params"] = dict(params)
    return checked_feed(key, {"source": source, "shape": dict(TOTAL_TASKS)})
