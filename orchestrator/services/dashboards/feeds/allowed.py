"""PRD-300 §5.5 (US-109): whether a workspace may have a feed now.

``feed_problem`` answers a ``FeedProblem`` (the feed state it leads to and a sentence) or None. It is called when a
version is saved (``check_allowed``, which raises ``FeedRefused`` for the first feed with a problem) and again
before every run, so each check is a few indexed reads and nothing from the network.

* **A tool feed**: ``tool_allowed.tool_problem`` (Composio on, the app connected, the action off the deny list, in
  the cache, a read by its name and the provider's mark, its parameters fitting its cached input schema).
* **A module feed**: the module is on in the workspace (present, allowed and on; read-only counts), it declares the
  type, and ``where`` fits the type (``records.store.parse_where``: a choice, boolean, record or text field that
  is not sensitive, with a value that fits it).
* **An automatos feed**: the read is one of ``reads.NAMED_READS``, and each parameter is one the read takes, with
  a value it allows.
* **For an agent** (``agents_problem``, when ``agent_id`` is given: its trials, drafts and saves): a datasource feed
  only with the agent granted the datasource; and, for an agent on the workspace's own work (``own_apps_only``, its
  maker's call, never a person's chat with Auto), a tool feed only of an app that is the agent's own.

Who may see a module feed's records, or use a read, is asked again as the viewer when the page is opened (§5.5):
that is the runtime's, not this module's.
"""
from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

from sqlalchemy.orm import Session

from services.dashboards.feeds.definition import KIND_AUTOMATOS, KIND_DATASOURCE, KIND_MODULE, KIND_TOOL, Feed
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.feeds.problem import STATUS_FAILED, STATUS_UNAVAILABLE, FeedProblem
from services.dashboards.feeds.reads import NAMED_READS
from services.dashboards.feeds.tool_allowed import tool_problem
from services.dashboards.telemetry.datasources import datasource_feed_problem
from services.module_host.errors import shown
from services.module_host.packages import package_of
from services.module_host.records.access import is_on_here
from services.module_host.records.declared import declared_for
from services.module_host.records.refusals import RecordRefused
from services.module_host.records.store import parse_where
from services.module_host.states import state_of

UNKNOWN_READ = "The feed '{key}' names the read {read}, which is not one of core's reads: use one of {reads}."
NOT_TAKEN = "The feed '{key}' gives the read {read} the parameter {name}, which it does not take."
NO_PARAMS = "The feed '{key}' gives the read {read} the parameter {name}, and that read takes none."
NOT_ALLOWED_VALUE = "The feed '{key}' gives the read {read} the {name} {value}: use one of {allowed}."
MODULE_NOT_HERE = ("The feed '{key}' reads the module {module}, which is not on in this workspace. Switch it on in "
                   "Modules, then save again.")
UNKNOWN_TYPE = "The feed '{key}' reads {type} records, and the module {module} has no record type by that name."
NOT_THE_AGENTS_APP = ("The feed '{key}' reads {app}, which is not one of this agent's apps. Assign the app to the "
                      "agent in its settings, or ask a person in the workspace to add the feed.")
WHERE_DOES_NOT_FIT = "The where of the feed '{key}' does not fit {label} records. {reason}"


def _joined(values: Sequence[str]) -> str:
    """``a, b or c``."""
    items = list(values)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} or {items[-1]}"


def automatos_problem(feed: Feed) -> Optional[FeedProblem]:
    """Why an automatos feed may not run: its read is not one of core's, or a parameter is not one it takes with
    a value it allows; None when it may."""
    name = feed.source["read"]
    read = NAMED_READS.get(name)
    if read is None:
        return FeedProblem(STATUS_FAILED, UNKNOWN_READ.format(key=feed.key, read=shown(name),
                                                              reads=_joined(tuple(NAMED_READS))))
    for param, value in (feed.source.get("params") or {}).items():
        allowed = read.params.get(param)
        if allowed is None:
            template = NOT_TAKEN if read.params else NO_PARAMS
            return FeedProblem(STATUS_FAILED, template.format(key=feed.key, read=name, name=shown(param)))
        if value not in allowed:
            return FeedProblem(STATUS_FAILED, NOT_ALLOWED_VALUE.format(
                key=feed.key, read=name, name=param, value=shown(value), allowed=_joined(allowed)))
    return None


def module_problem(db: Session, workspace_id: Any, feed: Feed) -> Optional[FeedProblem]:
    """Why a module feed may not run in this workspace: the module is not on here, it does not declare the type,
    or ``where`` does not fit the type; None when it may."""
    module_id, type_name = feed.source["module"], feed.source["type"]
    package = package_of(db, module_id)
    state = state_of(db, workspace_id, package) if package is not None else None
    if not is_on_here(state):
        return FeedProblem(STATUS_UNAVAILABLE, MODULE_NOT_HERE.format(key=feed.key, module=module_id))
    record_type = declared_for(package).type(type_name)
    if record_type is None:
        return FeedProblem(STATUS_FAILED, UNKNOWN_TYPE.format(key=feed.key, type=type_name, module=module_id))
    try:
        parse_where(record_type, feed.source.get("where") or {})
    except RecordRefused as refused:
        return FeedProblem(STATUS_FAILED, WHERE_DOES_NOT_FIT.format(key=feed.key, label=record_type.label,
                                                                    reason=refused.message))
    return None


_CHECKS: Mapping[str, Callable[[Session, Any, Feed], Optional[FeedProblem]]] = {
    KIND_TOOL: tool_problem,
    KIND_MODULE: module_problem,
    KIND_AUTOMATOS: lambda _db, _workspace_id, feed: automatos_problem(feed),
    KIND_DATASOURCE: datasource_feed_problem,
}


def agents_problem(db: Session, workspace_id: Any, feed: Feed, agent_id: int,
                   own_apps_only: bool = False) -> Optional[FeedProblem]:
    """Why an agent may not have this feed, or None: a datasource feed needs live telemetry on and the agent granted
    the datasource; with ``own_apps_only`` (an agent on the workspace's own work, since 23 Dec 2026) a tool feed needs
    the app to be the agent's own, as its assignments say (``core.composio.agent_apps.may_use_app``), since the feed
    runs as the platform and the executor would not ask. A person's chat with Auto keeps the apps the person has."""
    if feed.kind == KIND_TOOL and own_apps_only:
        from core.composio.agent_apps import may_use_app

        app = feed.source.get("app")
        return None if may_use_app(db, agent_id, app) else FeedProblem(
            STATUS_UNAVAILABLE, NOT_THE_AGENTS_APP.format(key=feed.key, app=shown(app)))
    if feed.kind != KIND_DATASOURCE:
        return None
    from config import config
    from services.dashboards.telemetry.agent_datasources import (
        AGENT_DATASOURCE_DENIED_GENERIC,
        agent_id_can_use_datasource,
    )
    from services.dashboards.telemetry.datasources import TELEMETRY_OFF

    if not config.DASHBOARD_TELEMETRY_ENABLED:
        return FeedProblem(STATUS_UNAVAILABLE, TELEMETRY_OFF)
    if not agent_id_can_use_datasource(db, workspace_id, agent_id, feed.source.get("connection_id")):
        return FeedProblem(STATUS_UNAVAILABLE, AGENT_DATASOURCE_DENIED_GENERIC)
    return None


def feed_problem(
    db: Session,
    workspace_id: Any,
    feed: Feed,
    *,
    agent_id: Optional[int] = None,
    own_apps_only: bool = False,
) -> Optional[FeedProblem]:
    """Why this feed may not run in this workspace now, or None. For a tool feed: Composio is off on the install,
    the app is not connected, the action is denied, is not in the action cache, does not only read, or its
    parameters do not pass the action's cached input schema. For a module feed: the module or the type is not
    there, or ``where`` does not fit. For an automatos feed: the read is not one of ``NAMED_READS`` or a parameter
    is not one it takes. For a datasource feed on an agent turn: the agent must be authorized for that datasource."""
    if agent_id is not None:
        problem = agents_problem(db, workspace_id, feed, agent_id, own_apps_only)
        if problem is not None:
            return problem
    return _CHECKS[feed.kind](db, workspace_id, feed)


def check_allowed(
    db: Session,
    workspace_id: Any,
    feeds: Sequence[Feed],
    *,
    agent_id: Optional[int] = None,
    own_apps_only: bool = False,
) -> None:
    """``FeedRefused``, with its sentence, for the first of ``feeds`` that has a problem in this workspace now.
    Called when a version is saved."""
    for feed in feeds:
        problem = feed_problem(db, workspace_id, feed, agent_id=agent_id, own_apps_only=own_apps_only)
        if problem is not None:
            raise FeedRefused(problem.message)


__all__ = ["NOT_THE_AGENTS_APP", "FeedProblem", "agents_problem", "automatos_problem", "check_allowed", "feed_problem",
           "module_problem"]
