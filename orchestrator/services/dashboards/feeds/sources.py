"""PRD-300 §5.9, §5.10 (US-112, the listing): what a dashboard can read, for one caller in one workspace.

``list_sources`` answers::

    {"automatos": [{"read", "label", "params", "outline"}],
     "modules": [{"module", "label", "types": [{"type", "label", "fields": [{"name", "label", "type"}]}]}],
     "apps": [{"app", "label", "read_actions"}],
     "tools": {"available", "reason"},
     "app": null | {"app", "label", "actions": [{"action", "label", "what", "input", "output"}]}}

* ``automatos``: core's named reads this role may use (``reads.may_use``).
* ``modules``: the modules on in the workspace that this role may use (``visible.is_visible``), each with the record
  types this role may read (``records.access.may_read_type``). A field is listed by its name, label and type, never
  a value; a module with no type this role reads is left out.
* ``apps``: the workspace's connected apps, each with how many of its cached actions a feed may run (the read rule
  and the deny list, ``connected.may_run``). ``tools`` says whether tool feeds can run on this install.
* With ``app``: that app's actions a feed may run, at most ``ACTIONS_MAX``, in name order, each with its description
  cut at ``WHAT_MAX`` characters, the parameters it takes (``input``) and what it answers as the paths a shape takes
  (``output``: ``{"rows": {<list>: {<field of a row>: <type>}}, "fields": {<field>: <type>}}``), read from the
  action cache's schemas (``action_fields``). An app the workspace has not connected is a ``FeedRefused``.

Nothing here asks Composio, and nothing commits.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from sqlalchemy.orm import Session

from config import config
from core.composio.gate import composio_disabled_reason
from core.models.composio_cache import ComposioActionCache
from core.models.dashboards import TelemetryDatasource
from services.dashboards.feeds.action_fields import INPUT, OUTPUT, input_listing, output_listing
from services.dashboards.feeds.connected import (
    app_labels, cached_actions, connected_apps, label_of, read_action_names,
)
from services.dashboards.feeds.errors import FeedRefused
from services.dashboards.feeds.reads import NAMED_READS, may_use, read_listing
from services.module_host.records.access import Caller, may_read_type
from services.module_host.records.declared import RecordType, declared_for
from services.module_host.records.store import type_view
from services.module_host.states import states_for_workspace
from services.module_host.visible import is_visible

ACTIONS_MAX = 200
WHAT_MAX = 300
FIELD_KEYS = ("name", "label", "type")

TOOLS_OFF = ("Connected apps are switched off on this install, so a dashboard can show core's numbers and modules' "
             "records, and no feed from a connected app.")
APP_NOT_CONNECTED = "{label} is not connected in this workspace. Connect it in Tools, then ask for its actions again."


def _type_listing(record_type: RecordType) -> Dict[str, Any]:
    """``{type, label, fields: [{name, label, type}]}``: a record type's names, never a value."""
    view = type_view(record_type)
    return {"type": view["name"], "label": view["label"],
            "fields": [{key: field[key] for key in FIELD_KEYS} for field in view["fields"]]}


def module_sources(db: Session, workspace_id: Any, role: Optional[str]) -> List[Dict[str, Any]]:
    """The modules on in the workspace that ``role`` may use, each with the record types ``role`` may read."""
    caller = Caller(role=role)
    listed = []
    for state in states_for_workspace(db, workspace_id):
        if not is_visible(state, role):
            continue
        types = [_type_listing(record_type) for record_type in declared_for(state.package).types
                 if may_read_type(caller, state.module_id, record_type.read_key, record_type.label).allowed]
        if types:
            listed.append({"module": state.module_id, "label": state.manifest.name, "types": types})
    return listed


def tools_state() -> Dict[str, Any]:
    """``{available, reason}``: whether tool feeds can run on this install, and why not in a sentence."""
    off = composio_disabled_reason() is not None
    return {"available": not off, "reason": TOOLS_OFF if off else None}


def _action_listing(row: ComposioActionCache) -> Dict[str, Any]:
    """One action a feed may run, with the parameters it takes and what it answers (``action_fields``)."""
    return {"action": row.action_name, "label": row.display_name or row.action_name,
            "what": (row.description or "")[:WHAT_MAX], INPUT: input_listing(row.input_schema),
            OUTPUT: output_listing(row.output_schema)}


def app_actions(db: Session, app: str, connected: Mapping[str, List[str]],
                labels: Mapping[str, str]) -> Dict[str, Any]:
    """``{app, label, actions}`` for a connected app: its first ``ACTIONS_MAX`` actions a feed may run, by name.
    ``connected`` maps each connected app to those actions' names (``read_action_names``)."""
    if app not in connected:
        raise FeedRefused(APP_NOT_CONNECTED.format(label=label_of(app_labels(db, (app,)), app)))
    rows = cached_actions(db, app, connected[app][:ACTIONS_MAX])
    return {"app": app, "label": label_of(labels, app), "actions": [_action_listing(row) for row in rows]}


def datasource_sources_list(
    db: Session,
    workspace_id: Any,
    *,
    agent_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Enabled telemetry datasources in ``workspace_id`` (filtered to ``agent_id`` grants when set; zero secrets)."""
    if agent_id is not None:
        from services.dashboards.telemetry.agent_datasources import (
            authorized_datasources_for_agent,
            load_workspace_agent,
        )

        agent = load_workspace_agent(db, workspace_id, agent_id)
        rows = authorized_datasources_for_agent(db, workspace_id, agent)
    else:
        rows = (
            db.query(TelemetryDatasource)
            .filter(TelemetryDatasource.workspace_id == workspace_id, TelemetryDatasource.is_enabled.is_(True))
            .order_by(TelemetryDatasource.name.asc())
            .all()
        )
    return [
        {
            "connection_id": str(row.id),
            "name": row.name,
            "engine": row.engine,
            "name_label": f"{row.name} ({row.engine})",
        }
        for row in rows
    ]


def list_sources(
    db: Session,
    workspace_id: Any,
    role: Optional[str],
    app: Optional[str] = None,
    datasource: Optional[str] = None,
    *,
    agent_id: Optional[int] = None,
) -> Dict[str, Any]:
    """What a dashboard can read (PRD §5.9, §5.10 + PRD-308 §5.1 + PRD-311 D1): core's named reads the role may use,
    the record types of the modules on in the workspace, the connected apps; when ``DASHBOARD_TELEMETRY_ENABLED``
    is on, also lists enabled telemetry datasources (scoped to ``agent_id`` when set) and (with ``datasource``)
    returns its D7 metadata outline."""
    apps = connected_apps(db, workspace_id)
    labels = app_labels(db, apps)
    readable = read_action_names(db, apps)
    result: Dict[str, Any] = {
        "automatos": [read_listing(read) for read in NAMED_READS.values() if may_use(read, role)],
        "modules": module_sources(db, workspace_id, role),
        "apps": [{"app": name, "label": label_of(labels, name), "read_actions": len(readable[name])}
                 for name in apps],
        "tools": tools_state(),
        "app": app_actions(db, str(app).upper(), readable, labels) if app is not None else None,
    }
    if config.DASHBOARD_TELEMETRY_ENABLED:
        result["datasources"] = datasource_sources_list(db, workspace_id, agent_id=agent_id)
        if datasource is not None:
            if agent_id is not None:
                from services.dashboards.telemetry.agent_datasources import (
                    AGENT_DATASOURCE_DENIED_GENERIC,
                    agent_id_can_use_datasource,
                )

                if not agent_id_can_use_datasource(db, workspace_id, agent_id, datasource):
                    raise FeedRefused(AGENT_DATASOURCE_DENIED_GENERIC)
            from services.dashboards.telemetry.datasources import datasource_metadata_sync

            result["datasource"] = datasource_metadata_sync(db, workspace_id, datasource)
        else:
            result["datasource"] = None
    elif datasource is not None:
        raise FeedRefused("Live telemetry datasources are switched off on this install.")
    return result


__all__ = ["ACTIONS_MAX", "WHAT_MAX", "app_actions", "list_sources", "module_sources", "tools_state"]
