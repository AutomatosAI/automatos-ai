"""PRD-311 Wave 3: native read-only conversational telemetry tools
(``@offers_telemetry_tools`` and ``@runs_telemetry_tools``).
"""
from __future__ import annotations

import asyncio
from typing import Any, Dict, List
from unittest.mock import MagicMock

import pytest

from config import config
from core.models.core import Agent
from core.security.lean_grants import lean_grants
from core.security.room_turn import RoomTurn, room_turn
from core.security.surface import SERVER_KEY, WIDGET, turn_surface
from modules.tools.execution.unified_executor import UnifiedToolExecutor
from modules.tools.formatting.result_formatter import ToolResultFormatter
from modules.tools.telemetry import (
    TELEMETRY_LIST_METRICS,
    TELEMETRY_QUERY,
    with_telemetry_tools,
)
from modules.tools.telemetry import handlers as tel_handlers
from modules.tools.telemetry import runner as tel_runner
from modules.tools.untrusted_output import BEGIN_MARKER, END_MARKER, EXTERNAL_SOURCE_KEY
from services.dashboards.telemetry import datasources as ds_svc
from services.dashboards.telemetry.adapters import DatasourceTarget
from services.dashboards.telemetry.agent_datasources import AGENT_DATASOURCE_DENIED_GENERIC, CONFIG_KEY
from services.dashboards.telemetry.datasources import NewDatasource, create_datasource
from services.module_host.module_pages import PageCaller
from tests import helpers_prd288_w1_modules as h


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(config, "DASHBOARDS_ENABLED", True)
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    monkeypatch.setattr(ds_svc, "resolve_telemetry_target", lambda url: url)
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


def _make_ds(db, ws, name: str, *, engine: str = "prometheus", allow_agent_read: bool = True, is_enabled: bool = True):
    caller = PageCaller(workspace_id=ws, user_id=None, role="owner")
    return create_datasource(
        db,
        caller,
        NewDatasource(
            name=name,
            engine=engine,
            base_url="https://prom.example.com",
            tenant_label="namespace",
            tenant_values=("payments",),
            auth_mode="none",
            is_enabled=is_enabled,
            allow_agent_read=allow_agent_read,
        ),
    )


def _make_agent(db, ws, name: str, *, configuration=None, is_system_agent: bool = False, slug: str | None = None):
    row = Agent(
        name=name,
        agent_type="custom",
        owner_type="workspace",
        owner_id=str(ws),
        status="active",
        workspace_id=ws,
        is_system_agent=is_system_agent,
        slug=slug,
        configuration=configuration or {},
    )
    db.add(row)
    db.commit()
    return row


def _tool_names(schemas: List[Dict[str, Any]]) -> List[str]:
    return [s["function"]["name"] for s in schemas]


# ── 1. @offers_telemetry_tools (with_telemetry_tools) ─────────────────────────


def test_offers_telemetry_tools_respects_grants_d7_and_surface_bans(db, ws, monkeypatch) -> None:
    ds_d7 = _make_ds(db, ws, "D7 Prom", allow_agent_read=False)
    ds_open = _make_ds(db, ws, "Open Prom", allow_agent_read=True)

    auto = _make_agent(db, ws, "Auto", is_system_agent=True, slug=f"auto-{ws}")
    jef_none = _make_agent(db, ws, "Jef None", configuration={})
    jef_d7 = _make_agent(db, ws, "Jef D7", configuration={CONFIG_KEY: [ds_d7["id"]]})
    jef_open = _make_agent(db, ws, "Jef Open", configuration={CONFIG_KEY: [ds_open["id"]]})

    assert _tool_names(with_telemetry_tools([], db, jef_none.id, ws)) == []
    assert _tool_names(with_telemetry_tools([], db, jef_d7.id, ws)) == [TELEMETRY_LIST_METRICS]
    assert _tool_names(with_telemetry_tools([], db, jef_open.id, ws)) == [TELEMETRY_LIST_METRICS, TELEMETRY_QUERY]
    assert _tool_names(with_telemetry_tools([], db, auto.id, ws)) == [TELEMETRY_LIST_METRICS, TELEMETRY_QUERY]

    # All restricted surfaces suppress telemetry tools completely
    with turn_surface(WIDGET, scopes=("discovery:read",)):
        assert with_telemetry_tools([], db, auto.id, ws) == []
    with turn_surface(SERVER_KEY, scopes=("dashboards:read",), key="sdk:k1"):
        assert with_telemetry_tools([], db, auto.id, ws) == []
    with room_turn(RoomTurn(room_id="r1", workspace_id=str(ws), asker_id=1)):
        assert with_telemetry_tools([], db, auto.id, ws) == []
    with room_turn(RoomTurn(room_id="r1", workspace_id=str(ws), asker_id=None, end_user_record_id="eu-1")):
        assert with_telemetry_tools([], db, auto.id, ws) == []
    with lean_grants(["search_knowledge"]):
        assert with_telemetry_tools([], db, auto.id, ws) == []

    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", False)
    assert with_telemetry_tools([], db, auto.id, ws) == []


# ── 2. @runs_telemetry_tools end-to-end security, D7, fencing & caps ──────────


def test_runs_telemetry_tools_security_d7_fencing_caps_and_no_memory_capture(db, ws, monkeypatch) -> None:
    _, owner_pk = h.member(db, ws, "owner")
    _, editor_pk = h.member(db, ws, "editor")
    _, viewer_pk = h.member(db, ws, "viewer")

    ds_open = _make_ds(db, ws, "Open Prom", engine="prometheus", allow_agent_read=True)
    ds_d7 = _make_ds(db, ws, "D7 Prom", engine="prometheus", allow_agent_read=False)

    auto = _make_agent(db, ws, "Auto", is_system_agent=True, slug=f"auto-{ws}")
    jef_none = _make_agent(db, ws, "Jef None", configuration={})
    jef_d7 = _make_agent(db, ws, "Jef D7", configuration={CONFIG_KEY: [ds_d7["id"]]})
    jef_open = _make_agent(db, ws, "Jef Open", configuration={CONFIG_KEY: [ds_open["id"]]})

    # Route on_own_session onto our transactional savepoint session (skipping commit on audit write)
    monkeypatch.setattr(tel_runner, "on_own_session", lambda fn, *a, **kw: fn(db, *a, **kw))
    monkeypatch.setattr(tel_handlers, "on_own_session", lambda fn, *a, **kw: fn(db, *a, **kw))
    monkeypatch.setattr(tel_handlers, "_write_audit_sync", lambda _db, _ws, _u, _act, _det: None)
    monkeypatch.setattr(tel_runner, "_record_observability", lambda *a, **kw: None)

    upstream_calls: List[str] = []

    async def _fake_materialize(snap):
        return DatasourceTarget(
            connection_id=snap.connection_id, workspace_id=snap.workspace_id, name=snap.name,
            engine=snap.engine, base_url=snap.base_url, auth_mode="none", credential=None,
            tenant_label=snap.tenant_label, tenant_values=snap.tenant_values,
        )

    async def _fake_meta(target):
        upstream_calls.append(f"meta:{target.connection_id}")
        return {"metric_names": ["up", "http_errors_total", "process_cpu_seconds"], "label_keys": ["namespace", "service"]}

    async def _fake_query(target, *, query, shape_kind, range_seconds=None, step_seconds=None, limit=None):
        upstream_calls.append(f"query:{target.connection_id}:{shape_kind}")
        if shape_kind == "series":
            return {
                "series": [
                    {"label": f"svc-{i}", "points": [{"x": f"t{j}", "y": float(j)} for j in range(60)]}
                    for i in range(9)
                ]
            }, query
        return {
            "rows": [{"metric": "http_errors_total", "label": f"service=svc-{i}", "value": float(i)} for i in range(40)],
            "total": 40,
        }, query

    monkeypatch.setattr(tel_handlers, "materialize_target_async", _fake_materialize)
    monkeypatch.setattr(tel_handlers, "describe_datasource_metadata_async", _fake_meta)
    monkeypatch.setattr(tel_handlers, "query_datasource_async", _fake_query)

    capture_mock = MagicMock()
    monkeypatch.setattr("modules.tools.execution.unified_executor.capture_tool_outcome", capture_mock)

    executor = UnifiedToolExecutor(db_session=None)
    owner_ctx = {"driving_user_id": str(owner_pk)}
    editor_ctx = {"driving_user_id": str(editor_pk)}
    viewer_ctx = {"driving_user_id": str(viewer_pk)}

    # 1. Human viewer refused fail-closed (403) with ZERO upstream calls
    r_viewer = asyncio.run(
        executor.execute_tool(TELEMETRY_QUERY, {"datasource_id": ds_open["id"], "query": "up"}, agent_id=auto.id, workspace_id=ws, caller_context=viewer_ctx)
    )
    assert r_viewer["success"] is False and r_viewer.get("status") == 403
    assert upstream_calls == []

    # 2. Unassigned specialist agent refused fail-closed with ZERO oracle & ZERO upstream calls
    r_unassigned = asyncio.run(
        executor.execute_tool(TELEMETRY_QUERY, {"datasource_id": ds_open["id"], "query": "up"}, agent_id=jef_none.id, workspace_id=ws, caller_context=owner_ctx)
    )
    assert r_unassigned["success"] is False and r_unassigned["error"] == AGENT_DATASOURCE_DENIED_GENERIC
    assert upstream_calls == []

    # 3. D7 fail-closed: allow_agent_read=False refuses telemetry_query (403) with ZERO upstream calls,
    #    while telemetry_list_metrics still succeeds (D7 metadata-only)
    r_d7_query = asyncio.run(
        executor.execute_tool(TELEMETRY_QUERY, {"datasource_id": ds_d7["id"], "query": "up"}, agent_id=jef_d7.id, workspace_id=ws, caller_context=owner_ctx)
    )
    assert r_d7_query["success"] is False and r_d7_query.get("error_code") == "telemetry_agent_read_disabled"
    assert upstream_calls == []

    r_d7_meta = asyncio.run(
        executor.execute_tool(TELEMETRY_LIST_METRICS, {"search": "http"}, agent_id=jef_d7.id, workspace_id=ws, caller_context=owner_ctx)
    )
    assert r_d7_meta["success"] is True and r_d7_meta["metrics"] == ["http_errors_total"]
    assert r_d7_meta[EXTERNAL_SOURCE_KEY] == "telemetry:prometheus"

    # 4. Granted specialist agent + editor runs telemetry_query with hard caps (<=25 rows, <=5 series, <=30 pts)
    #    and canonical untrusted output fencing
    r_ok_table = asyncio.run(
        executor.execute_tool(TELEMETRY_QUERY, {"query": "http_errors_total"}, agent_id=jef_open.id, workspace_id=ws, caller_context=editor_ctx)
    )
    assert r_ok_table["success"] is True
    assert len(r_ok_table["data"]["rows"]) == tel_handlers.MAX_ROWS
    assert r_ok_table["truncated"] is True
    assert r_ok_table[EXTERNAL_SOURCE_KEY] == "telemetry:prometheus"
    formatted = ToolResultFormatter.format_for_llm(r_ok_table, TELEMETRY_QUERY)
    assert BEGIN_MARKER in formatted and END_MARKER in formatted and "source=telemetry:prometheus" in formatted

    r_ok_range = asyncio.run(
        executor.execute_tool(TELEMETRY_QUERY, {"query": "http_errors_total", "mode": "range"}, agent_id=jef_open.id, workspace_id=ws, caller_context=owner_ctx)
    )
    assert r_ok_range["success"] is True
    assert len(r_ok_range["data"]["series"]) == tel_handlers.MAX_SERIES
    assert all(len(s["points"]) <= tel_handlers.MAX_POINTS for s in r_ok_range["data"]["series"])
    assert r_ok_range["truncated"] is True

    # 5. Unattended granted specialist agent allowed; unattended unassigned refused
    r_unatt_ok = asyncio.run(
        executor.execute_tool(TELEMETRY_QUERY, {"query": "up"}, agent_id=jef_open.id, workspace_id=ws, caller_context={})
    )
    assert r_unatt_ok["success"] is True
    r_unatt_no = asyncio.run(
        executor.execute_tool(TELEMETRY_QUERY, {"datasource_id": ds_open["id"], "query": "up"}, agent_id=jef_none.id, workspace_id=ws, caller_context={})
    )
    assert r_unatt_no["success"] is False

    # 6. Restricted surfaces blocked at runtime
    with turn_surface(WIDGET, scopes=("discovery:read",)):
        assert asyncio.run(executor.execute_tool(TELEMETRY_QUERY, {"query": "up"}, agent_id=auto.id, workspace_id=ws))["success"] is False
    with turn_surface(SERVER_KEY, scopes=("dashboards:read",), key="sdk:k1"):
        assert asyncio.run(executor.execute_tool(TELEMETRY_QUERY, {"query": "up"}, agent_id=auto.id, workspace_id=ws))["success"] is False
    with room_turn(RoomTurn(room_id="r1", workspace_id=str(ws), asker_id=owner_pk)):
        assert asyncio.run(executor.execute_tool(TELEMETRY_QUERY, {"query": "up"}, agent_id=auto.id, workspace_id=ws, caller_context=owner_ctx))["success"] is False
    with lean_grants(["search_knowledge"]):
        assert asyncio.run(executor.execute_tool(TELEMETRY_QUERY, {"query": "up"}, agent_id=auto.id, workspace_id=ws, caller_context=owner_ctx))["success"] is False

    # 7. Policy gate checked inside scoped_action_definition
    monkeypatch.setattr(executor, "_policy_gate_check", lambda *a, **kw: {"success": False, "error": "blocked by policy"})
    r_pol = asyncio.run(
        executor.execute_tool(TELEMETRY_QUERY, {"query": "up"}, agent_id=jef_open.id, workspace_id=ws, caller_context=owner_ctx)
    )
    assert r_pol == {"success": False, "error": "blocked by policy"}

    # 8. capture_tool_outcome was NEVER called for telemetry outputs
    capture_mock.assert_not_called()
