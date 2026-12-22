"""PRD-311 Wave 2: telemetry discovery in platform_list_datasources, Composio needs_connecting hygiene,
Auto keyword routing, feed envelope normalization, and multi-series telemetry chat tiles.
"""
from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from config import config
from consumers.chatbot.auto import AutoBrain
from core.auth.scopes import DASHBOARDS_READ
from core.composio.workspace_apps import needs_connecting
from core.models.composio_cache import AgentAppAssignment
from core.models.core import Agent
from core.security.room_turn import RoomTurn, room_turn
from core.security.surface import SERVER_KEY, WIDGET, turn_surface
from modules.tools.discovery import dashboard_tile, handlers_tools_llms
from modules.tools.discovery.driver_aware_actions import DRIVER_AWARE_ACTIONS
from modules.tools.discovery.record_tool_agent import _tracks_calling_agent
from modules.tools.execution.schema_reads import envelope_opened, normalize_dashboard_feed_params
from services.a2ui_pages.catalogue import LABEL_MAX, SERIES_MAX
from services.dashboards.makers import MAKER_AGENT, Maker, MakerCaller
from services.dashboards.telemetry import datasources as ds_svc
from services.dashboards.telemetry.agent_datasources import CONFIG_KEY
from services.dashboards.telemetry.datasources import NewDatasource, create_datasource
from services.module_host.module_pages import PageCaller, PageProblem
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
            tenant_values=("payments", "checkout"),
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


# ── 1. platform_list_datasources surface/RBAC/per-agent discovery ─────────────


def test_list_datasources_telemetry_rbac_surface_and_agent_isolation(db, ws, monkeypatch) -> None:
    assert "platform_list_datasources" in DRIVER_AWARE_ACTIONS
    assert _tracks_calling_agent("platform_list_datasources") is True

    _, owner_pk = h.member(db, ws, "owner")
    _, editor_pk = h.member(db, ws, "editor")
    _, viewer_pk = h.member(db, ws, "viewer")

    ds_prom = _make_ds(db, ws, "Cluster Prom", engine="prometheus", allow_agent_read=True)
    ds_loki = _make_ds(db, ws, "Cluster Loki", engine="loki", allow_agent_read=False)
    _make_ds(db, ws, "Disabled Prom", engine="prometheus", is_enabled=False)

    auto = _make_agent(db, ws, "Auto", is_system_agent=True, slug=f"auto-{ws}")
    jef_none = _make_agent(db, ws, "Jef Unassigned", configuration={})
    jef_prom = _make_agent(db, ws, "Jef Prom", configuration={CONFIG_KEY: [ds_prom["id"]]})

    # Owner / editor with Auto sees both enabled datasources (and never disabled or secrets)
    res_auto = asyncio.run(
        handlers_tools_llms.list_datasources(db, ws, {"type": "telemetry", "_driving_user_id": owner_pk, "_agent_id": auto.id})
    )
    assert res_auto["success"] is True
    assert "documents" not in res_auto and "databases" not in res_auto
    assert {d["id"] for d in res_auto["telemetry_datasources"]} == {ds_prom["id"], ds_loki["id"]}
    prom_entry = next(d for d in res_auto["telemetry_datasources"] if d["id"] == ds_prom["id"])
    assert prom_entry["tenant_values"] == ["payments", "checkout"]
    assert prom_entry["is_enabled"] is True and prom_entry["allow_agent_read"] is True
    assert "credential_encrypted" not in prom_entry and "base_url" not in prom_entry and "auth_mode" not in prom_entry

    # Human turn with absent or malformed _agent_id fails closed to []
    res_missing_agent = asyncio.run(
        handlers_tools_llms.list_datasources(db, ws, {"type": "telemetry", "_driving_user_id": owner_pk})
    )
    assert res_missing_agent["telemetry_datasources"] == []
    res_bad_agent = asyncio.run(
        handlers_tools_llms.list_datasources(db, ws, {"type": "telemetry", "_driving_user_id": owner_pk, "_agent_id": "42"})
    )
    assert res_bad_agent["telemetry_datasources"] == []

    # Editor with granted specialist agent sees only granted datasource; unassigned sees []
    res_jef_prom = asyncio.run(
        handlers_tools_llms.list_datasources(db, ws, {"type": "telemetry", "_driving_user_id": editor_pk, "_agent_id": jef_prom.id})
    )
    assert [d["id"] for d in res_jef_prom["telemetry_datasources"]] == [ds_prom["id"]]
    res_jef_none = asyncio.run(
        handlers_tools_llms.list_datasources(db, ws, {"type": "telemetry", "_driving_user_id": editor_pk, "_agent_id": jef_none.id})
    )
    assert res_jef_none["telemetry_datasources"] == []

    # Viewer and anonymous/no-user are suppressed fail-closed
    res_viewer = asyncio.run(
        handlers_tools_llms.list_datasources(db, ws, {"type": "all", "_driving_user_id": viewer_pk})
    )
    assert "telemetry_datasources" not in res_viewer
    res_anon = asyncio.run(handlers_tools_llms.list_datasources(db, ws, {"type": "all"}))
    assert "telemetry_datasources" not in res_anon

    # Room, widget, end-user, and later/nobody's-authority turns are suppressed fail-closed
    with room_turn(RoomTurn(room_id="r1", workspace_id=str(ws), asker_id=owner_pk)):
        r_room = asyncio.run(handlers_tools_llms.list_datasources(db, ws, {"type": "all", "_driving_user_id": owner_pk}))
        assert "telemetry_datasources" not in r_room
    with turn_surface(WIDGET, scopes=("discovery:read",)):
        r_widget = asyncio.run(handlers_tools_llms.list_datasources(db, ws, {"type": "all", "_driving_user_id": owner_pk}))
        assert "telemetry_datasources" not in r_widget
    with room_turn(RoomTurn(room_id="r1", workspace_id=str(ws), asker_id=None, end_user_record_id="eu-1")):
        r_eu = asyncio.run(handlers_tools_llms.list_datasources(db, ws, {"type": "all", "_driving_user_id": owner_pk}))
        assert "telemetry_datasources" not in r_eu
    with room_turn(RoomTurn(room_id="r1", workspace_id=str(ws), asker_id=owner_pk, later=True)):
        r_nobody = asyncio.run(handlers_tools_llms.list_datasources(db, ws, {"type": "all", "_driving_user_id": owner_pk}))
        assert "telemetry_datasources" not in r_nobody

    # Server key without dashboards:read -> suppressed; with dashboards:read -> shown WITHOUT tenant_values
    with turn_surface(SERVER_KEY, scopes=("discovery:read",), key="sdk:k1"):
        r_key_no = asyncio.run(handlers_tools_llms.list_datasources(db, ws, {"type": "all"}))
        assert "telemetry_datasources" not in r_key_no
    with turn_surface(SERVER_KEY, scopes=("discovery:read", DASHBOARDS_READ), key="sdk:k2"):
        r_key_ok = asyncio.run(handlers_tools_llms.list_datasources(db, ws, {"type": "telemetry"}))
        assert len(r_key_ok["telemetry_datasources"]) == 2
        assert all("tenant_values" not in row and "auth_mode" not in row for row in r_key_ok["telemetry_datasources"])
        r_key_bad_agent = asyncio.run(
            handlers_tools_llms.list_datasources(db, ws, {"type": "telemetry", "_agent_id": 0})
        )
        assert r_key_bad_agent["telemetry_datasources"] == []

    # Feature flag off -> suppressed
    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", False)
    r_off = asyncio.run(handlers_tools_llms.list_datasources(db, ws, {"type": "all", "_driving_user_id": owner_pk}))
    assert "telemetry_datasources" not in r_off


# ── 2. Composio needs_connecting hygiene ──────────────────────────────────────


def test_needs_connecting_suppressed_on_enterprise_and_for_native_telemetry_engines(db, ws, monkeypatch) -> None:
    agent = _make_agent(db, ws, "Ops Agent")
    db.add_all([
        AgentAppAssignment(agent_id=agent.id, app_name="PROMETHEUS", app_type="EXTERNAL", is_active=True),
        AgentAppAssignment(agent_id=agent.id, app_name="SLACK", app_type="EXTERNAL", is_active=True),
    ])
    db.commit()

    # Disabled native Prometheus datasource does NOT suppress PROMETHEUS
    _make_ds(db, ws, "Disabled Prom", engine="prometheus", is_enabled=False)
    assert {entry["app_name"] for entry in needs_connecting(db, ws)} == {"PROMETHEUS", "SLACK"}

    # Local edition with enabled native Prometheus datasource suppresses PROMETHEUS, keeps SLACK
    _make_ds(db, ws, "Native Prom", engine="prometheus", is_enabled=True)
    waiting = needs_connecting(db, ws)
    assert [entry["app_name"] for entry in waiting] == ["SLACK"]

    # Enterprise edition (calls_composio=False) returns [] completely
    monkeypatch.setattr(config, "AUTH_EDITION", "enterprise")
    assert needs_connecting(db, ws) == []


# ── 3. Auto keyword routing & feed envelope normalization ─────────────────────


def test_auto_keyword_routing_and_feed_envelope_normalization(monkeypatch) -> None:
    from modules.tools.discovery import handlers_monitoring

    monkeypatch.setattr(handlers_monitoring, "prometheus_available", lambda: False)
    assert AutoBrain._match_platform_query("what prometheus datasources are connected") == "platform_list_datasources"
    assert AutoBrain._match_platform_query("show me cluster metrics") == "platform_list_dashboard_sources"
    assert AutoBrain._match_platform_query("show me a graph of errors") == "platform_show_dashboard_tile"
    assert AutoBrain._match_platform_query("check prometheus error rate") != "platform_query_prometheus"

    ds_id = str(uuid4())
    # Case A: top-level source + shape + every + JSON-string thresholds wrapped into feed
    p1 = normalize_dashboard_feed_params(
        "platform_show_dashboard_tile",
        {
            "label": "Requests",
            "source": {"kind": "datasource", "connection_id": ds_id, "engine": "prometheus", "query": "up"},
            "shape": {"kind": "series"},
            "every": 60,
            "thresholds": '{"warn": 5}',
        },
    )
    assert p1["label"] == "Requests"
    assert p1["feed"]["source"]["connection_id"] == ds_id
    assert p1["feed"]["shape"] == {"kind": "series"} and p1["feed"]["every"] == 60
    assert p1["feed"]["thresholds"] == {"warn": 5}
    assert "source" not in p1 and "shape" not in p1

    # Case B: top-level flattened connection_id + query + stranded kind='datasource' wrapped into feed.source
    p2 = normalize_dashboard_feed_params(
        "platform_try_dashboard_feed",
        {"kind": "datasource", "connection_id": ds_id, "engine": "prometheus", "query": "up", "shape": {"kind": "value"}},
    )
    assert p2 == {
        "feed": {
            "source": {"kind": "datasource", "connection_id": ds_id, "engine": "prometheus", "query": "up"},
            "shape": {"kind": "value"},
        }
    }

    # Case C: flattened datasource keys + stranded kind='datasource' inside feed dict wrapped into feed.source
    p3 = normalize_dashboard_feed_params(
        "platform_try_dashboard_feed",
        {"feed": {"kind": "datasource", "connection_id": ds_id, "engine": "prometheus", "query": "up", "shape": {"kind": "value"}}},
    )
    assert p3["feed"]["source"]["kind"] == "datasource" and "kind" not in p3["feed"]
    assert p3["feed"]["source"]["connection_id"] == ds_id

    # Case D: direct-call dispatcher envelope unwraps cleanly with flattened top-level feed keys
    unwrapped = envelope_opened(
        "platform_show_dashboard_tile",
        {
            "action": "platform_show_dashboard_tile",
            "params": {
                "label": "Requests",
                "source": {"kind": "datasource", "connection_id": ds_id, "engine": "prometheus", "query": "up"},
                "shape": {"kind": "series"},
            },
        },
    )
    assert unwrapped["label"] == "Requests" and unwrapped["feed"]["source"]["connection_id"] == ds_id

    # Unrelated action and non-dict params (F181/F321 refusal contract) left untouched
    raw_other = {"source": "x", "shape": "y"}
    assert normalize_dashboard_feed_params("platform_list_agents", raw_other) == raw_other
    assert normalize_dashboard_feed_params("platform_show_dashboard_tile", "not-json") == "not-json"
    assert normalize_dashboard_feed_params("platform_try_dashboard_feed", [1, 2]) == [1, 2]
    # Top-level JSON-string feed decoded cleanly into a dict
    p_json_feed = normalize_dashboard_feed_params(
        "platform_try_dashboard_feed",
        {"feed": '{"source": {"kind": "datasource", "connection_id": "' + ds_id + '", "engine": "prometheus", "query": "up"}, "shape": {"kind": "value"}}'},
    )
    assert isinstance(p_json_feed["feed"], dict) and p_json_feed["feed"]["source"]["connection_id"] == ds_id


# ── 4. Multi-series telemetry chat tiles (D7 + truncation/dedup + 16 KiB) ─────


def test_multi_series_labels_truncation_dedup_and_d7_rebuild(db, ws, monkeypatch) -> None:
    long_prefix = "payments-worker-pod-eu-north-1-production-cluster-instance-extra-long"
    raw = [
        {"label": f"{long_prefix}-a", "points": []},
        {"label": f"{long_prefix}-b", "points": []},
        {"label": "   ", "points": []},
    ]
    # Real labels enabled: truncated <= LABEL_MAX and deduplicated cleanly
    real_labels = dashboard_tile.telemetry_series_labels(raw, allow_real_labels=True, fallback_label="Errors")
    assert len(real_labels) == 3
    assert all(1 <= len(lbl) <= LABEL_MAX for lbl in real_labels)
    assert len(set(real_labels)) == 3
    assert real_labels[1].endswith(" (2)")
    assert real_labels[2] == "Series 3"

    # D7 disabled: neutral Series 1..N with zero raw label values
    d7_labels = dashboard_tile.telemetry_series_labels(raw, allow_real_labels=False, fallback_label="Errors")
    assert d7_labels == ("Series 1", "Series 2", "Series 3")

    # End-to-end rebuild_multi_series_tile with real DB rows: allow_agent_read=True vs False vs MakerCaller
    ds_open = _make_ds(db, ws, "Open Prom", allow_agent_read=True)
    ds_d7 = _make_ds(db, ws, "D7 Prom", allow_agent_read=False)
    human_caller = PageCaller(workspace_id=ws, user_id=1, role="owner")

    def _build(ds_id: str, caller: PageCaller):
        params = {
            "label": "Error rate",
            "feed": {
                "source": {"kind": "datasource", "connection_id": ds_id, "engine": "prometheus", "query": "up"},
                "shape": {"kind": "series"},
                "every": 60,
            },
        }
        return dashboard_tile.built_tile(db, caller, params)

    series_data = [
        {"label": "\x1b[31mpayments-worker\x00\n\t", "points": [{"x": "2026-12-16T10:00:00Z", "y": 3}]},
        {"label": "\u200b\ufeff", "points": [{"x": "2026-12-16T10:00:00Z", "y": 1}]},
        {"label": "pod-\ud800-api", "points": [{"x": "2026-12-16T10:00:00Z", "y": 2}]},
        {"label": 12345, "points": [{"x": "2026-12-16T10:00:00Z", "y": 4}]},
    ]
    rebuilt_open = dashboard_tile.rebuild_multi_series_tile(db, human_caller, _build(ds_open["id"], human_caller), series_data)
    open_chart = rebuilt_open.document["createSurface"]["components"][1]
    assert [s["label"] for s in open_chart["series"]] == ["[31mpayments-worker", "Series 2", "pod--api", "Series 4"]

    rebuilt_d7 = dashboard_tile.rebuild_multi_series_tile(db, human_caller, _build(ds_d7["id"], human_caller), series_data)
    d7_chart = rebuilt_d7.document["createSurface"]["components"][1]
    assert [s["label"] for s in d7_chart["series"]] == ["Series 1", "Series 2", "Series 3", "Series 4"]

    # MakerCaller gets neutral Series 1..N even when datasource has allow_agent_read=True
    auto = _make_agent(db, ws, "Auto", is_system_agent=True, slug=f"auto-{ws}")
    auto_maker = MakerCaller(workspace_id=ws, user_id=None, role="owner", maker=Maker(MAKER_AGENT, str(auto.id)))
    rebuilt_maker = dashboard_tile.rebuild_multi_series_tile(db, auto_maker, _build(ds_open["id"], auto_maker), series_data)
    maker_chart = rebuilt_maker.document["createSurface"]["components"][1]
    assert [s["label"] for s in maker_chart["series"]] == ["Series 1", "Series 2", "Series 3", "Series 4"]

    # 16 KiB card_part cap re-check enforced on rebuild
    monkeypatch.setattr(dashboard_tile, "card_part", lambda _card: None)
    with pytest.raises(PageProblem) as exc:
        dashboard_tile.rebuild_multi_series_tile(db, human_caller, _build(ds_open["id"], human_caller), series_data)
    assert exc.value.message == dashboard_tile.TOO_LARGE_FOR_THE_CHAT
    assert SERIES_MAX == 5
