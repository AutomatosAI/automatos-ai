"""PRD-311 Wave 4 (D5): deterministic multi-tile server-side dashboard composer (``platform_compose_dashboard``)."""
from __future__ import annotations

import asyncio

import pytest

from config import config
from core.models.core import Agent
from modules.tools.discovery import handlers_dashboards as hd
from modules.tools.discovery.dashboard_standing import MAKER_PARAM
from modules.tools.discovery.handlers_dashboards import compose_dashboard_tool
from modules.tools.formatting.result_formatter import ToolResultFormatter
from services.a2ui_pages.catalogue import FEEDS_EXTENSION, ROOT_ID, SECTION
from services.dashboards.compose_dashboard import compose_of, composed_document
from services.dashboards.telemetry import datasources as ds_svc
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


def _make_ds(db, ws, name: str, *, allow_agent_read: bool = True):
    caller = PageCaller(workspace_id=ws, user_id=None, role="owner")
    return create_datasource(
        db,
        caller,
        NewDatasource(
            name=name,
            engine="prometheus",
            base_url="https://prom.example.com",
            tenant_label="namespace",
            tenant_values=("payments",),
            auth_mode="none",
            is_enabled=True,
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


def test_compose_pure_synthesis_collision_free_ids_sections_and_alerts(db, ws) -> None:
    ds = _make_ds(db, ws, "Prom", allow_agent_read=True)
    composed = compose_of({
        "title": "Cluster Overview",
        "described_as": "Show CPU, errors and alerts",
        "tiles": [
            {
                "label": "Error Rate",
                "width": "half",
                "section": "Overview",
                "feed": {
                    "source": {"kind": "datasource", "connection_id": ds["id"], "engine": "prometheus", "query": "up"},
                    "shape": {"kind": "value"},
                    "thresholds": {"warn": 1.0, "critical": 5.0},
                    "alert": {
                        "op": "gt", "value": 5.0, "for_seconds": 60, "severity": "critical",
                        "on_fire": "notify", "summary": "High error rate",
                    },
                },
            },
            # Duplicate label -> must get collision-free _2 suffix
            {
                "label": "Error Rate",
                "width": "half",
                "section": "Overview",
                "kind": "line",
                "feed": {
                    "source": {"kind": "datasource", "connection_id": ds["id"], "engine": "prometheus", "query": "http_requests_total"},
                    "shape": {"kind": "series"},
                },
            },
            # Unsectioned full-width table
            {
                "label": "Top Services",
                "width": "full",
                "feed": {
                    "source": {"kind": "datasource", "connection_id": ds["id"], "engine": "prometheus", "query": "up", "limit": 20},
                    "shape": {"kind": "table"},
                },
            },
        ],
    })
    doc = composed_document(composed)
    surface = doc["createSurface"]
    comps = {c["id"]: c for c in surface["components"]}
    feeds = surface["metadata"]["extensions"][FEEDS_EXTENSION]

    assert set(feeds.keys()) == {"error_rate", "error_rate_2", "top_services"}
    assert "alert" in feeds["error_rate"] and feeds["error_rate"]["thresholds"] == {"warn": 1.0, "critical": 5.0}
    assert comps[ROOT_ID]["children"] == ["sec_overview", "top_services"]
    assert comps["sec_overview"]["component"] == SECTION
    assert comps["sec_overview"]["children"] == ["error_rate", "error_rate_2"]
    assert comps["error_rate"]["width"] == "half"
    assert comps["top_services"]["width"] == "full"


def test_compose_dashboard_tool_multiseries_d7_agent_grants_and_maker_mode(db, ws, monkeypatch) -> None:
    _, owner_pk = h.member(db, ws, "owner")
    _, viewer_pk = h.member(db, ws, "viewer")

    ds_open = _make_ds(db, ws, "Open Prom", allow_agent_read=True)
    ds_d7 = _make_ds(db, ws, "D7 Prom", allow_agent_read=False)
    auto = _make_agent(db, ws, "Auto", is_system_agent=True, slug=f"auto-{ws}")
    jef_none = _make_agent(db, ws, "Jef None", configuration={})

    async def _fake_try_feed(_caller, _feed, *, db_work=None, ctx=None):
        return {
            "status": "ok",
            "data": {
                "series": [
                    {"label": "payments-api", "points": [{"x": "2026-12-16T00:00:00Z", "y": 1.0}]},
                    {"label": "billing-api", "points": [{"x": "2026-12-16T00:00:00Z", "y": 2.0}]},
                    {"label": "checkout-api", "points": [{"x": "2026-12-16T00:00:00Z", "y": 3.0}]},
                ]
            },
        }

    monkeypatch.setattr(hd, "try_feed", _fake_try_feed)

    # 1. Human owner + Auto on allow_agent_read=True datasource -> real sanitized multi-series labels + flattened feed works
    params_open = {
        "_driving_user_id": owner_pk,
        "_agent_id": auto.id,
        "title": "Cluster Live",
        "tiles": [
            {
                "label": "HTTP Requests",
                "kind": "line",
                "width": "full",
                "connection_id": ds_open["id"],
                "engine": "prometheus",
                "query": "http_requests_total",
                "shape": {"kind": "series"},
            },
            {
                "label": "Targets Up",
                "width": "half",
                "feed": {
                    "source": {"kind": "datasource", "connection_id": ds_open["id"], "engine": "prometheus", "query": "up"},
                    "shape": {"kind": "value"},
                    "alert": {
                        "op": "lt", "value": 1.0, "for_seconds": 60, "severity": "critical",
                        "on_fire": "notify", "summary": "Target down",
                    },
                },
            },
        ],
    }
    res_open = asyncio.run(compose_dashboard_tool(db, ws, params_open))
    assert res_open["success"] is True and res_open["tile_count"] == 2
    draft_doc = res_open["frontend_data"]["dashboard_draft"]["document"]
    chart = next(c for c in draft_doc["createSurface"]["components"] if c["id"] == "http_requests")
    assert [s["label"] for s in chart["series"]] == ["payments-api", "billing-api", "checkout-api"]
    # Formatters hand dashboard_draft to frontend and strip frontend_data from LLM
    fe = ToolResultFormatter.format_for_frontend(res_open, "platform_compose_dashboard")
    assert "dashboard_draft" in fe
    llm_txt = ToolResultFormatter.format_for_llm(res_open, "platform_compose_dashboard")
    assert "frontend_data" not in llm_txt and "payments-api" not in llm_txt

    # 2. D7: allow_agent_read=False forces neutral Series 1..N labels even on human turns
    params_d7 = {
        "_driving_user_id": owner_pk,
        "_agent_id": auto.id,
        "title": "D7 Cluster",
        "tiles": [
            {
                "label": "HTTP Requests",
                "kind": "line",
                "feed": {
                    "source": {"kind": "datasource", "connection_id": ds_d7["id"], "engine": "prometheus", "query": "http_requests_total"},
                    "shape": {"kind": "series"},
                },
            },
        ],
    }
    res_d7 = asyncio.run(compose_dashboard_tool(db, ws, params_d7))
    assert res_d7["success"] is True
    chart_d7 = next(
        c for c in res_d7["frontend_data"]["dashboard_draft"]["document"]["createSurface"]["components"]
        if c["id"] == "http_requests"
    )
    assert [s["label"] for s in chart_d7["series"]] == ["Series 1", "Series 2", "Series 3"]

    # 3. Unassigned specialist agent refused fail-closed by check_draft
    res_denied = asyncio.run(
        compose_dashboard_tool(db, ws, {**params_open, "_agent_id": jef_none.id})
    )
    assert res_denied["success"] is False

    # 4. Workspace viewer refused fail-closed
    res_viewer = asyncio.run(
        compose_dashboard_tool(db, ws, {**params_open, "_driving_user_id": viewer_pk})
    )
    assert res_viewer["success"] is False

    # 5. Maker mode (server key): runs REAL draft_states ONCE (zero double-trialing, P1-2) and returns the chart as
    # composed (since 23 Dec 2026): one line named for the tile, never one per series the trial answered
    from services.dashboards import draft as draft_svc
    from services.dashboards.feed_run import STATUS_OK, FeedOutcome

    maker_runs: list[str] = []

    async def _fake_ds_run(feed_obj, ws_id, *, db_work=None, now=None):
        maker_runs.append(feed_obj.key)
        return FeedOutcome(
            status=STATUS_OK,
            data={
                "series": [
                    {"label": "secret-pod-a", "points": [{"x": "2026-12-16T00:00:00Z", "y": 1.0}]},
                    {"label": "secret-pod-b", "points": [{"x": "2026-12-16T00:00:00Z", "y": 2.0}]},
                ]
            },
            error=None,
            took_ms=5,
        )

    monkeypatch.setattr(draft_svc, "run_datasource_feed", _fake_ds_run)
    res_maker = asyncio.run(
        compose_dashboard_tool(
            db,
            ws,
            {
                MAKER_PARAM: {"kind": "api_key", "id": "sdk:k1"},
                "title": "Key Composed",
                "tiles": params_open["tiles"][:1],
            },
        )
    )
    assert res_maker["success"] is True and "document" in res_maker
    assert maker_runs == ["http_requests"]
    maker_chart = next(c for c in res_maker["document"]["createSurface"]["components"] if c["id"] == "http_requests")
    assert [s["label"] for s in maker_chart["series"]] == ["HTTP Requests"]

    # 6. JSON-string tiles & JSON-string tile items decoded cleanly (P1-3)
    import json

    res_json_tiles = asyncio.run(
        compose_dashboard_tool(
            db,
            ws,
            {
                "_driving_user_id": owner_pk,
                "_agent_id": auto.id,
                "title": "JSON Tiles",
                "tiles": json.dumps([json.dumps(params_open["tiles"][1])]),
            },
        )
    )
    assert res_json_tiles["success"] is True and res_json_tiles["tile_count"] == 1

    # 7. Non-Mapping params cleanly refused with zero AttributeError (P1-4)
    for bad in (None, "bad", []):
        with pytest.raises(Exception):
            compose_of(bad)
        r_bad = asyncio.run(compose_dashboard_tool(db, ws, bad))
        assert r_bad["success"] is False

    # 8. 429 trial quota breaks multi-series loop early instead of hammering remaining tiles (P2-5)
    from services.module_host.module_pages import PageProblem

    calls_429: list[int] = []

    async def _raise_429(*a, **kw):
        calls_429.append(1)
        raise PageProblem(429, "Too many tries")

    monkeypatch.setattr(hd, "try_feed", _raise_429)
    res_429 = asyncio.run(
        compose_dashboard_tool(
            db,
            ws,
            {
                "_driving_user_id": owner_pk,
                "_agent_id": auto.id,
                "title": "Two Series Quota",
                "tiles": [params_open["tiles"][0], {**params_open["tiles"][0], "label": "Second Series"}],
            },
        )
    )
    assert res_429["success"] is True and len(calls_429) == 1


def test_claims_backed_accepts_compose_dashboard_verbs_and_blocks_save_delete() -> None:
    from consumers.chatbot.claim_removed import without_unbacked_claims
    from tests.helpers_receipts_rule import tracker_of

    outcomes = tracker_of(("platform_read_dashboard", "platform_compose_dashboard")).outcomes
    for ok_reply in (
        "I've built the dashboard.",
        "I've created a monitoring dashboard with three tiles.",
        "I've added a CPU chart to your dashboard.",
    ):
        assert without_unbacked_claims(ok_reply, outcomes, True) is None

    for unbacked_reply in (
        "I've saved the dashboard.",
        "I've deleted the old dashboard.",
    ):
        removed = without_unbacked_claims(unbacked_reply, outcomes, True)
        assert removed is not None and removed.text != unbacked_reply
