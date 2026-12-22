"""PRD-311 Wave 1: per-agent telemetry datasource grants, DPO allow_agent_read toggle,
and per-agent dashboard discovery/admission enforcement.
"""
from __future__ import annotations

from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import dashboard_datasources as ds_api
from api.agents import router as agents_router
from api.marketplace_submitted_config import marketplace_configuration
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import Agent
from modules.tools.discovery import handlers_dashboards as hd
from modules.tools.discovery.record_tool_agent import _tracks_calling_agent
from services.a2ui_pages.catalogue import A2UI_VERSION, CATALOG_ID, DASHBOARD, FEEDS_EXTENSION
from services.a2ui_pages.document import checked_page, dashboard_surface_id
from services.dashboards.checks import checked_document
from services.dashboards.draft import check_draft
from services.dashboards.feeds.definition import KIND_DATASOURCE, FeedRefused, checked_feed
from services.dashboards.feeds.sources import list_sources
from services.dashboards.makers import MAKER_AGENT, Maker, MakerCaller
from services.dashboards.telemetry.agent_datasources import (
    AGENT_DATASOURCE_DENIED_GENERIC,
    CONFIG_KEY,
    AgentPageCaller,
    added_telemetry_datasources,
    agent_can_use_telemetry_datasource,
    authorized_datasources_for_agent,
    calling_agent_id_of,
    canonicalize_telemetry_datasources_configuration,
    telemetry_datasource_list_errors,
    telemetry_datasources_named,
    without_workspace_telemetry_datasources,
)
from services.dashboards.telemetry.datasources import (
    NewDatasource,
    create_datasource,
    update_datasource,
)
from services.dashboards.trial import admit_trial
from services.module_host.module_pages import PageCaller, PageProblem
from tests import helpers_prd288_w1_modules as h


# ── 1. Pure validation & stripping ────────────────────────────────────────────


def test_telemetry_datasource_list_errors_and_normalization(monkeypatch) -> None:
    ds_a = str(uuid4())
    ds_b = str(uuid4())
    assert telemetry_datasource_list_errors(None) == []
    assert telemetry_datasource_list_errors({}) == []
    assert telemetry_datasource_list_errors({CONFIG_KEY: None}) == []
    assert telemetry_datasource_list_errors({CONFIG_KEY: []}) == []
    assert telemetry_datasource_list_errors({CONFIG_KEY: [ds_a, ds_b]}) == []
    assert telemetry_datasources_named({CONFIG_KEY: [ds_a, ds_a, "not-a-uuid", ds_b]}) == (ds_a, ds_b)

    monkeypatch.setattr(config, "AGENT_MAX_TELEMETRY_DATASOURCES", 2)
    assert telemetry_datasource_list_errors({CONFIG_KEY: ds_a})
    assert telemetry_datasource_list_errors({CONFIG_KEY: ["not-a-uuid"]})
    assert telemetry_datasource_list_errors({CONFIG_KEY: [""]})
    assert telemetry_datasource_list_errors({CONFIG_KEY: [ds_a, ds_b, str(uuid4())]})
    # P1-2: unbounded duplicate array bloat must be rejected even if deduped len <= limit
    assert telemetry_datasource_list_errors({CONFIG_KEY: [ds_a] * 50}, previous={CONFIG_KEY: [ds_a]})
    assert canonicalize_telemetry_datasources_configuration({CONFIG_KEY: [f"  {ds_a.upper()}  ", ds_a]}) == {
        CONFIG_KEY: [ds_a]
    }
    assert added_telemetry_datasources({CONFIG_KEY: [ds_a, ds_b]}, previous={CONFIG_KEY: [ds_a]}) == (ds_b,)
    assert added_telemetry_datasources({CONFIG_KEY: [ds_a]}, previous={CONFIG_KEY: [ds_a, ds_b]}) == ()


def test_without_workspace_telemetry_datasources_and_marketplace_stripping() -> None:
    ds_id = str(uuid4())
    cfg = {"runtime": "api", "modules": ["automatos.war-room"], CONFIG_KEY: [ds_id]}
    assert without_workspace_telemetry_datasources(cfg) == {"runtime": "api", "modules": ["automatos.war-room"]}
    assert without_workspace_telemetry_datasources(None) is None
    assert marketplace_configuration(cfg) == {"runtime": "api"}


def test_record_tool_agent_tracks_show_dashboard_tile() -> None:
    assert _tracks_calling_agent("platform_show_dashboard_tile") is True
    assert _tracks_calling_agent("platform_list_dashboard_sources") is True


# ── DB fixtures & helpers ─────────────────────────────────────────────────────


@pytest.fixture
def db(test_engine, monkeypatch):
    from services.dashboards.telemetry import datasources as ds_svc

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


def _agents_client(db, ctx) -> TestClient:
    app = FastAPI()
    app.include_router(agents_router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


def _ds_client(db, ctx) -> TestClient:
    app = FastAPI()
    app.include_router(ds_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


def _make_agent(db, ws, name: str, *, configuration=None, is_system_agent: bool = False, slug: str | None = None) -> Agent:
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


def _make_ds(db, ws, name: str = "Cluster Prom", *, is_enabled: bool = True, allow_agent_read=None) -> dict:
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
            is_enabled=is_enabled,
            allow_agent_read=allow_agent_read,
        ),
    )


def _sample_doc(ds_id: str) -> tuple[dict, dict, str]:
    sid = dashboard_surface_id(uuid4())
    feed_def = {
        "source": {"kind": KIND_DATASOURCE, "connection_id": ds_id, "engine": "prometheus", "query": "up"},
        "shape": {"kind": "value"},
        "every": 60,
    }
    doc = {
        "version": A2UI_VERSION,
        "createSurface": {
            "surfaceId": sid,
            "catalogId": CATALOG_ID,
            "metadata": {"extensions": {FEEDS_EXTENSION: {"payments_up": feed_def}}},
            "components": [
                {"id": "root", "component": "Stack", "children": ["m1"]},
                {"id": "m1", "component": "Stat", "label": "Up", "value": {"@path": "/feeds/payments_up/value"}},
            ],
        },
    }
    return doc, feed_def, sid


# ── 2. allow_agent_read defaults & API toggle ─────────────────────────────────


def test_allow_agent_read_edition_defaults_and_api_toggle(db, ws, monkeypatch) -> None:
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    local_ds = _make_ds(db, ws, "Local Prom")
    assert local_ds["allow_agent_read"] is True

    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    ent_ds = _make_ds(db, ws, "Enterprise Prom")
    assert ent_ds["allow_agent_read"] is False

    # Owner can explicitly toggle via PATCH API (requires step-up on SaaS; bypass via local edition or step-up)
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    ctx, _ = h.member(db, ws, "owner")
    api = _ds_client(db, ctx)
    res = api.patch(f"/api/dashboards/datasources/{ent_ds['id']}", json={"allow_agent_read": True})
    assert res.status_code == 200, res.text
    assert res.json()["allow_agent_read"] is True

    res2 = api.patch(f"/api/dashboards/datasources/{ent_ds['id']}", json={"allow_agent_read": False})
    assert res2.status_code == 200, res2.text
    assert res2.json()["allow_agent_read"] is False

    # P2-2: DPO audit log captures allow_agent_read on create and allow_agent_read_changed on toggle
    from core.workspaces.audit import AuditLog
    from services.dashboards.telemetry.datasources import DATASOURCE_CREATED, DATASOURCE_UPDATED

    logs = (
        db.query(AuditLog)
        .filter(AuditLog.workspace_id == ws, AuditLog.action.in_([DATASOURCE_CREATED, DATASOURCE_UPDATED]))
        .order_by(AuditLog.id.asc())
        .all()
    )
    created_ent = [row for row in logs if row.action == DATASOURCE_CREATED and row.details.get("datasource_id") == ent_ds["id"]]
    assert created_ent and created_ent[0].details.get("allow_agent_read") is False
    updated_ent = [row for row in logs if row.action == DATASOURCE_UPDATED and row.details.get("datasource_id") == ent_ds["id"]]
    assert len(updated_ent) == 2
    assert updated_ent[0].details.get("allow_agent_read") is True
    assert updated_ent[0].details.get("allow_agent_read_changed") is True
    assert updated_ent[1].details.get("allow_agent_read") is False
    assert updated_ent[1].details.get("allow_agent_read_changed") is True


# ── 3. Agent CRUD validation & workspace:manage escalation guard ──────────────


def test_agent_telemetry_datasource_grants_rbac_and_stale_handling(db, ws, monkeypatch) -> None:
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    owner_ctx, _ = h.member(db, ws, "owner")
    editor_ctx, _ = h.member(db, ws, "editor")
    owner_api = _agents_client(db, owner_ctx)
    editor_api = _agents_client(db, editor_ctx)

    enabled_ds = _make_ds(db, ws, "Prod Prom", is_enabled=True)
    disabled_ds = _make_ds(db, ws, "Disabled Prom", is_enabled=False)
    other_ws = h.workspace(db)
    other_ds = _make_ds(db, other_ws, "Other WS Prom", is_enabled=True)

    jef = _make_agent(db, ws, "Jef")

    # Editor cannot grant a new telemetry datasource (403 — prevents agents:update escalation)
    res_esc = editor_api.put(f"/api/agents/{jef.id}", json={"configuration": {CONFIG_KEY: [enabled_ds["id"]]}})
    assert res_esc.status_code == 403, res_esc.text

    # Owner cannot grant disabled or cross-workspace datasource (400, matching module grant validation)
    res_dis = owner_api.put(f"/api/agents/{jef.id}", json={"configuration": {CONFIG_KEY: [disabled_ds["id"]]}})
    assert res_dis.status_code == 400, res_dis.text
    res_other = owner_api.put(f"/api/agents/{jef.id}", json={"configuration": {CONFIG_KEY: [other_ds["id"]]}})
    assert res_other.status_code == 400, res_other.text

    # Owner CAN grant enabled workspace datasource (and uppercase/duplicate UUIDs are canonicalized on save)
    res_ok = owner_api.put(
        f"/api/agents/{jef.id}",
        json={"configuration": {CONFIG_KEY: [f"  {enabled_ds['id'].upper()}  ", enabled_ds["id"]]}},
    )
    assert res_ok.status_code == 200, res_ok.text
    assert res_ok.json()["configuration"][CONFIG_KEY] == [enabled_ds["id"]]

    # P1-2: editor cannot bloat JSONB with repeated existing grants past AGENT_MAX_TELEMETRY_DATASOURCES
    res_bloat = editor_api.put(
        f"/api/agents/{jef.id}",
        json={"configuration": {CONFIG_KEY: [enabled_ds["id"]] * 25}},
    )
    assert res_bloat.status_code == 400, res_bloat.text

    # Disabling the datasource later does NOT trap unrelated edits by an editor
    update_datasource(
        db, PageCaller(workspace_id=ws, user_id=None, role="owner"), enabled_ds["id"], {"is_enabled": False}
    )
    res_rename = editor_api.put(f"/api/agents/{jef.id}", json={"name": "Jef SRE"})
    assert res_rename.status_code == 200, res_rename.text
    assert res_rename.json()["name"] == "Jef SRE"

    # Editor CAN revoke an existing grant (even while disabled) without workspace:manage
    res_revoke = editor_api.put(f"/api/agents/{jef.id}", json={"configuration": {CONFIG_KEY: []}})
    assert res_revoke.status_code == 200, res_revoke.text
    assert res_revoke.json()["configuration"][CONFIG_KEY] == []


# ── 4. Per-agent dashboard discovery & admission enforcement ──────────────────


def test_per_agent_dashboard_discovery_and_admission_enforcement(db, ws, monkeypatch) -> None:
    from services.dashboards.telemetry import datasources as ds_svc

    monkeypatch.setattr(config, "DASHBOARD_TELEMETRY_ENABLED", True)
    monkeypatch.setattr(
        ds_svc,
        "datasource_metadata_sync",
        lambda _db, _ws, ds_id: {"datasource": {"id": str(ds_id)}, "metrics": ["up"], "labels": ["namespace"]},
    )
    ctx, pk = h.member(db, ws, "owner")
    ds1 = _make_ds(db, ws, "Payments Prom", is_enabled=True)
    ds2 = _make_ds(db, ws, "Auth Prom", is_enabled=True)

    auto = _make_agent(db, ws, "Auto", is_system_agent=True, slug=f"auto-{ws}")
    jef_unassigned = _make_agent(db, ws, "Jef Unassigned", configuration={})
    jef_granted = _make_agent(db, ws, "Jef Granted", configuration={CONFIG_KEY: [ds1["id"]]})

    assert agent_can_use_telemetry_datasource(db, auto, ds1["id"]) is True
    assert agent_can_use_telemetry_datasource(db, jef_unassigned, ds1["id"]) is False
    assert agent_can_use_telemetry_datasource(db, jef_granted, ds1["id"]) is True
    assert agent_can_use_telemetry_datasource(db, jef_granted, ds2["id"]) is False

    # driving_caller carries _agent_id as AgentPageCaller
    caller_jef = hd.driving_caller(db, ws, {"_driving_user_id": pk, "_agent_id": jef_unassigned.id})
    assert isinstance(caller_jef, AgentPageCaller) and caller_jef.agent_id == jef_unassigned.id

    caller_granted = AgentPageCaller(workspace_id=ws, user_id=pk, role="owner", agent_id=jef_granted.id)
    caller_auto = AgentPageCaller(workspace_id=ws, user_id=pk, role="owner", agent_id=auto.id)
    caller_human = PageCaller(workspace_id=ws, user_id=pk, role="owner")

    # list_sources overview filters by per-agent grant
    ov_unassigned = list_sources(db, ws, "owner", agent_id=jef_unassigned.id)
    assert ov_unassigned["datasources"] == []
    ov_granted = list_sources(db, ws, "owner", agent_id=jef_granted.id)
    assert [d["connection_id"] for d in ov_granted["datasources"]] == [ds1["id"]]
    ov_auto = list_sources(db, ws, "owner", agent_id=auto.id)
    assert {d["connection_id"] for d in ov_auto["datasources"]} == {ds1["id"], ds2["id"]}

    # list_sources(datasource=...) refuses unassigned specialist agent fail-closed
    with pytest.raises(FeedRefused):
        list_sources(db, ws, "owner", datasource=ds1["id"], agent_id=jef_unassigned.id)
    with pytest.raises(FeedRefused):
        list_sources(db, ws, "owner", datasource=ds2["id"], agent_id=jef_granted.id)
    meta = list_sources(db, ws, "owner", datasource=ds1["id"], agent_id=jef_granted.id)
    assert meta["datasource"]["datasource"]["id"] == ds1["id"]

    # admit_trial, check_draft, and checked_version enforce per-agent grants on BOTH interactive & unattended agents
    doc, feed_def, sid = _sample_doc(ds1["id"])
    checked_feed("payments_up", feed_def)
    checked_page(doc, kind=DASHBOARD, surface_id=sid)

    # Unassigned interactive specialist agent -> refused
    with pytest.raises(PageProblem):
        admit_trial(db, caller_jef, feed_def)
    with pytest.raises(PageProblem):
        check_draft(db, caller_jef, doc)
    with pytest.raises(PageProblem):
        checked_document(db, ws, doc, sid, agent_id=calling_agent_id_of(caller_jef))

    # Unassigned unattended specialist agent (MakerCaller) -> refused
    unattended_unassigned = MakerCaller(
        workspace_id=ws, user_id=None, role="owner", maker=Maker(MAKER_AGENT, str(jef_unassigned.id))
    )
    with pytest.raises(PageProblem):
        admit_trial(db, unattended_unassigned, feed_def)
    with pytest.raises(PageProblem):
        checked_document(db, ws, doc, sid, agent_id=calling_agent_id_of(unattended_unassigned))

    # Granted interactive & unattended specialist agent, Auto, and direct human -> allowed
    unattended_granted = MakerCaller(
        workspace_id=ws, user_id=None, role="owner", maker=Maker(MAKER_AGENT, str(jef_granted.id))
    )
    for ok_caller in (caller_granted, unattended_granted, caller_auto, caller_human):
        admit_trial(db, ok_caller, feed_def)
        assert check_draft(db, ok_caller, doc).feeds
        checked_document(db, ws, doc, sid, agent_id=calling_agent_id_of(ok_caller))

    # P1-1: no enumeration oracle in feed_problem — unassigned agent gets generic denial BEFORE
    # datasource name/engine/disabled/tenant errors can leak
    from services.dashboards.feeds.allowed import feed_problem

    secret_disabled = _make_ds(db, ws, "Secret Payments Prom", is_enabled=False)
    bad_engine_feed = checked_feed(
        "probe",
        {
            "source": {"kind": KIND_DATASOURCE, "connection_id": secret_disabled["id"], "engine": "loki", "query": '{app="x"}'},
            "shape": {"kind": "table"},
            "every": 60,
        },
    )
    prob = feed_problem(db, ws, bad_engine_feed, agent_id=jef_unassigned.id)
    assert prob is not None
    assert prob.message == AGENT_DATASOURCE_DENIED_GENERIC
    assert "Secret Payments Prom" not in prob.message
    assert "loki" not in prob.message.lower()

    # P2-4: authorized_datasources_for_agent fails closed on cross-workspace Auto/agent
    other_ws = h.workspace(db)
    other_auto = _make_agent(db, other_ws, "Auto", is_system_agent=True, slug=f"auto-{other_ws}")
    assert authorized_datasources_for_agent(db, ws, other_auto) == []
    assert [str(r.id) for r in authorized_datasources_for_agent(db, ws, auto)] == sorted([ds1["id"], ds2["id"]], key=lambda i: "Auth Prom" if i == ds2["id"] else "Payments Prom")
