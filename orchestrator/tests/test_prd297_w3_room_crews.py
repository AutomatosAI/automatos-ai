"""PRD-297 Wave 3 (US-301, US-302, §5.6, D2/D4) — a room kind's crew per workspace.

Covers:
* Default suggested crew when no workspace crew is saved (``GET /api/rooms/kinds``, ``GET .../crew``, ``POST /api/rooms``).
* Saving a workspace crew (``PUT .../crew``) applies to new rooms and exposes each agent's purpose.
* D4: adding a workspace agent to a crew grants ``configuration.modules`` in the same transaction (respecting
  ``AGENT_MAX_MODULES``); removing it leaves ``configuration.modules`` intact and reports ``still_working_with``,
  while ``revoke_module_agent_ids`` ends the grant in the same step.
* A newer package never overwrites a workspace's crew and flags ``suggestion_changed``; ``DELETE .../crew``
  resets to the updated suggestion.
* Per-room override (``POST /api/rooms`` with ``agentIds`` / ``includeAuto``) affects only that room and leaves
  ``workspace_room_kind_crews`` untouched.
* Paused, removed, and over-limit agents in a saved crew or per-room override are reported in ``leftOut``.
* Permission gates (``members:read`` for GET, ``rooms:manage`` for PUT/DELETE, 403 for editor/viewer/keys,
  404 when ``ROOMS_ENABLED`` is off) and ``route-manifest.json`` registration.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from api import room_crews as room_crews_api
from api import rooms as rooms_api
from config import config
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import get_db
from core.models.core import Agent
from core.models.rooms import WorkspaceRoomKindCrew
from services.module_host import entitlement, switching
from services.module_host.agent_modules import CONFIG_KEY, agent_works_with, modules_named
from services.module_host.entitlement import ProviderRegistry
from services.module_host.packages import Actor
from services.rooms.crews import AGENT_MODULE_LIMIT, CREW_TOO_LARGE
from services.rooms.kind_rooms import ROOM_FULL
from services.rooms.kinds import AGENT_REMOVED, MODULE_OFF
from tests import helpers_prd288_w1_modules as h
from tests import helpers_prd290_w1_brings as b
from tests import helpers_prd290_w2_rooms as r

ORCH_ROOT = Path(__file__).resolve().parent.parent


# ── Pure manifest & unit checks ───────────────────────────────────────────────


def test_crew_routes_are_in_route_manifest() -> None:
    manifest = json.loads((ORCH_ROOT / "reports" / "route-manifest.json").read_text(encoding="utf-8"))
    pairs = {(entry["method"], entry["path"]) for entry in manifest["routes"]}
    path = "/api/rooms/kinds/{module_id}/{kind_name}/crew"
    assert ("GET", path) in pairs
    assert ("PUT", path) in pairs
    assert ("DELETE", path) in pairs


# ── Postgres integration fixtures ─────────────────────────────────────────────


@pytest.fixture
def db(test_engine, monkeypatch):
    monkeypatch.setattr(config, "AUTH_EDITION", "local")
    monkeypatch.setattr(config, "AUTOMATOS_VERSION", "dev")
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    monkeypatch.setattr(entitlement, "REGISTRY", ProviderRegistry())
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


@pytest.fixture
def ws(db):
    return h.workspace(db)


@pytest.fixture
def auto(db, ws):
    row = b.auto(db, ws)
    db.commit()
    return row


@pytest.fixture
def crew_mod(db, ws, auto):
    module = r.crew_with_rooms()
    module.package = b.add(db, ws, module)
    switching.switch_on(db, Actor(workspace_id=ws, user_id=None), module.package, [])
    return module


@pytest.fixture
def owner(db, ws):
    ctx, _pk = h.member(db, ws, "owner")
    return ctx


def _client(db, ctx) -> TestClient:
    app = FastAPI()
    app.include_router(room_crews_api.router)
    app.include_router(rooms_api.router)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_request_context_hybrid] = lambda: ctx
    return TestClient(app)


def _custom_agent(db, ws, name: str, *, job_title: str | None = None, description: str | None = None,
                  configuration: dict | None = None, status: str = "active") -> Agent:
    row = Agent(
        name=name,
        agent_type="custom",
        owner_type="workspace",
        owner_id=str(ws),
        workspace_id=ws,
        status=status,
        job_title=job_title,
        description=description,
        configuration=configuration or {},
    )
    db.add(row)
    db.commit()
    return row


def _room_agents(room_json: dict) -> dict[str, int]:
    return {member["name"]: member["id"] for member in room_json["members"] if member["type"] == "agent"}


def _crew_url(module_id: str, kind_name: str) -> str:
    return f"/api/rooms/kinds/{module_id}/{kind_name}/crew"


# ── US-301: Default crew, custom crew, D4 grants/revokes ──────────────────────


def test_default_suggested_crew_when_none_set(db, ws, crew_mod, auto, owner) -> None:
    api = _client(db, owner)

    kinds = api.get("/api/rooms/kinds").json()["kinds"]
    review = next(item for item in kinds if item["name"] == f"{crew_mod.id}/review")
    assert review["is_custom_crew"] is False
    assert review["suggestion_changed"] is False
    assert [m["name"] for m in review["crew"]] == ["Watchkeeper", "Mate", "Auto"]
    assert review["crew"][-1]["is_auto"] is True

    detail = api.get(_crew_url(crew_mod.id, "review"))
    assert detail.status_code == 200, detail.text
    body = detail.json()
    assert body["is_custom_crew"] is False
    assert body["include_auto"] is True
    assert body["suggestion_changed"] is False
    assert [m["name"] for m in body["crew"]] == ["Watchkeeper", "Mate", "Auto"]


def test_custom_crew_saved_applied_on_new_rooms_and_d4_grants_and_revokes(db, ws, crew_mod, auto, owner) -> None:
    api = _client(db, owner)
    copies = b.copies(db, ws, crew_mod.id)
    specialist = _custom_agent(db, ws, "Incident Lead", job_title="Coordinates response")

    assert agent_works_with(db, specialist, crew_mod.id) is False

    # Save custom crew: Watchkeeper (module copy) + Incident Lead (workspace agent), no Auto.
    put = api.put(
        _crew_url(crew_mod.id, "review"),
        json={"agent_ids": [copies["Watchkeeper"].id, specialist.id], "include_auto": False},
    )
    assert put.status_code == 200, put.text
    saved = put.json()
    assert saved["is_custom_crew"] is True
    assert saved["include_auto"] is False
    assert saved["agent_ids"] == [copies["Watchkeeper"].id, specialist.id]
    assert saved["granted_agent_ids"] == [specialist.id]  # Watchkeeper already works with module
    assert saved["still_working_with"] == []

    # D4: Incident Lead now has crew_mod.id in configuration.modules.
    db.expire_all()
    refreshed = db.get(Agent, specialist.id)
    assert crew_mod.id in modules_named(refreshed.configuration)
    assert agent_works_with(db, refreshed, crew_mod.id) is True

    # GET /api/rooms/kinds reflects custom crew with purpose.
    kinds = api.get("/api/rooms/kinds").json()["kinds"]
    review = next(item for item in kinds if item["name"] == f"{crew_mod.id}/review")
    assert review["is_custom_crew"] is True
    assert review["auto"] is False
    assert review["agents"] == 2
    assert review["crew"] == [
        {
            "id": copies["Watchkeeper"].id,
            "name": "Watchkeeper",
            "purpose": review["crew"][0]["purpose"],
            "is_auto": False,
        },
        {
            "id": specialist.id,
            "name": "Incident Lead",
            "purpose": "Coordinates response",
            "is_auto": False,
        },
    ]

    # New room gets the custom crew (no Mate, no Auto).
    made = api.post("/api/rooms", json={"title": "Custom crew room", "roomKind": f"{crew_mod.id}/review"})
    assert made.status_code == 201, made.text
    assert _room_agents(made.json()) == {"Watchkeeper": copies["Watchkeeper"].id, "Incident Lead": specialist.id}

    # D4 removal without revoke: keeps configuration.modules intact and reports still_working_with.
    remove_keep = api.put(
        _crew_url(crew_mod.id, "review"),
        json={"agent_ids": [copies["Watchkeeper"].id], "include_auto": True},
    )
    assert remove_keep.status_code == 200, remove_keep.text
    assert remove_keep.json()["still_working_with"] == [{"id": specialist.id, "name": "Incident Lead"}]
    db.expire_all()
    assert crew_mod.id in modules_named(db.get(Agent, specialist.id).configuration)

    # Re-add specialist (already has grant -> not re-granted), then remove WITH revoke_module_agent_ids.
    readd = api.put(
        _crew_url(crew_mod.id, "review"),
        json={"agent_ids": [copies["Watchkeeper"].id, specialist.id], "include_auto": False},
    )
    assert readd.status_code == 200 and readd.json()["granted_agent_ids"] == []

    remove_revoke = api.put(
        _crew_url(crew_mod.id, "review"),
        json={
            "agent_ids": [copies["Watchkeeper"].id],
            "include_auto": False,
            "revoke_module_agent_ids": [specialist.id],
        },
    )
    assert remove_revoke.status_code == 200, remove_revoke.text
    assert remove_revoke.json()["revoked_agent_ids"] == [specialist.id]
    assert remove_revoke.json()["still_working_with"] == []
    db.expire_all()
    assert crew_mod.id not in modules_named(db.get(Agent, specialist.id).configuration)


def test_d4_respects_agent_max_modules_and_rolls_back_atomically(db, ws, crew_mod, owner, monkeypatch) -> None:
    monkeypatch.setattr(config, "AGENT_MAX_MODULES", 1)
    api = _client(db, owner)
    busy = _custom_agent(db, ws, "Busy Agent", configuration={CONFIG_KEY: ["other.mod"]})

    res = api.put(_crew_url(crew_mod.id, "review"), json={"agent_ids": [busy.id], "include_auto": False})
    assert res.status_code == 422
    assert res.json()["detail"] == AGENT_MODULE_LIMIT.format(name="Busy Agent", limit=1)
    assert db.query(WorkspaceRoomKindCrew).filter(WorkspaceRoomKindCrew.workspace_id == ws).count() == 0


def test_newer_package_leaves_custom_crew_unchanged_and_flags_suggestion_changed(db, ws, crew_mod, auto, owner) -> None:
    api = _client(db, owner)
    specialist = _custom_agent(db, ws, "On-Call")

    # Workspace customizes review crew.
    put = api.put(_crew_url(crew_mod.id, "review"), json={"agent_ids": [specialist.id], "include_auto": False})
    assert put.status_code == 200 and put.json()["suggestion_changed"] is False

    # Operator upgrades the package so the suggested crew for 'review' changes (only Watchkeeper, auto=False).
    updated_doc = r.rooms_doc([
        r.kind("review", "Review", [crew_mod.ids.watch], auto=False),
        r.kind("watch", "Watch", [crew_mod.ids.watch]),
    ])
    upgraded = r.with_rooms_text(crew_mod, updated_doc)
    upgraded.manifest["version"] = "0.2.0"
    b.add(db, ws, upgraded, files=upgraded.files, manifest=upgraded.manifest)
    db.commit()

    # Workspace's custom crew is untouched, and suggestion_changed is flagged on both endpoints.
    detail = api.get(_crew_url(crew_mod.id, "review")).json()
    assert detail["is_custom_crew"] is True
    assert detail["suggestion_changed"] is True
    assert detail["agent_ids"] == [specialist.id]

    kinds = api.get("/api/rooms/kinds").json()["kinds"]
    review = next(item for item in kinds if item["name"] == f"{crew_mod.id}/review")
    assert review["suggestion_changed"] is True

    # New rooms still get the workspace's saved crew until reset.
    room_before = api.post("/api/rooms", json={"title": "Before reset", "roomKind": f"{crew_mod.id}/review"}).json()
    assert _room_agents(room_before) == {"On-Call": specialist.id}

    # DELETE resets to the updated suggestion.
    reset = api.delete(_crew_url(crew_mod.id, "review"))
    assert reset.status_code == 200, reset.text
    reset_body = reset.json()
    assert reset_body["is_custom_crew"] is False
    assert reset_body["suggestion_changed"] is False
    assert [m["name"] for m in reset_body["crew"]] == ["Watchkeeper"]

    room_after = api.post("/api/rooms", json={"title": "After reset", "roomKind": f"{crew_mod.id}/review"}).json()
    assert set(_room_agents(room_after)) == {"Watchkeeper"}


# ── US-302: Per-room crew override on POST /api/rooms ─────────────────────────


def test_per_room_override_leaves_saved_crew_unchanged(db, ws, crew_mod, auto, owner) -> None:
    api = _client(db, owner)
    copies = b.copies(db, ws, crew_mod.id)
    guest = _custom_agent(db, ws, "Guest Analyst", job_title="Ad-hoc analysis")

    # Save a workspace crew of [Watchkeeper] + Auto.
    assert api.put(
        _crew_url(crew_mod.id, "review"),
        json={"agent_ids": [copies["Watchkeeper"].id], "include_auto": True},
    ).status_code == 200

    # Override for one room only: just Guest Analyst, no Auto.
    custom_room = api.post(
        "/api/rooms",
        json={
            "title": "One-off review",
            "roomKind": f"{crew_mod.id}/review",
            "agentIds": [guest.id],
            "includeAuto": False,
        },
    )
    assert custom_room.status_code == 201, custom_room.text
    assert _room_agents(custom_room.json()) == {"Guest Analyst": guest.id}

    # Override to empty crew for one room.
    empty_room = api.post(
        "/api/rooms",
        json={
            "title": "Solo review",
            "roomKind": f"{crew_mod.id}/review",
            "agentIds": [],
            "includeAuto": False,
        },
    )
    assert empty_room.status_code == 201, empty_room.text
    assert _room_agents(empty_room.json()) == {}

    # Saved crew is completely unchanged: next room without agentIds gets Watchkeeper + Auto.
    normal_room = api.post("/api/rooms", json={"title": "Normal review", "roomKind": f"{crew_mod.id}/review"})
    assert normal_room.status_code == 201, normal_room.text
    assert _room_agents(normal_room.json()) == {"Watchkeeper": copies["Watchkeeper"].id, "Auto": auto.id}


# ── Eligibility, pause, removed, and limit reporting ──────────────────────────


def test_paused_removed_and_over_limit_agents_in_saved_crew_reported_in_left_out(
    db, ws, crew_mod, auto, owner, monkeypatch
) -> None:
    api = _client(db, owner)
    a1 = _custom_agent(db, ws, "Alpha")
    a2 = _custom_agent(db, ws, "Beta")
    a3 = _custom_agent(db, ws, "Gamma")

    assert api.put(
        _crew_url(crew_mod.id, "review"),
        json={"agent_ids": [a1.id, a2.id, a3.id], "include_auto": True},
    ).status_code == 200

    # Pause Beta and delete Gamma after the crew was saved; limit room to 1 agent so Auto is over limit.
    a1_id, a2_id, a3_id = a1.id, a2.id, a3.id
    db.execute(text("UPDATE agents SET status = 'paused' WHERE id = :id"), {"id": a2_id})
    db.execute(text("DELETE FROM agents WHERE id = :id"), {"id": a3_id})
    db.commit()
    monkeypatch.setattr(config, "ROOM_MAX_AGENT_MEMBERS", 1)

    made = api.post("/api/rooms", json={"title": "Degraded crew", "roomKind": f"{crew_mod.id}/review"})
    assert made.status_code == 201, made.text
    room = made.json()
    assert _room_agents(room) == {"Alpha": a1_id}

    left = {item["name"]: item["reason"] for item in room["leftOut"]}
    assert "Beta" in left
    assert f"Agent #{a3_id}" in left and left[f"Agent #{a3_id}"] == AGENT_REMOVED
    assert left["Auto"] == ROOM_FULL.format(limit=1, what="agents")


def test_set_crew_rejects_over_limit_paused_or_off_module(db, ws, crew_mod, owner, monkeypatch) -> None:
    api = _client(db, owner)
    a1 = _custom_agent(db, ws, "Active One")
    a2 = _custom_agent(db, ws, "Active Two")
    paused = _custom_agent(db, ws, "Paused One", status="paused")

    # Over ROOM_MAX_AGENT_MEMBERS (2 agents + Auto = 3 > 2).
    monkeypatch.setattr(config, "ROOM_MAX_AGENT_MEMBERS", 2)
    too_many = api.put(_crew_url(crew_mod.id, "review"), json={"agent_ids": [a1.id, a2.id], "include_auto": True})
    assert too_many.status_code == 422
    assert too_many.json()["detail"] == CREW_TOO_LARGE.format(limit=2)

    # Paused agent rejected.
    bad_agent = api.put(_crew_url(crew_mod.id, "review"), json={"agent_ids": [paused.id], "include_auto": False})
    assert bad_agent.status_code == 422

    # Switch module off -> 422 MODULE_OFF.
    switching.switch_off(db, Actor(workspace_id=ws, user_id=None), crew_mod.package)
    off_res = api.put(_crew_url(crew_mod.id, "review"), json={"agent_ids": [a1.id], "include_auto": False})
    assert off_res.status_code == 422
    assert off_res.json()["detail"] == MODULE_OFF.format(kind=f"{crew_mod.id}/review", module=crew_mod.id)


# ── Permission gates & feature flag ───────────────────────────────────────────


def test_permission_gates_and_rooms_enabled_flag(db, ws, crew_mod, owner, monkeypatch) -> None:
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    admin_ctx, _ = h.member(db, ws, "admin")
    editor_ctx, _ = h.member(db, ws, "editor")
    viewer_ctx, _ = h.member(db, ws, "viewer")
    key_ctx = h.server_key(ws)
    url = _crew_url(crew_mod.id, "review")
    helper = _custom_agent(db, ws, "Helper")
    payload = {"agent_ids": [helper.id], "include_auto": False}

    # GET requires members:read (owner, admin, editor, viewer allowed; server key 403).
    for ctx in (owner, admin_ctx, editor_ctx, viewer_ctx):
        assert _client(db, ctx).get(url).status_code == 200
    assert _client(db, key_ctx).get(url).status_code == 403

    # PUT and DELETE require rooms:manage (owner, admin allowed; editor, viewer, server key 403).
    for ctx in (editor_ctx, viewer_ctx, key_ctx):
        assert _client(db, ctx).put(url, json=payload).status_code == 403
        assert _client(db, ctx).delete(url).status_code == 403

    assert _client(db, admin_ctx).put(url, json=payload).status_code == 200
    assert _client(db, admin_ctx).delete(url).status_code == 200

    # ROOMS_ENABLED=False -> 404 on every crew route.
    monkeypatch.setattr(config, "ROOMS_ENABLED", False)
    assert _client(db, owner).get(url).status_code == 404
    assert _client(db, owner).put(url, json=payload).status_code == 404
    assert _client(db, owner).delete(url).status_code == 404


def test_stale_saved_agent_does_not_trap_resave_and_revoke_is_limited_to_removed_crew(
    db, ws, crew_mod, auto, owner
) -> None:
    """Stale saved agents drop cleanly on re-save; revokes only affect agents removed from this crew."""
    from core.workspaces.audit import AuditLog
    from services.rooms.audit import ROOM_CREW_RESET, ROOM_CREW_SET

    api = _client(db, owner)
    alpha = _custom_agent(db, ws, "Alpha")
    beta = _custom_agent(db, ws, "Beta")
    bystander = _custom_agent(db, ws, "Bystander", configuration={"modules": [crew_mod.id]})

    url = _crew_url(crew_mod.id, "review")
    first = api.put(url, json={"agent_ids": [alpha.id, beta.id], "include_auto": True})
    assert first.status_code == 200, first.text

    # Deactivate Beta after saving; manager can still re-save with the GET's agent_ids (stale Beta dropped).
    db.execute(text("UPDATE agents SET status = 'inactive' WHERE id = :id"), {"id": beta.id})
    db.commit()
    resaved = api.put(
        url,
        json={
            "agent_ids": [alpha.id, beta.id],
            "include_auto": False,
            "revoke_module_agent_ids": [bystander.id],
        },
    )
    assert resaved.status_code == 200, resaved.text
    assert resaved.json()["agent_ids"] == [alpha.id]
    assert resaved.json()["revoked_agent_ids"] == []
    db.refresh(bystander)
    assert agent_works_with(db, bystander, crew_mod.id) is True

    # POST /api/rooms with agentIds and omitted includeAuto defaults to the kind's crew include_auto (False).
    assert api.put(url, json={"agent_ids": [alpha.id], "include_auto": True}).status_code == 200
    made = api.post("/api/rooms", json={"title": "Keep Auto default", "roomKind": f"{crew_mod.id}/review", "agentIds": [alpha.id]})
    assert made.status_code == 201, made.text
    assert set(_room_agents(made.json())) == {"Alpha", "Auto"}

    # Reset writes audit row too.
    assert api.delete(url).status_code == 200
    actions = [
        row.action
        for row in db.query(AuditLog).filter(AuditLog.workspace_id == str(ws), AuditLog.resource_id == f"{crew_mod.id}/review").all()
    ]
    assert ROOM_CREW_SET in actions and ROOM_CREW_RESET in actions
