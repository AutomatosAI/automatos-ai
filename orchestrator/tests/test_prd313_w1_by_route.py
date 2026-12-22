"""PRD-313 US-108: each family of things, made, changed and removed through the app's own routes, and what the
workspace's log says afterwards. ``reports/audit-coverage.json`` is the claim; this reads the rows back.

Agents and Playbooks are in ``test_prd313_w1_capture.py``; credentials, API keys, channels and connected apps in
``test_prd313_w1_connections.py``; the calls an agent makes in ``test_prd313_w1_agent_actions.py``.
"""
from __future__ import annotations

import json
import uuid
from typing import Any, List, Tuple

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from api import (
    blog, board_tasks, context_policy, document_generation, missions, personas, rooms, shopify,
    socials, team, teams, workflows, workspace_files, workspace_skills,
    workspaces,
)
from config import config
from core.auth import hybrid, server_key_gate
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import engine
from core.models.core import Agent
from modules.tools.execution.unified_executor import UnifiedToolExecutor
from services.chat_interviews import register_decision_log
from services.deliverable_service import DeliverableService
from tests.helpers_prd313 import as_key, as_person, committed_world, signed_in_api

PLANTED = "sk-prd313-never-in-a-row"
Step = Tuple[str, str, Any, List[str]]

FAMILIES = {
    "teams": (teams.router, [("POST", "/api/teams", {"name": "Research"}, ["team:created"])]),
    "personas": (personas.router, [
        ("POST", "/api/workspaces/{workspace}/personas", {"name": "Calm", "system_prompt": PLANTED}, ["persona:created"]),
        ("PUT", "/api/workspaces/{workspace}/personas/{id}", {"name": "Calmer"}, ["persona:updated"]),
        ("DELETE", "/api/workspaces/{workspace}/personas/{id}", None, ["persona:deleted"]),
    ]),
    "document templates": (document_generation.router, [
        ("POST", "/api/documents/templates", {"name": "Letter", "format": "docx", "template_content": PLANTED},
         ["document_template:created"]),
        ("PUT", "/api/documents/templates/{id}", {"name": "Note"}, ["document_template:updated"]),
        ("DELETE", "/api/documents/templates/{id}", None, ["document_template:updated"]),
    ]),
    "blog posts": (blog.router, [
        ("POST", "/api/blog/posts", {"title": "Hello", "content": PLANTED}, ["blog_post:created"]),
        ("PUT", "/api/blog/posts/{id}", {"title": "Hello again"}, ["blog_post:updated"]),
        ("DELETE", "/api/blog/posts/{id}", None, ["blog_post:updated"]),
    ]),
    "tasks": (board_tasks.router, [
        ("POST", "/api/v1/tasks", {"title": "Write to the bank", "description": PLANTED}, ["task:created"]),
        ("PATCH", "/api/v1/tasks/{id}", {"title": "Write to the other bank"}, ["task:updated"]),
        ("PATCH", "/api/v1/tasks/{id}/status", {"status": "cancelled"}, ["task:updated"]),
        ("DELETE", "/api/v1/tasks/{id}", None, ["task:deleted"]),
    ]),
    "social plans": (socials.router, [
        ("POST", "/api/socials/plans", {
            "name": "Spring", "goal": PLANTED, "starts_on": "2030-03-01", "ends_on": "2030-03-31", "timezone": "UTC",
            "cadence": [{"channels": ["linkedin"], "format": "image", "days": ["mon"], "time": "09:00"}],
        }, ["social_plan:created"]),
        ("PUT", "/api/socials/plans/{id}", {"name": "Early spring"}, ["social_plan:updated"]),
        ("POST", "/api/socials/plans/{id}/topics", {"title": "Seeds", "angle": PLANTED}, ["social_topic:created"]),
        ("DELETE", "/api/socials/plans/{id}", None, ["social_plan:deleted"]),
    ]),
    "social posts": (socials.router, [
        ("POST", "/api/socials/posts", {"title": "Hello", "brief": PLANTED}, ["social_post:created"]),
        ("DELETE", "/api/socials/posts/{id}", None, ["social_post:deleted"]),
    ]),
    "workflows": (workflows.router, [
        ("POST", "/api/workflows", {"name": "Invoices", "description": PLANTED}, ["workflow:created"]),
        ("PUT", "/api/workflows/{id}", {"name": "Bills"}, ["workflow:updated"]),
        ("DELETE", "/api/workflows/{id}", None, ["workflow:deleted"]),
    ]),
    "the workspace's Socials switch": (workspaces.router, [
        ("PUT", "/api/workspaces/current/socials", {"socials": {"enabled": True}},
         ["workspace:updated", "document_template:created"]),
    ]),
    "how a Mission is approved": (missions.router, [
        ("PUT", "/api/missions/approval-policy", {"policy": "full_auto"}, ["workspace:updated"]),
    ]),
    "skills": (workspace_skills.router, [
        ("POST", "/api/workspaces/{workspace}/skills/create", {"name": "tidy-up", "content": f"# Tidy up\n\n{PLANTED}"},
         ["skill:created"]),
    ]),
    "the workspace's files": (workspace_files.router, [
        ("PUT", "/api/workspaces/{workspace}/files/content", {"path": "prd313/notes.txt", "content": PLANTED},
         ["file:written"]),
    ]),
    "which policy variant is used": (context_policy.router, [
        ("POST", "/api/policy/abtest/set", {"policy_a": "short", "policy_b": "long", "active": "B"},
         ["context_policy:variant_chosen"]),
    ]),
    "rooms": (rooms.router, [("POST", "/api/rooms", {"title": "Launch"}, ["room:created"])]),
}


@pytest.fixture
def world():
    with committed_world() as made:
        yield made


@pytest.fixture
def signed_in(world, monkeypatch):
    """The app with one family's routes. A route that also takes a server key signs people in by itself."""
    ctx = as_person(world)

    async def the_person(_request):
        hybrid._enrich_log_context(ctx)
        return ctx

    monkeypatch.setattr(server_key_gate, "get_request_context_hybrid", the_person)
    async def written(_self, _path, _content):
        return {"success": True}

    monkeypatch.setattr(workspace_files.WorkspaceClient, "write_file", written)
    monkeypatch.setattr(config, "ROOMS_ENABLED", True)
    return lambda router: signed_in_api(ctx, router, sign_in=get_request_context_hybrid)


def _id_in(answer: Any) -> Any:
    """The new thing's id, wherever its route puts it."""
    if isinstance(answer, dict):
        for key in ("id", "post_id", "task_id", "workflow_id", "template_id"):
            if answer.get(key) is not None:
                return answer[key]
        return next((found for value in answer.values() if (found := _id_in(value)) is not None), None)
    return None


@pytest.mark.parametrize("family", FAMILIES)
def test_what_a_person_did_is_in_the_workspaces_log(world, signed_in, family):
    router, steps = FAMILIES[family]
    api = signed_in(router)
    made, seen = None, 0
    for method, path, body, expected in steps:
        answer = api.request(method, path.format(workspace=world.workspace, id=made), json=body)
        assert answer.status_code < 300, f"{method} {path}: {answer.status_code} {answer.text}"
        rows = world.rows()[seen:]
        seen += len(rows)
        assert set(expected) <= {row.action for row in rows}, f"{method} {path} left {[row.action for row in rows]}"
        for row in rows:
            assert (row.user_id, row.actor_type) == (world.person, "user"), row.action
            assert PLANTED not in json.dumps([row.details, row.resource_name]), row.action
        if made is None:
            made = _id_in(answer.json())
            assert made is None or rows[0].resource_id == str(made), (rows[0].resource_id, made)


TOOLS = {
    "platform_create_agent": ({"name": "Grace", "description": PLANTED}, "agent:created"),
    "platform_create_template": ({"name": "Letter", "format": "docx", "blocks": [
        {"type": "text", "id": "b1", "content": [{"type": "text", "text": PLANTED}]}]},
                                 "document_template:created"),
    "platform_create_social_post": ({"title": "Hello", "copy": {"text": PLANTED}, "format": "text"}, "social_post:created"),
    "platform_create_task": ({"title": "Write to the bank", "description": PLANTED}, "task:created"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("tool", TOOLS)
async def test_what_an_agents_tool_did_is_the_agents(world, tool):
    """The tool leaves its own two rows, and the thing it changed leaves one more, by the same agent."""
    params, expected = TOOLS[tool]
    with Session(bind=engine) as db:
        ada = Agent(name="Ada", agent_type="custom", status="active", workspace_id=world.workspace, configuration={})
        db.add(ada)
        db.commit()
        before = len(world.rows())
        answer = await UnifiedToolExecutor(db).execute_tool(
            "platform_execute", {"action": tool, "params": params}, agent_id=ada.id,
            workspace_id=uuid.UUID(world.workspace), trace_id="turn-1",
            caller_context={"driving_user_id": str(world.person), "user_id": world.person, "system_role": "user"})
        db.commit()
        rows = world.rows()[before:]
        assert {"tool:started", "tool:finished", expected} <= {row.action for row in rows}, (answer, [r.action for r in rows])
        for row in rows:
            assert (row.actor_type, row.user_id, row.details["agent_id"]) == ("agent", world.person, ada.id), row.action
            assert PLANTED not in json.dumps([row.details, row.resource_name]), row.action


def test_a_store_that_connects_leaves_a_row_without_its_token(monkeypatch):
    """The store's own system calls it, with the install's key and nobody signed in."""
    monkeypatch.setattr(shopify, "_encrypt_secret", lambda _token: "encrypted")
    monkeypatch.setattr("services.sites.ensure_shopify_site_for_workspace", lambda *_: None)
    with committed_world() as world, Session(bind=engine) as db:
        shopify.connect_shopify_store(shopify.ConnectRequest(
            workspace_id=world.workspace, shop_domain="acme.myshopify.com", access_token=PLANTED), db, None)
        (row,) = world.rows("workspace:store_connected")
        assert (row.actor_type, row.details) == ("system", {"shop": "acme.myshopify.com"})


def test_an_onboarding_reset_leaves_a_row(monkeypatch):
    monkeypatch.setattr(config, "ONBOARDING_RESET_ENABLED", True)
    with committed_world() as world:
        api = signed_in_api(as_person(world), workspaces.router, sign_in=get_request_context_hybrid)
        answer = api.post("/api/workspaces/current/onboarding/reset", json={"wipe_built": True})
        assert answer.status_code == 200, answer.text
        (row,) = world.rows("workspace:onboarding_reset")
        assert (row.user_id, row.details["wipe_built"]) == (world.person, True)


def test_a_key_that_removes_a_member_is_named(monkeypatch):
    with committed_world() as world, Session(bind=engine) as db:
        member = db.execute(text("INSERT INTO users (email, username) VALUES (:e, :e) RETURNING id"),
                            {"e": f"gone-{uuid.uuid4().hex[:8]}@example.com"}).scalar_one()
        membership = db.execute(text("INSERT INTO workspace_members (workspace_id, user_id, role, is_active) "
                                     "VALUES (:w, :u, 'editor', true) RETURNING id"), {"w": world.workspace, "u": member}).scalar_one()
        db.commit()
        api = signed_in_api(as_key(world), team.router, sign_in=get_request_context_hybrid)
        api.app.dependency_overrides.update({gate.dependency: lambda: None for route in team.router.routes
                                             for gate in route.dependencies})
        answer = api.delete(f"{team.router.prefix}/members/{membership}".replace("{workspace_id}", world.workspace))
        assert answer.status_code == 200, answer.text
        (row,) = world.rows("member:removed")
        assert (row.actor_type, row.user_id, row.details["removed_user_id"]) == ("api_key", None, member)
        db.execute(text("DELETE FROM workspace_members WHERE id = :m"), {"m": membership})
        db.execute(text("DELETE FROM users WHERE id = :u"), {"u": member})
        db.commit()


def test_old_deliverables_are_pruned_with_a_row_each():
    with committed_world() as world, Session(bind=engine) as db:
        for n in range(3):
            db.execute(text("INSERT INTO deliverables (id, workspace_id, source_type, artifact_type, title, file_path, created_at) VALUES "
                            "(gen_random_uuid(), :w, 'heartbeat', 'report', :t, :t, now() - make_interval(days => :n))"),
                       {"w": world.workspace, "t": f"report {n}", "n": n})
        db.commit()
        gone = DeliverableService(db, world.workspace)._prune_old_deliverables("heartbeat", 1)
        db.commit()
        rows = world.rows("output:updated")
        assert sorted(row.resource_id for row in rows) == sorted(gone) and len(gone) == 2
        db.execute(text("DELETE FROM deliverables WHERE workspace_id = :w"), {"w": world.workspace})
        db.commit()


def test_an_interviews_decision_log_leaves_a_row():
    card = {"card_id": "card-1", "title": "Pricing", "target_deliverable_id": str(uuid.uuid4())}
    with committed_world() as world, Session(bind=engine) as db:
        assert register_decision_log(db, world.workspace, card, "decisions/pricing.md", user_id=world.person)
        (row,) = world.rows("output:created")
        assert "Decisions: Pricing" in json.dumps(row.details)
        db.execute(text("DELETE FROM deliverables WHERE workspace_id = :w"), {"w": world.workspace})
        db.commit()
