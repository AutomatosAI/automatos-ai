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
from sqlalchemy.orm import Session

from api import (
    blog, board_tasks, context_policy, document_generation, missions, personas, rooms,
    socials, teams, workflows, workspace_files, workspace_skills,
    workspaces,
)
from config import config
from core.auth import hybrid, server_key_gate
from core.auth.hybrid import get_request_context_hybrid
from core.database.database import engine
from core.models.core import Agent
from modules.tools.execution.unified_executor import UnifiedToolExecutor
from tests.helpers_prd313 import as_person, committed_world, signed_in_api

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
