"""PRD-299 wave 4 (playbooks): the rows the tests of the Playbook list, stats, runs and Marketplace actions share.

A test file using these defines a module-scoped ``engine`` fixture (conftest's ``new_session`` binds to it), as
tests/helpers_prd299.py describes. ``seed_desk`` makes two workspaces:

- ours: a cook (an agent of its own); "Weekly menu" (featured, public, three steps with step ids, the second a
  review), "Stock 100% count" (public), "Kitchen notes" (not public) and a system Playbook "House menu"; runs of
  Weekly menu: one failed (its error and its failed step's error carry ``PRIVATE``), one completed and one
  running;
- another: "Elsewhere menu" with one completed run.

``seed_market`` adds Marketplace rows of no workspace, each named with the test's tag: an approved listing whose
timer and trigger address are set, one waiting for review, and one a Sync with Automatos Cloud wrote; and the
approved Marketplace agent the first one's steps name. ``drop_desk`` removes all of it, children first.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import text

from tests.helpers_prd299 import call_tool, make_workspace, tool_json, tool_text

PRIVATE = "the-walk-in-code-4471"
TABLES = ("approval_grants", "tool_execution_logs", "llm_usage", "board_tasks", "recipe_executions",
          "workflow_recipes", "agents", "sdk_api_keys")
BY_AGENT = ("agent_assigned_plugins", "agent_skills")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
REASONS = "SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid) ORDER BY id"
WEBHOOK = "hook-prd299-w4-secret"
TIMER = {"enabled": True, "cron_expression": "0 9 * * 1", "timezone": "Europe/Lisbon", "trigger_type": "schedule",
         "webhook_id": WEBHOOK}


def menu_steps(cook: Optional[int]) -> List[Dict[str, Any]]:
    """Draft, a review of the draft (it sends work back to step 1), then post; each with its step id."""
    return [{"step_id": "draft", "order": 1, "step_number": 1, "prompt_template": "Draft the menu",
             "agent_id": cook, "error_handling": "stop"},
            {"step_id": "check", "order": 2, "step_number": 2, "prompt_template": "Check the menu", "agent_id": cook,
             "error_handling": "stop", "review_gate": {"send_back_to": 1, "max_loops": 2}},
            {"step_id": "post", "order": 3, "step_number": 3, "prompt_template": "Post the menu", "agent_id": cook,
             "error_handling": "stop"}]


def agent(s: Any, ws: Optional[str], name: str, *, owner: str = "workspace") -> int:
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, description, configuration, owner_type, "
        "is_approved) VALUES (:n, 'custom', CAST(:w AS uuid), 'active', :n, CAST('{}' AS json), :o, true) "
        "RETURNING id"), {"n": name, "w": ws, "o": owner}).scalar()


def playbook(s: Any, ws: Optional[str], name: str, steps: List[Dict[str, Any]], **columns: Any) -> int:
    """A Playbook (of ``ws``, or of the Marketplace when ``ws`` is None); its id."""
    from core.models.core import WorkflowTemplate

    owner = "workspace" if ws else "marketplace"
    row = WorkflowTemplate(template_id=f"prd299w4-{uuid.uuid4().hex[:10]}", name=name, description=f"{name}.",
                           workspace_id=uuid.UUID(ws) if ws else None, owner_type=owner, owner_id=ws or owner,
                           template_definition={"steps": []}, created_by="prd299", steps=steps,
                           **{"tags": ["menu"], **columns})
    s.add(row)
    s.flush()
    return row.id


def run(s: Any, ws: str, playbook_id: int, status: str, **columns: Any) -> str:
    """A run of the Playbook; its execution id."""
    from core.models.core import RecipeExecution

    started = datetime.now(timezone.utc) - timedelta(hours=2)
    finished = started + timedelta(seconds=90) if status in ("completed", "failed") else None
    execution_id = f"exec-{uuid.uuid4().hex[:12]}"
    s.add(RecipeExecution(execution_id=execution_id, recipe_id=playbook_id, workspace_id=uuid.UUID(ws),
                          status=status, input_data={"day": "Monday"}, current_step=1, attempt_count=1,
                          triggered_by="prd299", started_at=started, completed_at=finished, **columns))
    s.flush()
    return execution_id


FAILED_STEPS = [{"status": "completed", "output": "A menu", "duration_ms": 40000, "agent_id": None},
                {"status": "failed", "error": f"stopped at {PRIVATE}", "duration_ms": 6000, "retries": 2}]


def seed_desk(new_session: Any) -> Dict[str, Any]:
    """Both workspaces, their agents, Playbooks and runs (see the module); the ids, by name."""
    ws, other = make_workspace(new_session, "prd299-w4-playbooks"), make_workspace(new_session, "prd299-w4-other")
    s = new_session()
    cook = agent(s, ws, "Cook")
    weekly = playbook(s, ws, "Weekly menu", menu_steps(cook), is_featured=True, is_public=True, popularity=50,
                      use_count=9, tags=["menu", "weekly"], quality_score=0.8, success_rate=75.0)
    desk = {"ws": ws, "other": other, "cook": cook, "weekly": weekly,
            "stock": playbook(s, ws, "Stock 100% count", menu_steps(cook), is_public=True, popularity=10,
                              use_count=3, tags=["stock", "weekly"]),
            "notes": playbook(s, ws, "Kitchen notes", menu_steps(cook), is_public=False, tags=["notes"]),
            "house": playbook(s, ws, "House menu", menu_steps(cook), is_system=True, is_public=False),
            "elsewhere": playbook(s, other, "Elsewhere menu", menu_steps(agent(s, other, "Their cook")))}
    desk["failed"] = run(s, ws, weekly, "failed", error_message=f"stopped at {PRIVATE}", step_results=FAILED_STEPS)
    desk["done"] = run(s, ws, weekly, "completed", step_results=[{"status": "completed", "output": "ok"}])
    desk["running"] = run(s, ws, weekly, "running")
    desk["their_run"] = run(s, other, desk["elsewhere"], "completed")
    s.commit()
    s.close()
    return desk


def seed_market(new_session: Any, tag: str) -> Dict[str, Any]:
    """The Marketplace rows of the module's docstring, each named with ``tag``; their ids, by name."""
    s = new_session()
    helper = agent(s, None, f"Market cook {tag}", owner="marketplace")
    steps = [{**step, "agent_name": f"Market cook {tag}", "agent_id": helper} for step in menu_steps(None)]
    market = {"helper": helper,
              "listed": playbook(s, None, f"Market menu {tag}", steps, is_approved=True, is_featured=True,
                                 install_count=4, recommended_agents=[f"Market cook {tag}"],
                                 schedule_config=dict(TIMER), marketplace_category="Kitchen",
                                 original_creator_id=None),
              "pending": playbook(s, None, f"Pending menu {tag}", steps, is_approved=False),
              "cloud": playbook(s, None, f"Cloud menu {tag}", steps, is_approved=True)}
    s.execute(text("INSERT INTO marketplace_cloud_items (item_type, external_id, version, revision, recipe_id) "
                   "VALUES ('playbook', :x, '1.0.0', :r, :id)"),
              {"x": uuid.uuid4().hex, "r": uuid.uuid4().hex, "id": market["cloud"]})
    s.commit()
    s.close()
    return market


def drop_desk(new_session: Any, workspaces: List[str], tag: Optional[str] = None) -> None:
    """Every row the tests leave in ``workspaces`` (the Marketplace copies of their Playbooks and their agents'
    children first), then the Marketplace rows carrying ``tag``."""
    s = new_session.sweep()
    for ws in workspaces:
        s.execute(text("DELETE FROM workflow_recipes WHERE workspace_id IS NULL AND cloned_from_id IN "
                       "(SELECT id FROM workflow_recipes WHERE workspace_id = CAST(:w AS uuid))"), {"w": ws})
        for table in BY_AGENT:
            s.execute(text(f"DELETE FROM {table} WHERE agent_id IN "  # noqa: S608
                           "(SELECT id FROM agents WHERE workspace_id = CAST(:w AS uuid))"), {"w": ws})
        for table in TABLES:
            s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:w AS uuid)"), {"w": ws})  # noqa: S608
        s.execute(text("DELETE FROM workspaces WHERE id = CAST(:w AS uuid)"), {"w": ws})
    if tag:
        like = {"t": f"%{tag}%"}
        s.execute(text("DELETE FROM workflow_recipes WHERE workspace_id IS NULL AND name LIKE :t"), like)
        s.execute(text("DELETE FROM agents WHERE workspace_id IS NULL AND name LIKE :t"), like)
    s.commit()
    s.close()


def scalar(new_session: Any, sql: str, **bound: Any) -> Any:
    s = new_session()
    try:
        return s.execute(text(sql), bound).scalar()
    finally:
        s.close()


def row(new_session: Any, sql: str, **bound: Any) -> Optional[Dict[str, Any]]:
    s = new_session()
    try:
        found = s.execute(text(sql), bound).mappings().first()
        return dict(found) if found is not None else None
    finally:
        s.close()


def reasons(new_session: Any, ws: str) -> List[str]:
    s = new_session()
    try:
        return [r[0] for r in s.execute(text(REASONS), {"w": ws}).all()]
    finally:
        s.close()


def act(client: Any, key: str, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
    """A tools/call of run_action: the raw result."""
    return call_tool(client, key, "run_action", {"action": action, "params": params})


def done(client: Any, key: str, action: str, params: Dict[str, Any]) -> Any:
    """A call that succeeded: its answer."""
    reply = act(client, key, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def refused(client: Any, key: str, action: str, params: Dict[str, Any]) -> str:
    """A call that was refused: the sentence it reads."""
    reply = act(client, key, action, params)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def on_a_keys_turn(new_session: Any, ws: str, handler: Any, params: Dict[str, Any], scopes: Any,
                   principal: str) -> Dict[str, Any]:
    """The handler, entered on a server key's turn as the granted run enters it, on a session of its own."""
    import asyncio

    from core.security.surface import SERVER_KEY, turn_surface

    s = new_session()
    try:
        with turn_surface(SERVER_KEY, scopes, key=principal):
            answer = asyncio.run(handler(s, uuid.UUID(ws), params))
        s.commit()
        return answer
    finally:
        s.close()


def off_a_keys_turn(new_session: Any, ws: str, handler: Any, params: Dict[str, Any]) -> Dict[str, Any]:
    """The handler on a turn that is no key's (Auto's, an agent's)."""
    import asyncio

    s = new_session()
    try:
        answer = asyncio.run(handler(s, uuid.UUID(ws), params))
        s.commit()
        return answer
    finally:
        s.close()


def as_json(value: Any) -> str:
    return json.dumps(value, default=str)


__all__ = ["FAILED_STEPS", "GRANTS", "PRIVATE", "TABLES", "TIMER", "WEBHOOK", "act", "agent", "as_json", "done",
           "drop_desk", "menu_steps", "off_a_keys_turn", "on_a_keys_turn", "playbook", "reasons", "refused", "row",
           "run", "scalar", "seed_desk", "seed_market"]
