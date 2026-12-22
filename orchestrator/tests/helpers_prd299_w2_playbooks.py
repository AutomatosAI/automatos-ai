"""PRD-299 wave 2: the shelf the tests of a server key's Playbook writes and runs share.

A test file using these defines a module-scoped ``engine`` fixture (conftest's ``new_session`` binds to it), as
tests/helpers_prd299.py describes. ``seed_shelf`` makes two workspaces:

- ours: a cook (an agent of its own), Auto (a platform agent), a session agent; "Weekly menu" (three steps, the
  second a review that sends work back to the first) and a system Playbook, "House menu";
- another: "Elsewhere menu".

``drop_shelf`` removes both, with every row the route's calls leave in them (``TABLES``, children first).
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import text

from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, tool_json, tool_text

TABLES = ("tool_execution_logs", "llm_usage", "board_tasks", "recipe_executions", "workflow_recipes", "agents",
          "sdk_api_keys")
WRITE = ("mcp:connect", "playbooks:write")
READ = ("mcp:connect", "playbooks:read")
EXECUTE = ("mcp:connect", "playbooks:execute")
PROMPT = "Draft the weekly menu from the market list"
GATE = {"send_back_to": 1, "max_loops": 2}


def _agent(s: Any, ws: str, name: str, configuration: Dict[str, Any], *, platform: bool = False) -> int:
    agent_id = s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, description, configuration, model_config) "
        "VALUES (:n, 'custom', CAST(:w AS uuid), 'active', :d, CAST(:c AS json), CAST(:m AS json)) RETURNING id"),
        {"n": name, "w": ws, "d": f"{name} for the kitchen", "c": json.dumps(configuration),
         "m": json.dumps({"model_id": "openai/gpt-4o-mini", "provider": "openrouter"})}).scalar()
    if platform:
        s.execute(text("UPDATE agents SET is_system_agent = true WHERE id = :id"), {"id": agent_id})
    return agent_id


def menu_steps(cook: int) -> List[Dict[str, Any]]:
    """Draft, a review of the draft (it sends work back to step 1), then post."""
    return [{"step_number": 1, "prompt_template": PROMPT, "agent_id": cook, "error_handling": "stop"},
            {"step_number": 2, "prompt_template": "Check the menu", "agent_id": cook, "error_handling": "stop",
             "review_gate": dict(GATE)},
            {"step_number": 3, "prompt_template": "Post the menu", "agent_id": cook, "error_handling": "stop"}]


def seed_playbook(s: Any, ws: str, name: str, steps: List[Dict[str, Any]], **columns: Any) -> int:
    """A Playbook of ``ws``; its id."""
    from core.models.core import WorkflowTemplate

    playbook = WorkflowTemplate(template_id=f"prd299-{uuid.uuid4().hex[:10]}", name=name, description=f"{name}.",
                                workspace_id=uuid.UUID(ws), owner_type="workspace", owner_id=ws,
                                template_definition={"steps": []}, created_by="prd299", tags=["menu"], steps=steps,
                                **columns)
    s.add(playbook)
    s.flush()
    return playbook.id


def seed_shelf(new_session: Any) -> Dict[str, Any]:
    """Both workspaces, their agents and Playbooks (see the module); the ids, by name."""
    ws, other = make_workspace(new_session, "prd299-w2-playbooks"), make_workspace(new_session, "prd299-w2-other")
    s = new_session()
    cook = _agent(s, ws, "Cook", {})
    auto = _agent(s, ws, "Auto", {}, platform=True)
    session = _agent(s, ws, "Laptop writer", {"runtime": "cli"})
    theirs = _agent(s, other, "Their cook", {})
    shelf = {"ws": ws, "other": other, "cook": cook, "auto": auto, "session": session,
             "menu": seed_playbook(s, ws, "Weekly menu", menu_steps(cook)),
             "house": seed_playbook(s, ws, "House menu", menu_steps(cook), is_system=True),
             "elsewhere": seed_playbook(s, other, "Elsewhere menu", menu_steps(theirs))}
    s.commit()
    s.close()
    return shelf


def drop_shelf(new_session: Any, shelf: Dict[str, Any]) -> None:
    drop_workspace(new_session, shelf["ws"], TABLES)
    drop_workspace(new_session, shelf["other"], TABLES)


def no_redis(monkeypatch: Any) -> None:
    """The write rate limit finds no Redis, as CI has none, and lets the call through (it fails open)."""
    monkeypatch.setattr("core.security.rate_limiter._get_redis", lambda: None)


def run_action(client: Any, key: str, action: str, params: Optional[Dict[str, Any]] = None) -> Tuple[bool, Any]:
    """(whether the call succeeded, its answer: JSON when it did, else the text the key reads)."""
    reply = call_tool(client, key, "run_action", {"action": action, "params": params or {}})
    if reply["isError"]:
        return False, tool_text(reply)
    return True, tool_json(reply)


def playbook_row(new_session: Any, playbook_id: int) -> Optional[Dict[str, Any]]:
    """The Playbook's stored columns the tests read; None when it is gone."""
    s = new_session()
    try:
        row = s.execute(text(
            "SELECT name, description, tags, steps, execution_config, schedule_config, created_by, "
            "created_by_user_id, owner_type, workspace_id, use_count FROM workflow_recipes WHERE id = :id"),
            {"id": playbook_id}).mappings().first()
        return dict(row) if row is not None else None
    finally:
        s.close()


def runs_of(new_session: Any, playbook_ids: Iterable[int]) -> List[Dict[str, Any]]:
    """Every run of these Playbooks, oldest first."""
    s = new_session()
    try:
        rows = s.execute(text(
            "SELECT execution_id, recipe_id, workspace_id, status, input_data, current_step, triggered_by, "
            "execution_metadata FROM recipe_executions WHERE recipe_id = ANY(:ids) ORDER BY id"),
            {"ids": list(playbook_ids)}).mappings().all()
        return [dict(row) for row in rows]
    finally:
        s.close()


def misspelled_ids(playbook_id: int) -> Tuple[Any, ...]:
    """``playbook_id`` in forms the key's rules do not read as an id, each of which a database or a lookup could
    still read as one: a float, its text, true, a sign, a space, an underscore between digits."""
    return (float(playbook_id), str(float(playbook_id)), True, f"+{playbook_id}", f" {playbook_id}",
            f"0_{playbook_id}")


def no_such_playbook(new_session: Any) -> int:
    """An id no Playbook has."""
    s = new_session()
    try:
        return int(s.execute(text("SELECT COALESCE(MAX(id), 0) + 100000 FROM workflow_recipes")).scalar())
    finally:
        s.close()


__all__ = ["EXECUTE", "GATE", "PROMPT", "READ", "TABLES", "WRITE", "drop_shelf", "menu_steps", "misspelled_ids",
           "no_redis", "no_such_playbook", "playbook_row", "run_action", "runs_of", "seed_playbook", "seed_shelf"]
