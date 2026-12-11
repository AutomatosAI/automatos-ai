"""PRD-299 wave 2 (agents): the kitchen the agents write tests work in, shared by
tests/test_prd299_w2_key_writes_agents.py (through the route) and
tests/test_prd299_w2_key_writes_agents_handlers.py (the handlers and the gate, on a key's turn).

- ``seed``: a workspace's Baker (an agent of its own, with a persona and a heartbeat), its Auto (a system
  agent), an admin's agent (seen only by a role, as the CTO is) and a Writer (a session agent);
- ``add_skill``: a skill of the workspace's own, with tools or a script file of its own when asked;
- ``drop``: everything the tests leave in a workspace, children first;
- ``agent_row``: an agent's row as the database holds it now.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

from sqlalchemy import text

from tests.helpers_prd299 import drop_workspace

WRITE = ("mcp:connect", "agents:write")
READ = ("mcp:connect", "agents:read")
TABLES = ("tool_execution_logs", "approval_grants", "board_tasks", "skills", "agents", "sdk_api_keys")
HEARTBEAT = {"enabled": True, "interval_minutes": 60, "prompt": "Check the proofing room.", "auto_act": False,
             "notification_channel": "in_app"}
PERSONA = "Bake by the house recipe."
SESSION = {"runtime": "cli", "provider": "claude", "model": "sonnet"}


def add_agent(s: Any, ws: str, name: str, *, system: bool = False, agent_type: str = "custom",
              configuration: Optional[Dict[str, Any]] = None, required_role: Optional[str] = None,
              slug: Optional[str] = None) -> int:
    """An agent of ``ws``; its id."""
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, description, configuration, model_config, "
        "custom_persona_prompt, tags, is_system_agent, required_role, slug) VALUES (:n, :t, CAST(:w AS uuid), "
        "'active', :d, CAST(:c AS json), CAST(:m AS json), :p, CAST(:g AS json), :s, :r, :slug) RETURNING id"),
        {"n": name, "t": agent_type, "w": ws, "d": f"{name} of the kitchen", "c": json.dumps(configuration or {}),
         "m": json.dumps({"model_id": "openai/gpt-4o-mini", "provider": "openrouter", "temperature": 0.3}),
         "p": PERSONA, "g": json.dumps(["kitchen"]), "s": system, "r": required_role, "slug": slug}).scalar()


def seed(new_session: Any, ws: str, prefix: str = "") -> Dict[str, int]:
    """The kitchen's four agents, by role."""
    s = new_session()
    ids = {
        "baker": add_agent(s, ws, f"{prefix}Baker", configuration={"heartbeat": dict(HEARTBEAT)}),
        "auto": add_agent(s, ws, f"{prefix}Auto", system=True, agent_type="system", slug=f"auto-{ws}"),
        "admins": add_agent(s, ws, f"{prefix}Ledger", required_role="admin"),
        "writer": add_agent(s, ws, f"{prefix}Writer", configuration=dict(SESSION)),
    }
    s.commit()
    s.close()
    return ids


def add_skill(new_session: Any, ws: str, name: str, *, tools: Optional[list] = None, script: bool = False) -> int:
    """An active skill of ``ws``; with ``tools`` in its tools_schema, and a script file when ``script``."""
    s = new_session()
    skill = s.execute(text(
        "INSERT INTO skills (name, skill_type, workspace_id, is_active, description, prompt_template, tools_schema) "
        "VALUES (:n, 'cognitive', CAST(:w AS uuid), true, :n, :p, CAST(:t AS jsonb)) RETURNING id"),
        {"n": name, "w": ws, "p": f"How to {name}.", "t": json.dumps({"tools": tools}) if tools else None}).scalar()
    if script:
        s.execute(text("INSERT INTO skill_files (skill_id, file_path, file_type, load_level) "
                       "VALUES (:s, 'scripts/run.py', 'script', 3)"), {"s": skill})
    s.commit()
    s.close()
    return skill


def drop(new_session: Any, ws: str) -> None:
    """The workspace and every row the tests leave in it, children first."""
    s = new_session.sweep()
    s.execute(text("DELETE FROM agent_skills WHERE agent_id IN "
                   "(SELECT id FROM agents WHERE workspace_id = CAST(:w AS uuid))"), {"w": ws})
    s.execute(text("DELETE FROM skill_files WHERE skill_id IN "
                   "(SELECT id FROM skills WHERE workspace_id = CAST(:w AS uuid))"), {"w": ws})
    s.commit()
    s.close()
    drop_workspace(new_session, ws, TABLES)


def agent_row(new_session: Any, agent_id: int) -> Any:
    """The agent's row as the database holds it now; None when it is gone."""
    s = new_session()
    try:
        return s.execute(text(
            "SELECT id, name, description, status, team, reports_to_id, job_title, tags, configuration, model_config, "
            "custom_persona_prompt, created_by, created_by_user_id, workspace_id FROM agents WHERE id = :id"),
            {"id": agent_id}).first()
    finally:
        s.close()


def count(new_session: Any, sql: str, **values: Any) -> int:
    """The single number ``sql`` answers."""
    s = new_session()
    try:
        return int(s.execute(text(sql), values).scalar() or 0)
    finally:
        s.close()


__all__ = ["HEARTBEAT", "PERSONA", "READ", "SESSION", "TABLES", "WRITE", "add_agent", "add_skill", "agent_row",
           "count", "drop", "seed"]
