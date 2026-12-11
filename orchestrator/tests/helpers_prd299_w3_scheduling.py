"""PRD-299 wave 3 (scheduling): the kitchen tests/test_prd299_w3_key_reads_scheduling.py reads over the route.

``agent_scheduled_tasks`` is raw DDL (alembic prd77 and the columns added after it) that the test schema's
``create_all`` never builds, and a real install always has. The route reads through sessions of its own, on
other connections, so a temporary table (``tests/helpers_prd289_rooms.SCHEDULED_TASKS``) is not one it can see:
``scheduled_tasks_table`` makes the table of the migrations' shape for the module when the database has none,
and ``drop_scheduled_tasks_table`` takes away only a table it made.

- ``seed``: one workspace's scheduled work of every kind the calendar lists: an agent's routine, a Playbook's
  timer, a Mission's deadline, a ticket's deadline, a social post and its scheduled tasks (a ticket a person set
  up, whose last run failed; an agent's chat; a person's follow-up; a room's task);
- ``more_tasks``: further tasks, for the page's bound;
- ``drop``: everything the tests leave, children first.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict

from sqlalchemy import text

from tests.helpers_prd299 import drop_workspace

PRIVATE = "£42k"
OWNER = "user_owner"
STORED_ERROR = f"psycopg.OperationalError: server at 10.0.0.7 refused {PRIVATE}"
WEEKLY = "0 9 * * 1"
TABLES = ("tool_execution_logs", "agent_scheduled_tasks", "social_posts", "board_tasks", "orchestration_runs",
          "workflow_recipes", "chats", "agents", "sdk_api_keys")
CRON = {"type": "cron", "cron_expression": "0 9 * * 1-5", "timezone": "Europe/Lisbon", "enabled": True}
HEARTBEAT = {"heartbeat": {"enabled": True, "interval_minutes": 60}}
SCHEDULED_TASKS_DDL = """
    CREATE TABLE agent_scheduled_tasks (
        id SERIAL PRIMARY KEY, workspace_id UUID NOT NULL, created_by_agent_id INTEGER,
        target_agent_id INTEGER, task_type VARCHAR(20) NOT NULL DEFAULT 'one_shot',
        description TEXT NOT NULL, schedule VARCHAR(100) NOT NULL, max_runs INTEGER,
        run_count INTEGER NOT NULL DEFAULT 0, status VARCHAR(20) NOT NULL DEFAULT 'active',
        last_run_at TIMESTAMPTZ, next_run_at TIMESTAMPTZ, last_error TEXT,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(), updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        created_by_user_id VARCHAR(255), deliver_as VARCHAR(20) NOT NULL DEFAULT 'chat', payload JSONB,
        origin_chat_id UUID, for_user_id INTEGER,
        CONSTRAINT ck_scheduled_task_deliver_as CHECK (deliver_as IN ('chat', 'board_task', 'follow_up')))
"""
TEARDOWN_LOCK_TIMEOUT = "5s"


def scheduled_tasks_table(engine: Any) -> bool:
    """Make ``agent_scheduled_tasks`` when the database has none; whether it was made here."""
    with engine.begin() as conn:
        if conn.execute(text("SELECT to_regclass('agent_scheduled_tasks')")).scalar() is not None:
            return False
        conn.execute(text(SCHEDULED_TASKS_DDL))
    return True


def drop_scheduled_tasks_table(engine: Any, made: bool) -> None:
    """Take away the table ``scheduled_tasks_table`` made; a table the database had stays."""
    if not made:
        return
    with engine.begin() as conn:
        conn.execute(text(f"SET LOCAL lock_timeout = '{TEARDOWN_LOCK_TIMEOUT}'"))
        conn.execute(text("DROP TABLE IF EXISTS agent_scheduled_tasks"))


def add_task(s: Any, ws: str, description: str, **fields: Any) -> int:
    """A weekly scheduled task of ``ws``; its id. ``fields``: deliver_as, payload, agent, last_error,
    created_by_user_id, origin_chat_id."""
    payload = fields.get("payload")
    return s.execute(text(
        "INSERT INTO agent_scheduled_tasks (workspace_id, created_by_agent_id, target_agent_id, task_type, "
        "description, schedule, status, deliver_as, payload, origin_chat_id, created_by_user_id, last_error) "
        "VALUES (CAST(:w AS uuid), :creator, :a, 'recurring', :d, :s, 'active', :deliver, CAST(:p AS jsonb), "
        "CAST(:o AS uuid), :u, :e) RETURNING id"),
        {"w": ws, "creator": fields.get("creator"), "a": fields.get("agent"), "d": description, "s": WEEKLY,
         "deliver": fields.get("deliver_as", "chat"), "p": json.dumps(payload) if payload is not None else None,
         "o": fields.get("origin_chat_id"), "u": fields.get("created_by_user_id"),
         "e": fields.get("last_error")}).scalar()


def _agent(s: Any, ws: str, name: str) -> int:
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration) VALUES (:n, 'custom', "
        "CAST(:w AS uuid), 'active', CAST(:c AS json)) RETURNING id"),
        {"n": name, "w": ws, "c": json.dumps(HEARTBEAT)}).scalar()


def _room(s: Any, ws: str) -> Dict[str, Any]:
    """A person and a room of ``ws`` they made, with no member: nobody reads its tasks on a turn with no
    person."""
    tag = uuid.uuid4().hex[:12]
    person = s.execute(text(
        "INSERT INTO users (username, email, name, is_active, clerk_user_id) VALUES (:u, :e, :n, true, :c) "
        "RETURNING id"), {"u": f"prd299-sched-{tag}", "e": f"prd299-sched-{tag}@example.invalid", "n": "Chef",
                          "c": f"user_prd299_sched_{tag}"}).scalar()
    room = str(uuid.uuid4())
    s.execute(text(
        "INSERT INTO chats (id, user_id, workspace_id, title, visibility, kind, room_kind) VALUES "
        "(CAST(:id AS uuid), :u, CAST(:w AS uuid), 'Kitchen room', 'private', 'room', 'channel')"),
        {"id": room, "u": person, "w": ws})
    return {"person": person, "room": room}


def _calendar(s: Any, ws: str, prefix: str, agent: int, now: datetime) -> Dict[str, Any]:
    """A Playbook's timer, a Mission's deadline, a ticket's deadline and a scheduled social post in ``ws``."""
    from core.models.core import WorkflowTemplate
    from core.models.orchestration import OrchestrationRun

    playbook = WorkflowTemplate(template_id=f"prd299-{uuid.uuid4().hex[:10]}", name=f"{prefix}Offer letters",
                                description="Drafts offers", workspace_id=uuid.UUID(ws),
                                template_definition={"steps": []}, tags=["hr"], created_by="prd299", steps=[],
                                schedule_config=CRON)
    mission = OrchestrationRun(workspace_id=uuid.UUID(ws), goal=f"{prefix}Hire the head chef", state="running",
                               created_by=OWNER, deadline=now + timedelta(days=3))
    s.add_all([playbook, mission])
    s.flush()
    ticket = s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, assigned_agent_id, workspace_seq, "
        "sla_deadline, created_by_type, created_by_id) VALUES (CAST(:w AS uuid), :t, 'in_progress', 'high', :a, 7, "
        ":due, 'api_key', 'sdk:test') RETURNING id"),
        {"w": ws, "t": f"{prefix}Offer letter", "a": agent, "due": now + timedelta(days=2)}).scalar()
    post = s.execute(text(
        "INSERT INTO social_posts (id, workspace_id, created_by, title, copy, variables, sources, media, "
        "content_hash, review_log, status, scheduled_for, timezone) VALUES (CAST(:id AS uuid), CAST(:w AS uuid), "
        "'prd299', :t, '{}', '{}', '{}', '{}', :h, '[]', 'scheduled', :at, 'Europe/Lisbon') RETURNING id"),
        {"id": str(uuid.uuid4()), "w": ws, "t": f"{prefix}Harvest Club opens", "h": "0" * 64,
         "at": now + timedelta(days=2)}).scalar()
    return {"playbook": playbook.id, "mission": str(mission.id), "ticket": ticket, "post": str(post)}


def seed(new_session: Any, ws: str, prefix: str = "") -> Dict[str, Any]:
    """``ws``'s scheduled work (see the module), with Socials on for it; the ids, by name."""
    s = new_session()
    s.execute(text("UPDATE workspaces SET settings = CAST(:s AS jsonb) WHERE id = CAST(:w AS uuid)"),
              {"s": json.dumps({"socials": {"enabled": True}}), "w": ws})
    agent = _agent(s, ws, f"{prefix}Recruiter")
    room = _room(s, ws)
    ids = {"agent": agent, "person": room["person"],
           **_calendar(s, ws, prefix, agent, datetime.now(timezone.utc))}
    ids["ticket_task"] = add_task(
        s, ws, f"{prefix}File the weekly offers", agent=agent, deliver_as="board_task", created_by_user_id=OWNER,
        last_error=STORED_ERROR, payload={"title": f"{prefix}Weekly offers", "priority": "high",
                                          "review_mode": "auto", "tags": ["hr"]})
    ids["chat_task"] = add_task(s, ws, f"{prefix}Check the proofing room", agent=agent, creator=agent)
    ids["follow_up"] = add_task(s, ws, f"{prefix}Ask the chef how the trial went", deliver_as="follow_up",
                                created_by_user_id=OWNER, payload={"for": OWNER})
    ids["rooms_task"] = add_task(s, ws, f"{prefix}Remind the room of the tasting", agent=agent,
                                 origin_chat_id=room["room"], payload={"origin_room": {"asker_id": room["person"]}})
    s.commit()
    s.close()
    return ids


def more_tasks(new_session: Any, ws: str, count: int) -> None:
    """``count`` more of ``ws``'s scheduled tasks."""
    s = new_session()
    for number in range(count):
        add_task(s, ws, f"Stock check {number}")
    s.commit()
    s.close()


def drop(new_session: Any, ws: str, person: int) -> None:
    """Everything the tests leave in ``ws``, children first, and the person its room was made by."""
    drop_workspace(new_session, ws, TABLES)
    s = new_session()
    s.execute(text("DELETE FROM users WHERE id = :id"), {"id": person})
    s.commit()
    s.close()


__all__ = ["OWNER", "PRIVATE", "STORED_ERROR", "TABLES", "drop", "drop_scheduled_tasks_table", "more_tasks",
           "scheduled_tasks_table", "seed"]
