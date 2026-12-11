"""PRD-299 wave 3 (scheduling): a server key holding scheduling:write schedules and cancels its workspace's tasks.

Both wait for a person on every call of a key's. Through POST /api/v1/mcp, with real keys:

- a schedule the key's rule passes answers ``waiting_on_a_person`` and makes one approval and no scheduled task;
- a schedule the rule refuses is answered with the rule's sentence and makes no approval: a chat (or no word on where
  it delivers), an agent named by name alone, another workspace's agent, a switched-off agent, a timer that fires
  more often than a key's Playbook timer may, and an eleventh active task of the key's;
- a cancel waits for a person when it names a live task of the key's workspace that the key reads; another
  workspace's task, a cancelled one, a person's follow-up and an id that names none answer in the handler's words for
  a task that is not there, and nobody is asked;
- a key without scheduling:write is refused both.

The handler itself, entered on a server key's turn as the granted run enters it (``turn_surface``):

- makes the task as the key's: ``created_by_user_id`` holds ``sdk:<key id>``, no agent made it, it files a ticket for
  the agent the call named by id, and the scheduler's timer is registered with no mark;
- answers without the agent's name for a key without agents:read, and with it for a key holding it;
- holds the rule again on the run after the yes; cancels a live task, and leaves another workspace's as it was.

When it fires, a key's task files its ticket as the key's, with no operator's consent. Off a key's turn the handler is
as it was.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.scheduling_key_writes import (
    ACTIVE_TIMERS_PER_KEY,
    MISSING,
    NAME_IT_BY_ID,
    NOT_ACTIVE,
    TICKETS_ONLY,
    TOO_MANY,
)
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis
from tests.helpers_prd299_w3_scheduling import drop_scheduled_tasks_table, scheduled_tasks_table

WRITER = ("mcp:connect", "scheduling:read", "scheduling:write")
NAMING = WRITER + ("agents:read",)
SCHEDULE, CANCEL = "platform_schedule_task", "platform_cancel_scheduled_task"
TABLES = ("approval_grants", "tool_execution_logs", "agent_scheduled_tasks", "agents", "sdk_api_keys")
WEEKLY = "0 9 * * 1"
OFTEN = "*/5 * * * *"
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
TASKS = "SELECT count(*) FROM agent_scheduled_tasks WHERE workspace_id = CAST(:w AS uuid)"
ROW = ("SELECT created_by_user_id, created_by_agent_id, target_agent_id, deliver_as, payload, status, schedule "
       "FROM agent_scheduled_tasks WHERE id = :id")


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    made = scheduled_tasks_table(eng)
    yield eng
    drop_scheduled_tasks_table(eng, made)
    eng.dispose()


def _agent(s, ws, name, status="active"):
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration) VALUES (:n, 'custom', "
        "CAST(:w AS uuid), :st, CAST('{}' AS json)) RETURNING id"), {"n": name, "w": ws, "st": status}).scalar()


def _task(s, ws, **fields):
    return s.execute(text(
        "INSERT INTO agent_scheduled_tasks (workspace_id, created_by_agent_id, target_agent_id, task_type, "
        "description, schedule, status, deliver_as, created_by_user_id) VALUES (CAST(:w AS uuid), :c, :a, "
        "'recurring', :d, :s, :st, :deliver, :u) RETURNING id"),
        {"w": ws, "c": fields.get("creator"), "a": fields.get("agent"), "d": fields.get("description", "Stock check"),
         "s": WEEKLY, "st": fields.get("status", "active"), "deliver": fields.get("deliver_as", "chat"),
         "u": fields.get("user")}).scalar()


def _seed(new_session, ws, prefix=""):
    s = new_session()
    ids = {"agent": _agent(s, ws, f"{prefix}Recruiter"), "dormant": _agent(s, ws, f"{prefix}Dormant", "inactive")}
    ids["live"] = _task(s, ws, creator=ids["agent"], agent=ids["agent"])
    ids["cancelled"] = _task(s, ws, creator=ids["agent"], agent=ids["agent"], status="cancelled")
    ids["follow_up"] = _task(s, ws, deliver_as="follow_up", user="user_owner")
    s.commit()
    s.close()
    return ids


class _Registered:
    """The scheduler's registration, standing in: the turn each task's timer was registered on."""

    def __init__(self):
        self.seen = []

    def __call__(self, task_id, task_type, schedule, target_agent_id):
        from core.security.surface import keyed_turn, server_key_turn

        self.seen.append((task_id, server_key_turn(), keyed_turn()))


@pytest.fixture
def desk(new_session, monkeypatch):
    from services.scheduled_task_service import ScheduledTaskService

    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    registered = _Registered()
    monkeypatch.setattr(ScheduledTaskService, "_register_with_scheduler", registered)
    ws, other = make_workspace(new_session, "prd299-sched-writes"), make_workspace(new_session, "prd299-sched-other")
    ids, elsewhere = _seed(new_session, ws), _seed(new_session, other, "Elsewhere ")
    key = mint_server_key(new_session, ws, WRITER)
    yield SimpleNamespace(ws=ws, other=other, ids=ids, elsewhere=elsewhere, key=key["key"],
                          principal=f"sdk:{key['id']}", client=route_client(monkeypatch), new_session=new_session,
                          registered=registered)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _count(desk, sql, ws=None):
    s = desk.new_session()
    try:
        return s.execute(text(sql), {"w": ws or desk.ws}).scalar()
    finally:
        s.close()


def _row(desk, task_id):
    s = desk.new_session()
    try:
        return s.execute(text(ROW), {"id": task_id}).fetchone()
    finally:
        s.close()


def _ticket(desk, **over):
    return {"task_type": "recurring", "description": "File the weekly offers", "schedule": WEEKLY,
            "deliver_as": "board_task", "agent_id": desk.ids["agent"], "title": "Weekly offers", **over}


def _run(desk, action, params, key=None):
    return call_tool(desk.client, key or desk.key, "run_action", {"action": action, "params": params})


def _refused(desk, action, params):
    """The sentence a refused call reads; nobody was asked and nothing was scheduled."""
    tasks = _count(desk, TASKS)
    reply = _run(desk, action, params)
    assert reply["isError"] is True, tool_text(reply)
    assert _count(desk, GRANTS) == 0 and _count(desk, TASKS) == tasks
    return tool_text(reply)


def _waits(desk, action, params):
    tasks = _count(desk, TASKS)
    reply = _run(desk, action, params)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", action)
    assert _count(desk, GRANTS) == 1 and _count(desk, TASKS) == tasks
    return answer


def _on_the_keys_turn(desk, handler, params, scopes=WRITER):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery import handlers_scheduling

    s = desk.new_session()
    try:
        with turn_surface(SERVER_KEY, scopes, key=desk.principal):
            return asyncio.run(getattr(handlers_scheduling, handler)(s, UUID(desk.ws), params))
    finally:
        s.close()


def test_a_keys_schedule_waits_for_a_person_and_schedules_nothing(desk):
    _waits(desk, SCHEDULE, _ticket(desk))
    assert desk.registered.seen == []


@pytest.mark.parametrize(("over", "said"), [
    ({"deliver_as": "chat"}, TICKETS_ONLY),
    ({"deliver_as": None}, TICKETS_ONLY),
    ({"agent_id": None, "target_agent_name": "Recruiter"}, NAME_IT_BY_ID),
], ids=["a-chat", "no-word-on-delivery", "agent-by-name-alone"])
def test_a_schedule_the_rule_refuses_is_answered_and_nobody_is_asked(desk, over, said):
    params = {k: v for k, v in _ticket(desk, **over).items() if v is not None}
    assert _refused(desk, SCHEDULE, params) == said


def test_a_timer_more_often_than_a_keys_playbook_timer_is_refused_and_nobody_is_asked(desk):
    from modules.tools.discovery import playbook_key_fields as fields

    said = _refused(desk, SCHEDULE, _ticket(desk, schedule=OFTEN))
    assert said == fields.TIMER_TOO_OFTEN.format(minutes=fields.KEY_TIMER_MIN_INTERVAL_MINUTES, cron=OFTEN)


def test_another_workspaces_agent_and_a_switched_off_one_are_refused_and_nobody_is_asked(desk):
    from modules.tools.discovery.agent_refs import NOT_HERE

    theirs = desk.elsewhere["agent"]
    assert _refused(desk, SCHEDULE, _ticket(desk, agent_id=theirs)) == NOT_HERE.format(id=theirs)
    dormant = desk.ids["dormant"]
    said = _refused(desk, SCHEDULE, _ticket(desk, agent_id=dormant))
    assert said == NOT_ACTIVE.format(id=dormant) and "Dormant" not in said


def test_a_key_has_at_most_its_cap_of_active_tasks(desk):
    s = desk.new_session()
    for _ in range(ACTIVE_TIMERS_PER_KEY):
        _task(s, desk.ws, agent=desk.ids["agent"], deliver_as="board_task", user=desk.principal)
    _task(s, desk.other, deliver_as="board_task", user=desk.principal)  # another workspace's row is not counted here
    s.commit()
    s.close()
    said = _refused(desk, SCHEDULE, _ticket(desk))
    assert said == TOO_MANY.format(most=ACTIVE_TIMERS_PER_KEY, count=ACTIVE_TIMERS_PER_KEY)
    s = desk.new_session()
    s.execute(text("UPDATE agent_scheduled_tasks SET status = 'cancelled' WHERE workspace_id = CAST(:w AS uuid) "
                   "AND created_by_user_id = :k AND id = (SELECT max(id) FROM agent_scheduled_tasks "
                   "WHERE workspace_id = CAST(:w AS uuid) AND created_by_user_id = :k)"),
              {"w": desk.ws, "k": desk.principal})
    s.commit()
    s.close()
    _waits(desk, SCHEDULE, _ticket(desk))


def test_granted_the_schedule_is_made_by_the_key_and_registered_with_no_mark(desk):
    out = _on_the_keys_turn(desk, "schedule_task", _ticket(desk, target_agent_name="Someone else"))
    assert out["success"] is True, out
    row = _row(desk, out["task_id"])
    assert (row.created_by_user_id, row.created_by_agent_id, row.target_agent_id) == (
        desk.principal, None, desk.ids["agent"])
    assert (row.deliver_as, row.status, row.schedule, row.payload["title"]) == (
        "board_task", "active", WEEKLY, "Weekly offers")
    assert desk.registered.seen == [(out["task_id"], False, False)]


def test_a_keys_answer_names_the_agent_only_for_a_key_that_reads_agents(desk):
    plain = _on_the_keys_turn(desk, "schedule_task", _ticket(desk))
    assert "target_agent" not in plain and plain["target_agent_id"] == desk.ids["agent"]
    assert "Recruiter" not in json.dumps(plain)
    named = _on_the_keys_turn(desk, "schedule_task", _ticket(desk), scopes=NAMING)
    assert (named["target_agent"], named["target_agent_id"]) == ("Recruiter", desk.ids["agent"])


def test_granted_the_rule_holds_again_and_nothing_is_scheduled(desk):
    tasks = _count(desk, TASKS)
    assert _on_the_keys_turn(desk, "schedule_task", _ticket(desk, deliver_as="chat")) == {
        "success": False, "error": TICKETS_ONLY}
    assert _on_the_keys_turn(desk, "schedule_task", _ticket(desk, agent_id=desk.elsewhere["agent"]))["success"] is False
    assert _on_the_keys_turn(desk, "schedule_task", _ticket(desk, schedule=None))["error"] == MISSING
    assert _count(desk, TASKS) == tasks and desk.registered.seen == []


def test_a_keys_cancel_of_a_live_task_waits_for_a_person_and_cancels_nothing(desk):
    _waits(desk, CANCEL, {"task_id": desk.ids["live"]})
    assert _row(desk, desk.ids["live"]).status == "active"


@pytest.mark.parametrize("which", ["cancelled", "follow_up", "elsewhere", "none"])
def test_a_cancel_of_a_task_the_key_may_not_cancel_is_not_found_and_nobody_is_asked(desk, which):
    task_id = {"cancelled": desk.ids["cancelled"], "follow_up": desk.ids["follow_up"],
               "elsewhere": desk.elsewhere["live"], "none": 2_000_000_000}[which]
    assert _refused(desk, CANCEL, {"task_id": task_id}) == f"Task {task_id} not found"
    assert _row(desk, desk.elsewhere["live"]).status == "active"


def test_granted_the_cancel_cancels_the_live_task_and_never_another_workspaces(desk):
    assert _on_the_keys_turn(desk, "cancel_scheduled_task", {"task_id": desk.ids["live"]})["success"] is True
    assert _row(desk, desk.ids["live"]).status == "cancelled"
    theirs = desk.elsewhere["live"]
    out = _on_the_keys_turn(desk, "cancel_scheduled_task", {"task_id": theirs})
    assert out == {"success": False, "error": f"Task {theirs} not found"}
    assert _row(desk, theirs).status == "active"


def test_a_key_without_scheduling_write_is_refused_both(desk):
    key = mint_server_key(desk.new_session, desk.ws, ("mcp:connect", "scheduling:read"))["key"]
    for action, params in ((SCHEDULE, _ticket(desk)), (CANCEL, {"task_id": desk.ids["live"]})):
        reply = _run(desk, action, params, key=key)
        assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL), action
    assert _count(desk, GRANTS) == 0 and _row(desk, desk.ids["live"]).status == "active"


def test_off_a_keys_turn_the_handler_is_as_it_was(desk):
    from modules.tools.discovery import handlers_scheduling

    s = desk.new_session()
    try:
        out = asyncio.run(handlers_scheduling.schedule_task(s, UUID(desk.ws), _ticket(desk)))
    finally:
        s.close()
    assert out == {"success": False, "error": "Could not determine calling agent"}


class _FilingDB:
    """A session for filing one ticket, standing in: it records what is added and gives the ticket an id."""

    def __init__(self):
        self.added = []

    def add(self, obj):
        self.added.append(obj)

    def flush(self):
        for obj in self.added:
            obj.id = getattr(obj, "id", None) or 701

    def commit(self):
        pass

    def refresh(self, obj):
        pass


def test_when_it_fires_a_keys_task_files_the_keys_ticket_with_no_operators_consent(monkeypatch):
    import services.board_consent as consent
    import services.board_dispatcher as dispatcher
    import services.board_events as events
    from core.auth.server_key_gate import API_KEY_FILER
    from services.scheduled_task_service import ScheduledTaskService

    consented = []
    monkeypatch.setattr(consent, "consent_for_created_ticket", lambda db, **kw: consented.append(kw) or "created")
    monkeypatch.setattr(events, "notify_board_event", lambda db, **kw: None)
    monkeypatch.setattr(dispatcher, "notify_task_available", lambda db, **kw: None)
    task = SimpleNamespace(id=9, workspace_id=UUID(int=299), description="File the weekly offers",
                           payload={"title": "Weekly offers"}, target_agent_id=3, created_by_user_id="sdk:abc",
                           created_by_agent_id=None, origin_chat_id=None, deliver_as="board_task")
    db = _FilingDB()
    ScheduledTaskService._file_board_task(db, task, 9)
    ticket = db.added[0]
    assert (ticket.created_by_type, ticket.created_by_id, ticket.status) == (API_KEY_FILER, "sdk:abc", "assigned")
    assert consented == []
