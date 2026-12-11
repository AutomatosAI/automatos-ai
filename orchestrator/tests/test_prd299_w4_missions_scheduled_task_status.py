"""PRD-299 wave 4 (missions-a): platform_update_scheduled_task_status pauses or resumes a scheduled task.

Through POST /api/v1/mcp, with real keys holding scheduling:write:

- a pause runs on the call and the task stops firing (its scheduler job removed);
- a resume waits for a person: one approval, nothing changed, nothing registered, and the card names the task by
  its description, its schedule and its agent's id;
- a person's follow-up, a room's task, another workspace's task and an id that names none answer as a task that is
  not there, and nobody is asked;
- 'cancelled' is refused, naming platform_cancel_scheduled_task; a pause of a paused task and a resume of an active
  one are refused; a key at its cap of active tasks does not resume one it made;
- a key holding scheduling:read alone is refused.

The handler entered on a key's turn, as the granted run enters it, resumes the task and registers its timer with
no key's mark, and holds the rule again. Off a key's turn (Auto, an agent) the handler pauses and resumes, refuses
'cancelled', and answers a room's task as not found; it holds the state rule too, so a task a person cancelled is
never turned back on, and a pause of a paused task changes nothing.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from modules.tools.discovery.scheduled_task_status_key_writes import (
    NOT_ACTIVE_NOW,
    NOT_PAUSED_NOW,
    TOO_MANY_TO_RESUME,
    USE_CANCEL,
)
from modules.tools.discovery.scheduling_key_writes import ACTIVE_TIMERS_PER_KEY
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis
from tests.helpers_prd299_w3_scheduling import _room, add_task, drop_scheduled_tasks_table, scheduled_tasks_table

WRITER = ("mcp:connect", "scheduling:read", "scheduling:write")
STATUS_SET = "platform_update_scheduled_task_status"
TABLES = ("approval_grants", "tool_execution_logs", "agent_scheduled_tasks", "chats", "agents", "sdk_api_keys")
GRANTS = "SELECT count(*) FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
REASON = "SELECT reason FROM approval_grants WHERE workspace_id = CAST(:w AS uuid)"
STATUS = "SELECT status FROM agent_scheduled_tasks WHERE id = :id"
WEEKLY = "0 9 * * 1"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    made = scheduled_tasks_table(eng)
    yield eng
    drop_scheduled_tasks_table(eng, made)
    eng.dispose()


def _agent(s, ws, name):
    return s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, configuration) VALUES (:n, 'custom', "
        "CAST(:w AS uuid), 'active', CAST('{}' AS json)) RETURNING id"), {"n": name, "w": ws}).scalar()


def _paused(s, task_id):
    s.execute(text("UPDATE agent_scheduled_tasks SET status = 'paused' WHERE id = :id"), {"id": task_id})
    return task_id


def _seed(new_session, ws, prefix=""):
    s = new_session()
    agent = _agent(s, ws, f"{prefix}Recruiter")
    room = _room(s, ws)
    ids = {"agent": agent, "person": room["person"],
           "live": add_task(s, ws, f"{prefix}Check the proofing room", agent=agent, creator=agent),
           "paused": _paused(s, add_task(s, ws, f"{prefix}File the weekly offers", agent=agent,
                                         deliver_as="board_task", created_by_user_id="user_owner")),
           "follow_up": add_task(s, ws, f"{prefix}Ask the chef", deliver_as="follow_up", created_by_user_id="user_owner"),
           "rooms_task": _paused(s, add_task(s, ws, f"{prefix}Remind the room", agent=agent,
                                             origin_chat_id=room["room"],
                                             payload={"origin_room": {"asker_id": room["person"]}}))}
    s.commit()
    s.close()
    return ids


class _Scheduler:
    """The scheduler, standing in: each timer registered, with the turn it was registered on, and each job
    removed."""

    def __init__(self):
        self.registered, self.removed = [], []
        self.apscheduler = self

    def remove_job(self, job_id):
        self.removed.append(job_id)

    def __call__(self, task_id, task_type, schedule, target_agent_id):
        from core.security.surface import keyed_turn, server_key_turn

        self.registered.append((task_id, server_key_turn(), keyed_turn()))


@pytest.fixture
def desk(new_session, monkeypatch):
    from services.scheduled_task_service import ScheduledTaskService

    monkeypatch.setattr("modules.tools.execution.tool_grants._notify_approval_pending", lambda grant, ws: None)
    no_redis(monkeypatch)
    scheduler = _Scheduler()
    monkeypatch.setattr(ScheduledTaskService, "_register_with_scheduler", scheduler)
    monkeypatch.setattr("services.scheduler.get_unified_scheduler", lambda: scheduler)
    ws, other = make_workspace(new_session, "prd299-w4-status"), make_workspace(new_session, "prd299-w4-status-o")
    ids, elsewhere = _seed(new_session, ws), _seed(new_session, other, "Elsewhere ")
    key = mint_server_key(new_session, ws, WRITER)
    yield SimpleNamespace(ws=ws, other=other, ids=ids, elsewhere=elsewhere, key=key["key"],
                          principal=f"sdk:{key['id']}", client=route_client(monkeypatch), new_session=new_session,
                          scheduler=scheduler)
    for workspace, seeded in ((ws, ids), (other, elsewhere)):
        drop_workspace(new_session, workspace, TABLES)
        s = new_session()
        s.execute(text("DELETE FROM users WHERE id = :id"), {"id": seeded["person"]})
        s.commit()
        s.close()


def _one(desk, sql, **binds):
    s = desk.new_session()
    try:
        return s.execute(text(sql), {"w": desk.ws, **binds}).scalar()
    finally:
        s.close()


def _status(desk, task_id):
    return _one(desk, STATUS, id=task_id)


def _run(desk, params):
    return call_tool(desk.client, desk.key, STATUS_SET, params)


def _refused(desk, params):
    """The sentence a refused call reads; nobody was asked."""
    reply = _run(desk, params)
    assert reply["isError"] is True, tool_text(reply)
    assert _one(desk, GRANTS) == 0
    return tool_text(reply)


def _waits(desk, params):
    reply = _run(desk, params)
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["waiting_on_a_person"], answer["status"], answer["action"]) == (True, "pending", STATUS_SET)
    assert _one(desk, GRANTS) == 1
    return answer


def _on_the_keys_turn(desk, params, workspace=None):
    from core.security.surface import SERVER_KEY, turn_surface
    from modules.tools.discovery.handlers_scheduled_task_status import update_scheduled_task_status

    s = desk.new_session()
    try:
        with turn_surface(SERVER_KEY, WRITER, key=desk.principal):
            return asyncio.run(update_scheduled_task_status(s, UUID(workspace or desk.ws), params))
    finally:
        s.close()


def _off_a_keys_turn(desk, params):
    from modules.tools.discovery.handlers_scheduled_task_status import update_scheduled_task_status

    s = desk.new_session()
    try:
        return asyncio.run(update_scheduled_task_status(s, UUID(desk.ws), params))
    finally:
        s.close()


def test_a_keys_pause_runs_on_the_call_and_the_task_stops_firing(desk):
    live = desk.ids["live"]
    reply = _run(desk, {"task_id": live, "status": "paused"})
    assert reply["isError"] is False, tool_text(reply)
    answer = tool_json(reply)
    assert (answer["task_id"], answer["status"]) == (live, "paused")
    assert _status(desk, live) == "paused" and _one(desk, GRANTS) == 0
    assert desk.scheduler.removed == [f"scheduled_task_{live}"]


def test_a_keys_resume_waits_for_a_person_and_changes_nothing(desk):
    paused = desk.ids["paused"]
    _waits(desk, {"task_id": paused, "status": "active"})
    assert _status(desk, paused) == "paused" and desk.scheduler.registered == []
    reason = _one(desk, REASON)
    assert "File the weekly offers" in reason
    assert f"schedule {WEEKLY}, run by agent {desk.ids['agent']}" in reason


def test_granted_the_resume_runs_once_as_the_workspaces_own_timer(desk):
    paused = desk.ids["paused"]
    out = _on_the_keys_turn(desk, {"task_id": paused, "status": "active"})
    assert out == {"success": True, "task_id": paused, "status": "active"}
    assert _status(desk, paused) == "active"
    assert desk.scheduler.registered == [(paused, False, False)]
    again = _on_the_keys_turn(desk, {"task_id": paused, "status": "active"})
    assert again == {"success": False, "error": NOT_PAUSED_NOW.format(task_id=paused, status="active")}
    assert len(desk.scheduler.registered) == 1


@pytest.mark.parametrize("which", ["follow_up", "rooms_task", "elsewhere", "none"])
@pytest.mark.parametrize("status", ["active", "paused"])
def test_a_task_the_key_may_not_change_is_not_found_and_nobody_is_asked(desk, which, status):
    task_id = {"follow_up": desk.ids["follow_up"], "rooms_task": desk.ids["rooms_task"],
               "elsewhere": desk.elsewhere["paused"], "none": 2_000_000_000}[which]
    assert _refused(desk, {"task_id": task_id, "status": status}) == f"Task {task_id} not found"
    assert _status(desk, desk.elsewhere["paused"]) == "paused"
    assert _status(desk, desk.ids["rooms_task"]) == "paused"


def test_granted_another_workspaces_task_is_still_not_found(desk):
    theirs = desk.elsewhere["paused"]
    out = _on_the_keys_turn(desk, {"task_id": theirs, "status": "active"})
    assert out == {"success": False, "error": f"Task {theirs} not found"}
    assert _status(desk, theirs) == "paused" and desk.scheduler.registered == []


def test_cancelled_is_refused_naming_the_cancel_action(desk):
    said = _refused(desk, {"task_id": desk.ids["live"], "status": "cancelled"})
    assert said == USE_CANCEL and "platform_cancel_scheduled_task" in said
    assert _status(desk, desk.ids["live"]) == "active"


def test_a_pause_of_a_paused_task_and_a_resume_of_an_active_one_are_refused(desk):
    paused, live = desk.ids["paused"], desk.ids["live"]
    assert _refused(desk, {"task_id": paused, "status": "paused"}) == NOT_ACTIVE_NOW.format(task_id=paused,
                                                                                          status="paused")
    assert _refused(desk, {"task_id": live, "status": "active"}) == NOT_PAUSED_NOW.format(task_id=live,
                                                                                        status="active")


def test_a_key_at_its_cap_does_not_resume_a_task_it_made(desk):
    s = desk.new_session()
    for number in range(ACTIVE_TIMERS_PER_KEY):
        add_task(s, desk.ws, f"Stock check {number}", deliver_as="board_task", created_by_user_id=desk.principal)
    its_own = _paused(s, add_task(s, desk.ws, "Count the cellar", deliver_as="board_task",
                                  created_by_user_id=desk.principal))
    s.commit()
    s.close()
    said = _refused(desk, {"task_id": its_own, "status": "active"})
    assert said == TOO_MANY_TO_RESUME.format(most=ACTIVE_TIMERS_PER_KEY, count=ACTIVE_TIMERS_PER_KEY)
    _waits(desk, {"task_id": desk.ids["paused"], "status": "active"})  # a person's task is not counted


def test_a_key_holding_scheduling_read_alone_is_refused(desk):
    key = mint_server_key(desk.new_session, desk.ws, ("mcp:connect", "scheduling:read"))["key"]
    reply = call_tool(desk.client, key, "run_action",
                      {"action": STATUS_SET, "params": {"task_id": desk.ids["live"], "status": "paused"}})
    assert (reply["isError"], tool_text(reply)) == (True, SERVER_KEY_REFUSAL)
    assert _status(desk, desk.ids["live"]) == "active"


def test_off_a_keys_turn_the_handler_pauses_resumes_and_keeps_a_rooms_task(desk):
    live, rooms = desk.ids["live"], desk.ids["rooms_task"]
    assert _off_a_keys_turn(desk, {"task_id": live, "status": "paused"})["success"] is True
    assert _off_a_keys_turn(desk, {"task_id": live, "status": "active"})["success"] is True
    assert _status(desk, live) == "active" and desk.scheduler.registered == [(live, False, False)]
    assert _off_a_keys_turn(desk, {"task_id": live, "status": "cancelled"}) == {"success": False,
                                                                               "error": USE_CANCEL}
    assert _off_a_keys_turn(desk, {"task_id": rooms, "status": "active"}) == {"success": False,
                                                                             "error": f"Task {rooms} not found"}
    assert _status(desk, live) == "active" and _status(desk, rooms) == "paused"


def test_off_a_keys_turn_a_cancelled_task_is_not_turned_back_on(desk):
    s = desk.new_session()
    cancelled = add_task(s, desk.ws, "Count the old stock", agent=desk.ids["agent"], deliver_as="board_task",
                         created_by_user_id="user_owner")
    s.execute(text("UPDATE agent_scheduled_tasks SET status = 'cancelled' WHERE id = :id"), {"id": cancelled})
    s.commit()
    s.close()
    out = _off_a_keys_turn(desk, {"task_id": cancelled, "status": "active"})
    assert out == {"success": False, "error": NOT_PAUSED_NOW.format(task_id=cancelled, status="cancelled")}
    assert _status(desk, cancelled) == "cancelled" and desk.scheduler.registered == []
    paused = desk.ids["paused"]
    out = _off_a_keys_turn(desk, {"task_id": paused, "status": "paused"})
    assert out == {"success": False, "error": NOT_ACTIVE_NOW.format(task_id=paused, status="paused")}
    assert desk.scheduler.removed == []
    out = _off_a_keys_turn(desk, {"task_id": desk.ids["follow_up"], "status": "paused"})
    assert out == {"success": False, "error": f"Task {desk.ids['follow_up']} not found"}


def test_on_a_persons_chat_a_resume_is_owner_only_and_its_card_says_the_change(desk):
    from modules.tools.discovery import owner_only
    from modules.tools.discovery.card_question import READERS

    paused = desk.ids["paused"]
    assert owner_only.is_owner_only(STATUS_SET, {"task_id": paused, "status": "active"})
    assert not owner_only.is_owner_only(STATUS_SET, {"task_id": paused, "status": "paused"})
    assert owner_only.VERBS[STATUS_SET] == "resume a scheduled task"
    s = desk.new_session()
    try:
        lines = READERS[STATUS_SET](s, UUID(desk.ws), STATUS_SET, {"task_id": paused, "status": "active"})
    finally:
        s.close()
    assert lines == [f"- schedule: {WEEKLY}", f"- run by agent: {desk.ids['agent']}", "- status: paused → active"]


def test_a_resume_waits_and_a_pause_does_not(desk):
    from modules.tools.discovery.scheduled_task_status_key_writes import key_waits

    assert key_waits(None, desk.ws, STATUS_SET, {"status": "active"}) is True
    assert key_waits(None, desk.ws, STATUS_SET, {"status": "paused"}) is False
    assert key_waits(None, desk.ws, STATUS_SET, {}) is True
