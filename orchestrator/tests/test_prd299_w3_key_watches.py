"""PRD-299 wave 3 (watches): a server key reads, sets and cancels its workspace's Watches over MCP.

``modules/tools/discovery/watch_key_view.py`` holds what a key reads of a Watch, ``watch_key_writes.py`` what a
key's Watch may be. Through POST /api/v1/mcp with real keys, real handlers and the real database:

- a key reads a Watch's title, criteria and event summaries only when it also reads the work watched, and a
  card's number only with tasks:read; nobody is named as a Watch's maker, only whether this key set it;
- stored failure text reads as one fixed sentence: an escalation's reason and a judge's error never reach a key;
- a key's Watch runs on the call, only reports, has no action budget and names no allowed actions (each asked
  for is refused by name), watches only work the key reads, is recorded as the key's, and posts into no
  person's chat; at most ``LIVE_WATCHES_PER_KEY`` of a key's Watches are live at once; the decision step takes
  no action on it (its report-only policy and its action budget of 0);
- a key cancels only a Watch it set; another workspace's Watch answers as one not found;
- a key without the scope is refused, and off a key's turn the handler runs as before.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from core.security.server_key_scopes import SERVER_KEY_REFUSAL
from tests.helpers_prd299 import call_tool, drop_workspace, make_workspace, mint_server_key, route_client, tool_json, tool_text
from tests.helpers_prd299_w2_playbooks import no_redis

FULL = ("mcp:connect", "watches:read", "watches:write", "tasks:read", "missions:read")
WATCHES_ONLY = ("mcp:connect", "watches:read", "watches:write")
READS_ONLY = ("mcp:connect", "watches:read", "tasks:read")
TABLES = ("tool_execution_logs", "watches", "board_tasks", "sdk_api_keys")
CARD = "#0042"
TICKET_TITLE = f"Bake the loaves for {CARD}"
TICKET_TEXT = f"Every loaf on {CARD} is baked by noon."
A_PERSON = "user_person_prd299_w3"
TICKETS = 7
CREATE, CANCEL = "platform_create_watch", "platform_cancel_watch"


@pytest.fixture(scope="module")
def engine():  # conftest's new_session binds to it
    from sqlalchemy import create_engine

    from core.database.database import get_database_url

    eng = create_engine(get_database_url(), pool_pre_ping=True)
    yield eng
    eng.dispose()


def _ticket(s, ws):
    return s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, priority, description) "
        "VALUES (CAST(:w AS uuid), :t, 'assigned', 'low', :d) RETURNING id"),
        {"w": ws, "t": TICKET_TITLE, "d": TICKET_TEXT}).scalar()


def _persons_watch(s, ws, ticket_id):
    from services.watch_service import WatchService

    watch = WatchService.create_watch(
        s, workspace_id=ws, watch_type="board_task", target_type="board_task", target_id=str(ticket_id),
        title=f"Watch: {TICKET_TITLE}", created_by=A_PERSON, success_criteria=TICKET_TEXT)
    return str(watch.id)


def _seed(new_session, ws, other):
    s = new_session()
    try:
        tickets = [_ticket(s, ws) for _ in range(TICKETS)]
        theirs = _ticket(s, other)
        found = NS(tickets=tickets, their_ticket=theirs, persons=_persons_watch(s, ws, tickets[0]),
                   their_watch=_persons_watch(s, other, theirs))
        s.commit()
    finally:
        s.close()
    return found


@pytest.fixture
def yard(new_session, monkeypatch):
    no_redis(monkeypatch)
    ws, other = make_workspace(new_session, "prd299-watches"), make_workspace(new_session, "prd299-watches-b")
    seeded = _seed(new_session, ws, other)
    full, narrow = mint_server_key(new_session, ws, FULL), mint_server_key(new_session, ws, WATCHES_ONLY)
    yield NS(ws=ws, other=other, seeded=seeded, full=full["key"], principal=f"sdk:{full['id']}",
             narrow=narrow["key"], client=route_client(monkeypatch), new_session=new_session)
    drop_workspace(new_session, ws, TABLES)
    drop_workspace(new_session, other, TABLES)


def _run(yard, key, action, params):
    return call_tool(yard.client, key, "run_action", {"action": action, "params": params})


def _ok(yard, key, action, params):
    reply = _run(yard, key, action, params)
    assert reply["isError"] is False, tool_text(reply)
    return tool_json(reply)


def _said(yard, key, action, params):
    reply = _run(yard, key, action, params)
    assert reply["isError"] is True, tool_text(reply)
    return tool_text(reply)


def _row(yard, watch_id):
    s = yard.new_session()
    try:
        return s.execute(text(
            "SELECT created_by, owner_agent_id, origin_chat_id, policy, allowed_actions, action_budget, status "
            "FROM watches WHERE id = CAST(:i AS uuid)"), {"i": watch_id}).first()
    finally:
        s.close()


def _watches(yard):
    s = yard.new_session()
    try:
        return s.execute(text("SELECT count(*) FROM watches WHERE workspace_id = CAST(:w AS uuid)"),
                         {"w": yard.ws}).scalar()
    finally:
        s.close()


def _on(yard, number):
    return {"target_type": "board_task", "target_id": str(yard.seeded.tickets[number])}


def test_a_key_that_reads_the_ticket_reads_the_watchs_words_and_card_numbers(yard):
    listed = _ok(yard, yard.full, "platform_list_watches", {})
    assert listed["total"] == 1
    row = listed["watches"][0]
    assert (row["id"], row["title"], row["success_criteria"]) == (yard.seeded.persons, f"Watch: {TICKET_TITLE}",
                                                                 TICKET_TEXT)
    assert row["set_by_this_key"] is False
    assert "created_by" not in row and "owner_agent_id" not in row and A_PERSON not in json.dumps(listed)


def test_a_key_that_does_not_read_the_ticket_reads_no_words_of_it(yard):
    from modules.tools.discovery.watch_key_view import NEUTRAL_TITLE

    for answer in (_ok(yard, yard.narrow, "platform_list_watches", {})["watches"][0],
                   _ok(yard, yard.narrow, "platform_get_watch", {"watch_id": yard.seeded.persons})["watch"]):
        assert answer["title"] == NEUTRAL_TITLE.format(noun="a ticket")
        assert answer["success_criteria"] is None and answer["final_verdict"] is None
        assert CARD not in json.dumps(answer) and TICKET_TITLE not in json.dumps(answer)


def test_a_watchs_events_and_lineage_are_read_only_with_the_tickets_scope(yard):
    full = _ok(yard, yard.full, "platform_get_watch", {"watch_id": yard.seeded.persons})
    assert full["recent_events"][0]["summary"].startswith("Watch created on board_task")
    assert full["watch"]["lineage"][0]["reason"] == "created"
    narrow = _ok(yard, yard.narrow, "platform_get_watch", {"watch_id": yard.seeded.persons})
    assert [event["summary"] for event in narrow["recent_events"]] == [None]
    assert narrow["watch"]["lineage"][0]["reason"] is None


ERROR_WORDS = "connection refused by db-7.internal:5432"


def _escalated_with_an_error(yard, monkeypatch):
    """The person's Watch escalated by the platform's own escalation step, its reason holding an error's words."""
    import services.chat_messenger as chat_messenger
    from core.database.database import SessionLocal
    from core.models.watches import Watch
    from core.services.notification_dispatcher import NotificationDispatcher
    from services.watch_actions import escalate_watch_now

    async def _bell(self, **kwargs):
        return None

    monkeypatch.setattr(NotificationDispatcher, "dispatch", _bell)
    monkeypatch.setattr(chat_messenger, "deliver_background_message", lambda db, **kwargs: None)
    db = SessionLocal()
    try:
        watch = db.get(Watch, uuid.UUID(yard.seeded.persons))
        asyncio.run(escalate_watch_now(db, watch, reason=f"re-run failed: {ERROR_WORDS}"))
        db.commit()
    finally:
        db.close()


def test_an_escalation_reads_to_a_key_as_one_fixed_sentence_never_the_errors_words(yard, monkeypatch):
    from modules.tools.discovery.watch_key_view import EVENT_SENTENCES

    _escalated_with_an_error(yard, monkeypatch)
    answer = _ok(yard, yard.full, "platform_get_watch", {"watch_id": yard.seeded.persons})
    assert ERROR_WORDS not in json.dumps(answer)
    summaries = {event["event_type"]: event["summary"] for event in answer["recent_events"]}
    assert summaries["status_change"] == EVENT_SENTENCES["status_change"]
    assert summaries["created"].startswith("Watch created on board_task")
    assert ERROR_WORDS not in json.dumps(_ok(yard, yard.full, "platform_list_watches", {}))


def test_a_watchs_verdict_reads_to_a_key_as_one_fixed_sentence(yard):
    from modules.tools.discovery.watch_key_view import VERDICTS

    s = yard.new_session()
    try:
        s.execute(text("UPDATE watches SET status = 'failed', final_verdict = :v WHERE id = CAST(:i AS uuid)"),
                  {"v": f"Judge failed after 2 attempts: {ERROR_WORDS}", "i": yard.seeded.persons})
        s.commit()
    finally:
        s.close()
    answer = _ok(yard, yard.full, "platform_get_watch", {"watch_id": yard.seeded.persons})
    assert answer["watch"]["final_verdict"] == VERDICTS["failed"] and ERROR_WORDS not in json.dumps(answer)


def test_another_workspaces_watch_is_never_listed_or_read(yard):
    listed = _ok(yard, yard.full, "platform_list_watches", {})
    assert yard.seeded.their_watch not in json.dumps(listed)
    said = _said(yard, yard.full, "platform_get_watch", {"watch_id": yard.seeded.their_watch})
    assert said == f"Watch {yard.seeded.their_watch} not found"


def test_a_keys_watch_runs_on_the_call_only_reports_and_is_recorded_as_the_keys(yard):
    made = _ok(yard, yard.full, CREATE, {**_on(yard, 1), "_created_by": A_PERSON})
    assert made["watch"]["set_by_this_key"] is True and made["watch"]["policy"] == "run_and_report"
    row = _row(yard, made["watch"]["id"])
    assert (row.created_by, row.owner_agent_id, row.origin_chat_id) == (yard.principal, None, None)
    assert (row.allowed_actions, row.action_budget, row.policy) == ([], 0, "run_and_report")
    listed = _ok(yard, yard.full, "platform_list_watches", {})["watches"]
    assert {w["id"]: w["set_by_this_key"] for w in listed} == {made["watch"]["id"]: True,
                                                               yard.seeded.persons: False}


def test_a_policy_that_acts_and_an_action_budget_are_refused_by_name(yard):
    from modules.tools.discovery.watch_key_writes import ACTION_BUDGET_REFUSED, POLICY_REFUSED

    assert _said(yard, yard.full, CREATE, {**_on(yard, 1), "policy": "score_and_improve"}) == POLICY_REFUSED
    assert _said(yard, yard.full, CREATE, {**_on(yard, 1), "action_budget": 3}) == ACTION_BUDGET_REFUSED
    assert _watches(yard) == 1
    persistent = _ok(yard, yard.full, CREATE, {**_on(yard, 1), "policy": "persistent"})
    assert _row(yard, persistent["watch"]["id"]).policy == "persistent"


def test_allowed_actions_on_a_keys_watch_are_refused_by_name_by_the_rule():
    """The action's schema does not take allowed_actions, so the executor turns it away before any rule; the
    key's rule names it too, from the call alone."""
    from modules.tools.discovery.watch_key_writes import ALLOWED_ACTIONS_REFUSED, shape_refusal

    refusal = shape_refusal({**{"target_type": "board_task", "target_id": "1"}, "allowed_actions": ["rerun"]})
    assert refusal == {"success": False, "error": ALLOWED_ACTIONS_REFUSED, "refused_field": "allowed_actions"}


def _decided_on(watch_id, monkeypatch):
    """The decision step run on the Watch as its target failed: what it decided, and the actions it took."""
    import services.watch_actions as watch_actions
    import services.watch_notifications as watch_notifications
    from core.database.database import SessionLocal
    from core.models.watches import Watch
    from services.watch_decider import WatchDecider

    acted = []

    async def _act(db, watch, action, **kwargs):
        acted.append(action)

    async def _told(db, watch, **kwargs):
        return None

    async def _unscored(self, db, watch):
        return None

    monkeypatch.setattr(watch_actions, "run_board_task_action", _act)
    monkeypatch.setattr(watch_notifications, "notify_watch_verdict", _told)
    monkeypatch.setattr(WatchDecider, "_score", _unscored)
    db = SessionLocal()
    try:
        watch = db.get(Watch, uuid.UUID(watch_id))
        decided = asyncio.run(WatchDecider().decide_terminal(db, watch, "failed", None))
        db.rollback()
    finally:
        db.close()
    return decided, acted


def test_the_decision_step_takes_no_action_on_a_keys_watch(yard, monkeypatch):
    """Its report-only policy acts on nothing and its action budget is 0."""
    from services.rooms.watches import REPORT_ONLY
    from services.watch_decider import DECIDED_FAILED, WatchDecider

    for policy in REPORT_ONLY:
        flags = WatchDecider.policy_flags(policy)
        assert (flags["acts_on_low_score"], flags["acts_on_failure"]) == (False, False)
    made = _ok(yard, yard.full, CREATE, _on(yard, 1))["watch"]["id"]
    row = _row(yard, made)
    assert (row.action_budget, row.policy) == (0, "run_and_report")
    assert _decided_on(made, monkeypatch) == (DECIDED_FAILED, [])


def test_a_key_watches_only_work_it_reads_in_its_own_workspace(yard):
    from modules.tools.discovery.watch_key_writes import TARGET_NOT_READ

    said = _said(yard, yard.narrow, CREATE, _on(yard, 1))
    assert said == TARGET_NOT_READ.format(scope="tasks:read", noun="a ticket")
    theirs = str(yard.seeded.their_ticket)
    said = _said(yard, yard.full, CREATE, {"target_type": "board_task", "target_id": theirs})
    assert said == f"No board_task '{theirs}' found in this workspace"
    assert _watches(yard) == 1


def test_work_another_watch_follows_is_refused_and_that_watch_is_not_shown(yard):
    from modules.tools.discovery.watch_key_writes import ALREADY_WATCHED

    said = _said(yard, yard.full, CREATE, _on(yard, 0))
    assert said == ALREADY_WATCHED and yard.seeded.persons not in said
    first = _ok(yard, yard.full, CREATE, _on(yard, 1))
    again = _ok(yard, yard.full, CREATE, _on(yard, 1))
    assert (again["existing"], again["watch"]["id"]) == (True, first["watch"]["id"])


def test_a_key_keeps_at_most_its_cap_of_live_watches(yard):
    from modules.tools.discovery.watch_key_writes import KEY_FULL, LIVE_WATCHES_PER_KEY

    made = [_ok(yard, yard.full, CREATE, _on(yard, n))["watch"]["id"] for n in range(1, LIVE_WATCHES_PER_KEY + 1)]
    assert _said(yard, yard.full, CREATE, _on(yard, LIVE_WATCHES_PER_KEY + 1)) == KEY_FULL
    _ok(yard, yard.full, CANCEL, {"watch_id": made[0]})
    assert _ok(yard, yard.full, CREATE, _on(yard, LIVE_WATCHES_PER_KEY + 1))["watch"]["set_by_this_key"] is True


def test_a_key_cancels_only_a_watch_it_set(new_session, yard):
    from modules.tools.discovery.watch_key_writes import NOT_THE_KEYS

    mine = _ok(yard, yard.full, CREATE, _on(yard, 1))["watch"]["id"]
    another_key = mint_server_key(new_session, yard.ws, FULL)["key"]
    assert _said(yard, another_key, CANCEL, {"watch_id": mine}) == NOT_THE_KEYS
    assert _said(yard, yard.full, CANCEL, {"watch_id": yard.seeded.persons}) == NOT_THE_KEYS
    assert _row(yard, yard.seeded.persons).status == "watching"
    their = _said(yard, yard.full, CANCEL, {"watch_id": yard.seeded.their_watch})
    assert their.startswith(f"Watch {yard.seeded.their_watch} not found")
    assert _row(yard, yard.seeded.their_watch).status == "watching"
    cancelled = _ok(yard, yard.full, CANCEL, {"watch_id": mine})
    assert cancelled["watch"]["status"] == "cancelled" and _row(yard, mine).status == "cancelled"


def test_a_key_without_watches_write_is_refused(new_session, yard):
    reader = mint_server_key(new_session, yard.ws, READS_ONLY)["key"]
    assert _said(yard, reader, CREATE, _on(yard, 1)) == SERVER_KEY_REFUSAL
    assert _said(yard, reader, CANCEL, {"watch_id": yard.seeded.persons}) == SERVER_KEY_REFUSAL
    assert _watches(yard) == 1 and _row(yard, yard.seeded.persons).status == "watching"


def test_a_keys_watch_posts_into_no_persons_chat(yard, monkeypatch):
    import services.chat_messenger as chat_messenger
    from core.database.database import SessionLocal
    from core.models.watches import Watch
    from core.services.notification_dispatcher import NotificationDispatcher
    from services.watch_notifications import dispatch_watch_notification

    bells, posts, real_post = [], [], chat_messenger.post_background_message

    async def _bell(self, **kwargs):
        bells.append(kwargs)

    monkeypatch.setattr(NotificationDispatcher, "dispatch", _bell)
    monkeypatch.setattr(chat_messenger, "post_background_message",
                        lambda db, **kwargs: posts.append(real_post(db, **kwargs)))
    made = _ok(yard, yard.full, CREATE, _on(yard, 1))["watch"]["id"]
    db = SessionLocal()
    try:
        watch = db.get(Watch, uuid.UUID(made))
        assert asyncio.run(dispatch_watch_notification(db, watch, event_type="watch_verdict", title="Done",
                                                       message="The watched work passed.")) is True
        db.rollback()
    finally:
        db.close()
    assert [bell["user_id"] for bell in bells] == [None] and posts == [None]


def test_off_a_keys_turn_the_handler_sets_a_watch_as_before(yard):
    from core.database.database import SessionLocal
    from modules.tools.discovery.handlers_watches import create_watch

    db = SessionLocal()
    try:
        made = asyncio.run(create_watch(db, uuid.UUID(yard.ws), {**_on(yard, 1), "_created_by": A_PERSON,
                                                                 "policy": "score_and_improve", "action_budget": 3}))
        db.commit()
    finally:
        db.close()
    assert made["success"] is True and "set_by_this_key" not in made["watch"]
    row = _row(yard, made["watch"]["id"])
    assert (row.created_by, row.policy, row.action_budget) == (A_PERSON, "score_and_improve", 3)
