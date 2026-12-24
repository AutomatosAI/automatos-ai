"""A server key reads why a Mission stopped as one fixed sentence; a person reads the stored text.

A Mission's card copies its run's stop detail into ``error_message`` and
``blocked_reason``: who cancelled it, the words a person wrote when they turned the
plan down, the budget the owner set. A step's card copies its step's failure detail
there too. The ticket list and one ticket, read with a server key, give one sentence
per kind of stop, chosen from the Mission's run state, on both kinds of card. The
ticket tools a key calls (``platform_list_tasks``, ``platform_get_task`` and
``platform_board_summary``) give it the same sentence; Auto's own turn reads the
stored text.

14 Dec 2026: the two ticket tools answer ``blocked_reason`` as well, on a card that has
one. A key assigned its ticket to an agent, the workspace's approval rule stopped it
(Blocked, "Awaiting human approval (grant #N)"), and neither tool said why: the key
could list only the approvals it had asked for itself, and this one was the board's.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import create_engine, text

from core.auth.server_key_gate import SDK_KEY_AUTH_TYPE
from services.cli_ticket_lane import NO_HOST_REASON
from services.mission_card_key_view import (
    CANCELLED,
    FAILED,
    NOT_STOPPED,
    PAUSED,
    PAUSED_AT_BUDGET,
    PLAN_NOT_APPROVED,
    STOPPED,
    WAITING_FOR_A_PERSON,
    stop_sentence,
)

NOW = datetime.now(timezone.utc)
CANCEL_TEXT = "Cancelled by user user_example"
REJECT_TEXT = "Plan rejected: the owner's own words"
BUDGET_TEXT = "Paused: spent $4.00 of the $5.00 budget"
FAILED_TEXT = "Step 2 failed: the owner's notes"
PLAIN_TEXT = "The rota could not be sent"
STEP_TEXT = "Step stalled: the supplier's reply quoted the owner's notes"
APPROVAL_TEXT = "Awaiting human approval (grant #7): every ticket an agent runs is approved first"


def test_the_sentence_comes_from_the_runs_state():
    assert stop_sentence(NS(state="failed", started_at=NOW, stop_reason="stalled")) == FAILED
    assert stop_sentence(NS(state="cancelled", started_at=NOW, stop_reason="human_cancelled")) == CANCELLED
    assert stop_sentence(NS(state="cancelled", started_at=None, stop_reason="human_cancelled")) == PLAN_NOT_APPROVED
    assert stop_sentence(NS(state="paused", started_at=NOW, stop_reason="budget_exhausted")) == PAUSED_AT_BUDGET
    assert stop_sentence(NS(state="paused", started_at=NOW, stop_reason="out_of_credit")) == PAUSED
    assert stop_sentence(None) == STOPPED and stop_sentence(NS(state="completed", started_at=NOW)) == STOPPED


def test_a_mission_that_goes_on_is_never_said_to_have_stopped():
    """A step's card can carry a text while its Mission runs (it waits for a host, say)."""
    for state in ("pending", "planning", "running", "replanning", "verifying"):
        assert stop_sentence(NS(state=state, started_at=NOW, stop_reason=None)) == NOT_STOPPED
    for state in ("awaiting_approval", "awaiting_human"):
        assert stop_sentence(NS(state=state, started_at=NOW, stop_reason=None)) == WAITING_FOR_A_PERSON


@pytest.fixture(scope="module")
def engine():
    from core.database.database import get_database_url

    try:
        eng = create_engine(get_database_url(), pool_pre_ping=True)
        with eng.connect() as c:
            c.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"the Mission card tests need a reachable Postgres: {exc}")
    yield eng
    eng.dispose()


def _run(s, ws, state, state_type, stop_reason, started_at):
    return str(s.execute(text(
        "INSERT INTO orchestration_runs (workspace_id, goal, created_by, state, state_type, stop_reason, started_at) "
        "VALUES (CAST(:w AS uuid), 'Menu', 'owner', :st, :sty, :sr, :at) RETURNING id"),
        {"w": ws, "st": state, "sty": state_type, "sr": stop_reason, "at": started_at}).scalar())


def _card(s, ws, title, status, *, run=None, error=None, blocked=None, source="orchestration"):
    return s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, source_type, orchestration_run_id, "
        "error_message, blocked_reason) "
        "VALUES (CAST(:w AS uuid), :t, :s, :src, CAST(:run AS uuid), :e, :b) RETURNING id"),
        {"w": ws, "t": title, "s": status, "src": source, "run": run, "e": error, "b": blocked}).scalar()


def _step_card(s, ws, run, title):
    """A failed step of *run* and its blocked card, carrying the step's failure text."""
    step = s.execute(text(
        "INSERT INTO orchestration_tasks (run_id, title, sequence_number, state, state_type) "
        "VALUES (CAST(:run AS uuid), :t, 1, 'failed', 'terminal') RETURNING id"), {"run": run, "t": title}).scalar()
    return s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, source_type, orchestration_task_id, "
        "error_message, blocked_reason) "
        "VALUES (CAST(:w AS uuid), :t, 'blocked', 'orchestration_task', CAST(:step AS uuid), :e, :e) RETURNING id"),
        {"w": ws, "t": title, "step": str(step), "e": STEP_TEXT}).scalar()


def _queued_step_card(s, ws, run, title):
    """A step of *run*, which is still running, and its card as the CLI lane leaves it with no host online."""
    step = s.execute(text(
        "INSERT INTO orchestration_tasks (run_id, title, sequence_number, state, state_type) "
        "VALUES (CAST(:run AS uuid), :t, 1, 'assigned', 'active') RETURNING id"), {"run": run, "t": title}).scalar()
    return s.execute(text(
        "INSERT INTO board_tasks (workspace_id, title, status, source_type, orchestration_task_id, blocked_reason) "
        "VALUES (CAST(:w AS uuid), :t, 'assigned', 'orchestration_task', CAST(:step AS uuid), :b) RETURNING id"),
        {"w": ws, "t": title, "step": str(step), "b": NO_HOST_REASON}).scalar()


@pytest.fixture
def cafe(engine, new_session):
    """A café's Mission cards, one per kind of stop, and one plain ticket that failed."""
    ws = str(uuid.uuid4())
    s = new_session()
    s.execute(text("INSERT INTO workspaces (id, name) VALUES (CAST(:id AS uuid), 'mission-card-key-view')"),
              {"id": ws})
    cancelled = _run(s, ws, "cancelled", "terminal", "human_cancelled", NOW)
    rejected = _run(s, ws, "cancelled", "terminal", "human_cancelled", None)
    paused = _run(s, ws, "paused", "blocked", "budget_exhausted", NOW)
    failed = _run(s, ws, "failed", "terminal", "dependency_failed", NOW)
    running = _run(s, ws, "running", "active", None, NOW)
    ids = {
        "cancelled": _card(s, ws, "Cancelled menu", "cancelled", run=cancelled, error=CANCEL_TEXT),
        "rejected": _card(s, ws, "Rejected menu", "cancelled", run=rejected, error=REJECT_TEXT),
        "paused": _card(s, ws, "Paused menu", "blocked", run=paused, blocked=BUDGET_TEXT),
        "failed": _card(s, ws, "Failed menu", "failed", run=failed, error=FAILED_TEXT),
        "plain": _card(s, ws, "Rota", "failed", error=PLAIN_TEXT, source="user"),
        "waiting": _card(s, ws, "Reply to the supplier", "blocked", blocked=APPROVAL_TEXT, source="user"),
        "step": _step_card(s, ws, failed, "Order the bread"),
        "queued": _queued_step_card(s, ws, running, "Print the menu"),
    }
    s.commit()
    yield NS(ws=uuid.UUID(ws), ids=ids)
    s = new_session.sweep()
    for table in ("board_tasks", "orchestration_runs"):
        s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:w AS uuid)"), {"w": ws})
    s.execute(text("DELETE FROM workspaces WHERE id = CAST(:w AS uuid)"), {"w": ws})
    s.commit()


def _key(cafe):
    return NS(workspace_id=cafe.ws, auth_type=SDK_KEY_AUTH_TYPE)


def _listed(cafe, new_session, ctx):
    from api.board_tasks import list_tasks

    out = list_tasks(ctx=ctx, db=new_session(), status=None, agent_id=None, priority=None, search=None,
                     parent_task_id=None, limit=100, offset=0, finished_limit=None)
    return {t["id"]: (t["error_message"], t["blocked_reason"]) for t in json.loads(out.body)["tasks"]}


def test_a_key_lists_mission_cards_with_one_sentence_per_kind_of_stop(cafe, new_session):
    seen = _listed(cafe, new_session, _key(cafe))

    assert seen[cafe.ids["cancelled"]] == (CANCELLED, None)
    assert seen[cafe.ids["rejected"]] == (PLAN_NOT_APPROVED, None)
    assert seen[cafe.ids["paused"]] == (None, PAUSED_AT_BUDGET)
    assert seen[cafe.ids["failed"]] == (FAILED, None)
    assert seen[cafe.ids["plain"]] == (PLAIN_TEXT, None)  # a ticket no Mission made keeps its text


def test_a_person_lists_the_mission_cards_stored_text(cafe, new_session):
    seen = _listed(cafe, new_session, NS(workspace_id=cafe.ws))

    assert seen[cafe.ids["cancelled"]] == (CANCEL_TEXT, None)
    assert seen[cafe.ids["rejected"]] == (REJECT_TEXT, None)
    assert seen[cafe.ids["paused"]] == (None, BUDGET_TEXT)


def test_a_key_reading_one_mission_card_gets_the_sentence(cafe, new_session):
    from api.board_tasks import get_task

    detail = get_task(task_id=cafe.ids["rejected"], ctx=_key(cafe), db=new_session())

    assert detail["error_message"] == PLAN_NOT_APPROVED
    assert detail["title"] == "Rejected menu"  # other fields stay


def test_a_key_lists_a_step_card_with_its_missions_sentence(cafe, new_session):
    seen = _listed(cafe, new_session, _key(cafe))

    assert seen[cafe.ids["step"]] == (FAILED, FAILED)  # before: the step's own failure text


def test_a_person_lists_a_step_cards_stored_text(cafe, new_session):
    seen = _listed(cafe, new_session, NS(workspace_id=cafe.ws))

    assert seen[cafe.ids["step"]] == (STEP_TEXT, STEP_TEXT)
    assert seen[cafe.ids["queued"]] == (None, NO_HOST_REASON)


def test_a_key_is_not_told_a_running_mission_stopped(cafe, new_session):
    """Before: "The Mission stopped.", for a step that only waits for a host while its Mission runs."""
    seen = _listed(cafe, new_session, _key(cafe))

    assert seen[cafe.ids["queued"]] == (None, NOT_STOPPED)


def test_a_key_reading_one_step_card_gets_the_sentence(cafe, new_session):
    from api.board_tasks import get_task

    detail = get_task(task_id=cafe.ids["step"], ctx=_key(cafe), db=new_session())

    assert (detail["error_message"], detail["blocked_reason"]) == (FAILED, FAILED)
    assert detail["title"] == "Order the bread"


# ── the ticket tools a key calls ─────────────────────────────────────────────

@contextmanager
def _a_keys_turn():
    from core.security.surface import SERVER_KEY, turn_surface

    with turn_surface(SERVER_KEY, ("mcp:connect", "tasks:read"), key="sdk:example"):
        yield


def _tool(cafe, new_session, handler, params):
    s = new_session()
    try:
        return asyncio.run(handler(s, cafe.ws, params))
    finally:
        s.close()


def _tool_rows(cafe, new_session):
    from modules.tools.discovery.board_task_list import list_board_tasks

    return {t["id"]: t for t in _tool(cafe, new_session, list_board_tasks, {"limit": 100})["tasks"]}


def _tool_lists(cafe, new_session):
    return {card: row["error_message"] for card, row in _tool_rows(cafe, new_session).items()}


def _tool_reads_card(cafe, new_session, which):
    from modules.tools.discovery.handlers_board_tasks import get_board_task
    from services.ticket_numbers import TicketId

    return _tool(cafe, new_session, get_board_task, {"task_id": TicketId(cafe.ids[which])})["task"]


def _tool_reads(cafe, new_session, which):
    return _tool_reads_card(cafe, new_session, which)["error_message"]


def _tool_sums_up(cafe, new_session):
    from modules.tools.discovery.handlers_analytics import board_summary

    return {t["id"]: t["error"] for t in _tool(cafe, new_session, board_summary, {})["failed_tasks"]}


def test_a_keys_ticket_tools_give_the_sentence_the_routes_give(cafe, new_session):
    with _a_keys_turn():
        listed = _tool_lists(cafe, new_session)
        one, step = _tool_reads(cafe, new_session, "rejected"), _tool_reads(cafe, new_session, "step")
        summed = _tool_sums_up(cafe, new_session)

    assert listed[cafe.ids["cancelled"]] == CANCELLED and listed[cafe.ids["rejected"]] == PLAN_NOT_APPROVED
    assert listed[cafe.ids["failed"]] == FAILED and listed[cafe.ids["step"]] == FAILED
    assert listed[cafe.ids["paused"]] is None  # no error text stored, so none is answered
    assert listed[cafe.ids["plain"]] == PLAIN_TEXT  # a ticket no Mission made keeps its text
    assert (one, step) == (PLAN_NOT_APPROVED, FAILED)
    assert summed == {cafe.ids["failed"]: FAILED, cafe.ids["plain"]: PLAIN_TEXT}  # a step is its Mission's to count


def test_autos_own_turn_reads_the_stored_text_through_the_ticket_tools(cafe, new_session):
    listed = _tool_lists(cafe, new_session)

    assert listed[cafe.ids["cancelled"]] == CANCEL_TEXT and listed[cafe.ids["step"]] == STEP_TEXT
    assert _tool_reads(cafe, new_session, "rejected") == REJECT_TEXT
    assert _tool_sums_up(cafe, new_session)[cafe.ids["failed"]] == FAILED_TEXT


WAITING = ("waiting", "paused", "step", "queued")


def _why_each_waits(cafe, new_session):
    """What the list and the one-ticket read each give as ``blocked_reason``, by card."""
    rows = _tool_rows(cafe, new_session)
    return {which: (rows[cafe.ids[which]]["blocked_reason"],
                    _tool_reads_card(cafe, new_session, which)["blocked_reason"]) for which in WAITING}


def test_a_keys_ticket_tools_say_why_a_ticket_waits(cafe, new_session):
    """Before: neither tool answered ``blocked_reason`` at all, so a key saw Blocked and no reason."""
    with _a_keys_turn():
        why = _why_each_waits(cafe, new_session)
        rows, rejected = _tool_rows(cafe, new_session), _tool_reads_card(cafe, new_session, "rejected")

    assert why["waiting"] == (APPROVAL_TEXT, APPROVAL_TEXT)  # a ticket no Mission made: the stored reason
    # a Mission's card and its step's card: the run's sentence, as the REST routes give a key
    assert why["paused"] == (PAUSED_AT_BUDGET, PAUSED_AT_BUDGET) and why["step"] == (FAILED, FAILED)
    assert why["queued"] == (NOT_STOPPED, NOT_STOPPED)  # its Mission runs on: never "The Mission stopped."
    # a card that waits for nothing carries no reason, and its error reads as it did
    assert "blocked_reason" not in rows[cafe.ids["plain"]] and "blocked_reason" not in rejected
    assert rows[cafe.ids["waiting"]]["error_message"] is None and rejected["error_message"] == PLAN_NOT_APPROVED


def test_autos_own_turn_reads_the_stored_reason_through_the_ticket_tools(cafe, new_session):
    why = _why_each_waits(cafe, new_session)

    assert why["waiting"] == (APPROVAL_TEXT, APPROVAL_TEXT)
    assert why["paused"] == (BUDGET_TEXT, BUDGET_TEXT) and why["step"] == (STEP_TEXT, STEP_TEXT)
    assert why["queued"] == (NO_HOST_REASON, NO_HOST_REASON)
    assert "blocked_reason" not in _tool_rows(cafe, new_session)[cafe.ids["plain"]]
