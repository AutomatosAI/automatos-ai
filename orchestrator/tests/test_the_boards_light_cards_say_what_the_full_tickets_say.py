"""``GET /api/v1/tasks?view=card``: the light answer the board's cards are drawn from.

It leaves the long texts out, and never reads them from the database, yet says everything else as the
full answer does, what is worked out from those texts included: why a ticket waits in Review, how often
it was sent back, the draft a failed redo keeps. Without ``view`` the answer is the full one.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import create_engine, event, text

from core.services.ticket_reasons import (
    APPROVAL_ACTION, ASKED, FILE_MISSING, FILE_MISSING_NOTE_PREFIX, NEVER_REPORTED_PREFIX, NOTHING_DONE,
    NOTHING_DONE_NOTE_PREFIX, RETRIES_USED_UP, SAYS_NOT_DONE, SAYS_NOT_DONE_NOTE_PREFIX,
)
from services.board_task_cards import CARD_DESCRIPTION_CHARS, CARD_VIEW, read_tickets
from services.ticket_redo import SENT_BACK

NOW = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc)
LEFT_OUT = {"raw_prompt", "review_feedback", "result"}
ANSWER = "The rota for October. " * 200 + "END OF THE ANSWER"
DESCRIPTION = "Write the rota for October. " * 50 + "END OF THE DESCRIPTION"
OLD_BRIEF = "The brief before it was agreed"
APPROVAL = {"type": "publish_blog", "post_id": "p1"}


def _run(result, why, days):
    return {"status": "review", "result": result, "why": why, "by": "user:1",
            "at": (NOW + timedelta(days=days)).isoformat()}


TICKETS = {
    "File missing": dict(status="review", result=f"{ANSWER}\n\n{FILE_MISSING_NOTE_PREFIX} rota.xlsx"),
    "Nothing done": dict(status="review", result=f"{ANSWER}\n\n{NOTHING_DONE_NOTE_PREFIX} only skipped calls"),
    "Says not done": dict(status="review", result=f"{ANSWER}\n\n{SAYS_NOT_DONE_NOTE_PREFIX} no access"),
    "Never reported": dict(status="review", result=ANSWER, review_feedback=f"{NEVER_REPORTED_PREFIX}: {ANSWER}"),
    "Asked": dict(status="review", result=ANSWER, review_mode="human"),
    "Blank answer": dict(status="review", result=" \n "),
    "Approval": dict(status="review", result=ANSWER, planning_data={"approval_action": APPROVAL, "goal": ANSWER}),
    "Failed redo": dict(status="failed", planning_data={
        "previous_runs": [_run("Draft 1", SENT_BACK, 1), _run("", "run again", 2)]}),
    "Failed with an answer": dict(status="failed", result=ANSWER, planning_data={
        "previous_runs": [_run(ANSWER, SENT_BACK, 1)]}),
    "Sent back": dict(status="assigned", planning_data={
        "previous_runs": [_run(ANSWER, SENT_BACK, 1), _run(ANSWER, SENT_BACK, 3), _run(ANSWER, SENT_BACK, 4)],
        "previous_briefs": [{"description": OLD_BRIEF, "by": "user:1", "at": (NOW + timedelta(days=2)).isoformat()}]}),
    "Playbook": dict(status="in_progress", source_type="recipe", source_id="run-1", planning_data={
        "recipe_id": 4, "execution_id": "run-1", "step_progress": {"current": 1, "total": 3}, "inputs": ANSWER}),
    "Odd history": dict(status="inbox", planning_data={"previous_runs": "none"}),
    "Plain": dict(status="done", result=ANSWER, runtime_ref={"runtime": "cli"}),
}


@pytest.fixture(scope="module")
def engine():
    from core.database.database import get_database_url

    try:
        eng = create_engine(get_database_url(), pool_pre_ping=True)
        with eng.connect() as c:
            c.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"the light-card tests need a reachable Postgres: {exc}")
    yield eng
    eng.dispose()


@pytest.fixture
def board(engine, new_session):
    from core.models.core import BoardTask

    ws, tickets = uuid.uuid4(), BoardTask.__table__
    s = new_session()
    s.execute(text("INSERT INTO workspaces (id, name) VALUES (:id, 'light-cards')"), {"id": str(ws)})
    agent = s.execute(text(
        "INSERT INTO agents (name, agent_type, workspace_id, status, public_id) "
        "VALUES ('Club Secretary', 'custom', :w, 'active', :p) RETURNING id"),
        {"w": str(ws), "p": str(uuid.uuid4())}).scalar()
    for title, fields in TICKETS.items():
        s.execute(tickets.insert().values(
            workspace_id=ws, title=title, description=DESCRIPTION, raw_prompt=ANSWER, assigned_agent_id=agent,
            **fields))
    s.commit()
    yield NS(ws=ws, agent=agent, db=new_session())
    s = new_session.sweep()
    for table, column in (("board_tasks", "workspace_id"), ("agents", "workspace_id"), ("workspaces", "id")):
        s.execute(text(f"DELETE FROM {table} WHERE {column} = CAST(:w AS uuid)"), {"w": str(ws)})  # noqa: S608
    s.commit()


def _listed(board, **over):
    """The list's tickets, by title."""
    from api.board_tasks import list_tasks

    params = dict(status=None, agent_id=None, priority=None, search=None, parent_task_id=None,
                  limit=100, offset=0, finished_limit=None, view=None)
    out = list_tasks(ctx=NS(workspace_id=board.ws), db=board.db, **{**params, **over})
    return {ticket["title"]: ticket for ticket in json.loads(out.body)["tasks"]}


@pytest.mark.parametrize("finished_limit", [None, 200])
def test_a_card_says_everything_else_as_the_full_ticket_does(board, finished_limit):
    full = _listed(board, finished_limit=finished_limit)
    cards = _listed(board, finished_limit=finished_limit, view=CARD_VIEW)

    assert set(cards) == set(full) == set(TICKETS)
    for title, card in cards.items():
        whole = full[title]
        assert set(card) == (set(whole) - LEFT_OUT) | {"has_result"}, title
        same = set(whole) - LEFT_OUT - {"description", "planning_data"}
        assert {key: card[key] for key in same} == {key: whole[key] for key in same}, title
        assert card["has_result"] is bool((whole["result"] or "").strip()), title
        assert card["description"] == DESCRIPTION[:CARD_DESCRIPTION_CHARS]


def test_what_is_worked_out_from_the_long_texts_is_on_the_card(board):
    cards = _listed(board, view=CARD_VIEW)

    assert {title: card["review_reason"] for title, card in cards.items() if card["status"] == "review"} == {
        "File missing": FILE_MISSING, "Nothing done": NOTHING_DONE, "Says not done": SAYS_NOT_DONE,
        "Never reported": RETRIES_USED_UP, "Asked": ASKED, "Blank answer": NOTHING_DONE, "Approval": APPROVAL_ACTION}
    assert cards["Failed redo"]["kept_draft"] == "Draft 1"
    assert cards["Failed with an answer"]["kept_draft"] is None
    assert cards["Sent back"]["times_sent_back"] == 2          # since the brief was agreed
    assert (cards["Plain"]["has_result"], cards["Blank answer"]["has_result"]) == (True, False)


def test_a_cards_planning_data_is_what_the_board_reads(board):
    cards = _listed(board, view=CARD_VIEW)

    assert cards["Playbook"]["planning_data"] == {
        "recipe_id": 4, "execution_id": "run-1", "step_progress": {"current": 1, "total": 3}}
    assert cards["Approval"]["planning_data"] == {"approval_action": APPROVAL}
    assert cards["Sent back"]["planning_data"] is None and cards["Plain"]["planning_data"] is None


def test_the_long_texts_never_leave_the_database(board):
    from core.models.core import BoardTask

    query = board.db.query(BoardTask).filter(BoardTask.workspace_id == board.ws)
    rows = read_tickets(query, view=CARD_VIEW, limit=100, offset=0, finished_limit=None)

    read = json.dumps([vars(row) for row in rows], default=str)
    assert len(rows) == len(TICKETS)
    for long_text in ("END OF THE ANSWER", "END OF THE DESCRIPTION", OLD_BRIEF):
        assert long_text not in read


def test_without_a_view_the_answer_is_the_full_one(board):
    plain = _listed(board)["Never reported"]

    assert (plain["raw_prompt"], plain["result"], plain["description"]) == (ANSWER, ANSWER, DESCRIPTION)
    assert plain["review_feedback"].startswith(NEVER_REPORTED_PREFIX) and "has_result" not in plain


def test_a_tickets_agent_is_read_without_its_long_columns(board, engine):
    statements = []

    def _note(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", _note)
    try:
        served = _listed(board)["Plain"]
    finally:
        event.remove(engine, "before_cursor_execute", _note)

    [of_agents] = [statement for statement in statements if "FROM agents" in statement]
    assert "semantic_embedding" not in of_agents and "configuration" not in of_agents
    assert served["agent"] == {"id": board.agent, "name": "Club Secretary", "agent_icon": None}
    assert served["agent_public_id"]
