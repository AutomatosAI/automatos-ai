"""PRD-316 Wave 1 (D4): nobody approves alone a medium or high-risk change they asked for, also when an agent asked
for it later, on their behalf, with nobody in its conversation.

The person is read from the rows that already record it: the ticket, its Mission, its Playbook run, its schedule, or
the approval that let it run. Work that came from outside (a server key's ticket) was asked for by nobody here.
"""
# ruff: noqa: F811 -- the fixtures are imported, then named as arguments
from __future__ import annotations

import uuid

import pytest

from modules.tools.discovery.change_work import PROPOSE_CHANGE, WORK_PARAM, with_its_work
from modules.tools.discovery.record_tool_agent import agent_of_the_call, with_calling_agent
from services.changes.behind import MISSION, PLAYBOOK_RUN, SCHEDULE, TICKET, behind_ticket, behind_work
from services.changes.signing import ASKED_FOR_IT
from tests.helpers_prd316 import board, db_session, template  # noqa: F401

AGENT = 7


def _ticket(board, **columns):
    from core.models.core import BoardTask

    row = {"workspace_id": board.ws, "title": "Errors", "status": "inbox", "created_by_type": "agent",
           "created_by_id": str(AGENT), **columns}
    return board._add(BoardTask(**row))


def _mission(board, made_for: str):
    from core.models.orchestration import OrchestrationRun

    return board._add(OrchestrationRun(id=uuid.uuid4(), workspace_id=board.ws, goal="Fix it", created_by=made_for)).id


def _playbook_run(board, started_by: str, maker=None) -> str:
    from core.models.core import RecipeExecution, WorkflowTemplate

    tag = uuid.uuid4().hex[:8]
    playbook = board._add(WorkflowTemplate(workspace_id=board.ws, name=f"Fix {tag}", template_id=f"t-{tag}", steps=[],
                                           description="d", template_definition={}, created_by="t", created_by_user_id=maker))
    run = RecipeExecution(execution_id=f"exec-{tag}", recipe_id=playbook.id, workspace_id=board.ws, triggered_by=started_by)
    return board._add(run).execution_id


def _let_run(board, ticket, actor: str) -> None:
    from services.board_consent import WHY_ASKED_IN_CHAT, record_operator_consent

    said = record_operator_consent(board.db, workspace_id=board.ws, task_id=ticket.id, agent_id=None, actor=actor,
                                   why=WHY_ASKED_IN_CHAT)
    assert said == "created"


# ── who a ticket goes back to ─────────────────────────────────────────────────


def test_a_ticket_goes_back_to_the_person_who_filed_it_by_whichever_id_it_keeps(board):
    for kept in (board.owner.clerk_id, board.owner.email, str(board.owner.pk)):
        assert behind_ticket(board.db, _ticket(board, created_by_type="user", created_by_id=kept)) == board.owner.pk


def test_a_ticket_auto_filed_goes_back_to_whoever_asked_for_it_in_chat(board):
    ticket = _ticket(board)
    assert behind_ticket(board.db, ticket) is None
    _let_run(board, ticket, f"user:{board.owner.clerk_id}")
    assert behind_ticket(board.db, ticket) == board.owner.pk


def test_a_ticket_goes_back_through_its_parents_and_a_circle_of_them_ends(board):
    top = _ticket(board, created_by_type="user", created_by_id=board.owner.clerk_id)
    middle = _ticket(board, parent_task_id=top.id)
    assert behind_ticket(board.db, _ticket(board, parent_task_id=middle.id)) == board.owner.pk
    alone = _ticket(board)
    alone.parent_task_id = alone.id
    board.db.commit()
    assert behind_ticket(board.db, alone) is None


def test_a_missions_tickets_go_back_to_the_person_it_was_made_for(board):
    card = _ticket(board, created_by_type="system", created_by_id="coordinator",
                   orchestration_run_id=_mission(board, board.owner.clerk_id))
    step = _ticket(board, created_by_type="system", created_by_id="coordinator", parent_task_id=card.id)
    assert [behind_ticket(board.db, row) for row in (card, step)] == [board.owner.pk, board.owner.pk]


def test_a_bare_number_on_a_mission_is_an_agents_id_and_no_person(board):
    assert behind_work(board.db, board.ws, {MISSION: str(_mission(board, str(board.owner.pk)))}) is None


@pytest.mark.parametrize("started, who", [("presser", "owner"), ("cron_scheduler", "editor"), ("webhook", None)])
def test_a_playbook_run_goes_back_to_who_pressed_run_or_to_its_maker_on_a_schedule(board, started, who):
    started_by = board.owner.email if started == "presser" else started
    run = _playbook_run(board, started_by, maker=board.editor.pk)
    expected = getattr(board, who).pk if who else None
    card = _ticket(board, created_by_type="recipe", created_by_id=None, source_type="recipe", source_id=run)
    assert [behind_work(board.db, board.ws, {PLAYBOOK_RUN: run}), behind_ticket(board.db, card)] == [expected, expected]


@pytest.mark.parametrize("set_by, who", [("owner", "owner"), ("sdk:1", None)])
def test_a_schedule_goes_back_to_the_person_who_set_it(board, test_engine, set_by, who):
    from tests.helpers_prd299_w3_scheduling import add_task, drop_scheduled_tasks_table, scheduled_tasks_table

    made = scheduled_tasks_table(test_engine)
    try:
        person = getattr(board, set_by, None)
        set_by = str(person.pk) if person else set_by
        task_id = add_task(board.db, str(board.ws), "Check the errors", created_by_user_id=set_by)
        expected = getattr(board, who).pk if who else None
        assert behind_work(board.db, board.ws, {SCHEDULE: str(task_id)}) == expected
    finally:
        board.db.rollback()
        drop_scheduled_tasks_table(test_engine, made)


def test_a_ticket_from_outside_was_asked_for_by_nobody_here_whoever_let_it_run(board):
    ticket = _ticket(board, created_by_type="api_key", created_by_id="sdk:1")
    _let_run(board, ticket, f"user:{board.owner.clerk_id}")
    assert behind_ticket(board.db, ticket) is None


def test_another_workspaces_rows_name_nobody_here(board):
    ticket = _ticket(board, created_by_type="user", created_by_id=board.owner.clerk_id)
    mission, run = _mission(board, board.owner.clerk_id), _playbook_run(board, board.owner.email)
    there = board._workspace()
    assert behind_work(board.db, there, {TICKET: str(ticket.id), MISSION: str(mission), PLAYBOOK_RUN: run}) is None


# ── what the server says an agent is on ───────────────────────────────────────


@pytest.mark.parametrize("context, work", [
    ({"board_task_id": 12}, {TICKET: "12"}), ({"session_task_id": 13}, {TICKET: "13"}),
    ({"board_task_id": 12, "session_task_id": 13}, {TICKET: "12"}),
    ({"playbook_execution_id": "exec-1"}, {PLAYBOOK_RUN: "exec-1"}), ({"scheduled_task_id": 4}, {SCHEDULE: "4"}),
    ({"field_context": {"run_id": "r-1"}}, {MISSION: "r-1"}),
])
def test_the_work_comes_from_the_servers_marks_and_never_from_the_call(context, work):
    said = agent_of_the_call(PROPOSE_CHANGE, {"task_id": 1, WORK_PARAM: {TICKET: "99"}}, {**context, "calling_agent_id": AGENT})
    assert said == {"task_id": 1, "_agent_id": AGENT, WORK_PARAM: work}


def test_a_chat_and_any_other_tool_carry_no_work():
    assert with_its_work(PROPOSE_CHANGE, {"task_id": 1, WORK_PARAM: {TICKET: "99"}}, {"driving_user_id": 3}) == {"task_id": 1}
    assert with_its_work("platform_get_task", {"id": 1}, {"board_task_id": 12}) == {"id": 1}


def test_a_playbooks_step_passes_no_context_and_its_runs_is_read(monkeypatch):
    from modules.tools.execution import held_context

    monkeypatch.setattr(held_context, "the_runs_context", lambda: {"playbook_execution_id": "exec-1"})
    context = with_calling_agent(None, PROPOSE_CHANGE, AGENT)
    assert agent_of_the_call(PROPOSE_CHANGE, {}, context) == {"_agent_id": AGENT, WORK_PARAM: {PLAYBOOK_RUN: "exec-1"}}


# ── and what it is for ────────────────────────────────────────────────────────


def test_a_person_cannot_approve_alone_what_an_agent_asked_for_on_work_they_asked_for(board):
    from modules.tools.discovery.handlers_changes import _propose

    asked_in_chat = _ticket(board)  # the agent works on this one, and asks for a change on another person's ticket
    _let_run(board, asked_in_chat, f"user:{board.owner.clerk_id}")
    board.ticket.created_by_type, board.ticket.created_by_id = "user", board.editor.clerk_id
    board.db.commit()
    for person in (board.owner, board.editor):
        board.register(person)
    board.introduce(board.owner, board.editor, templates=[template(risk="medium")])
    wanted = board.wanted()
    said = {**{k: v for k, v in wanted.items() if k != "params"}, "values": wanted["params"], "_agent_id": AGENT,
            WORK_PARAM: {TICKET: str(asked_in_chat.id)}}
    change_id = _propose(board.db, board.ws, said)["change"]["id"]
    board.draft(change_id, "medium")
    refused = board.sign(board.owner, change_id)
    assert (refused.status_code, refused.json()["detail"]) == (403, ASKED_FOR_IT.format(risk="medium"))
    assert board.sign(board.editor, change_id).json()["change"]["state"] == "signed"
