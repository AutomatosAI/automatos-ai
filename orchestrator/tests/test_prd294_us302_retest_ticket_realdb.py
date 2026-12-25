"""PRD-294 US-301 and US-302 on Postgres: which prompts the check reads, which run it compares with, and the
ticket a failed re-test files (§4.6).

Runs in ``db_session``'s transaction (joined by SAVEPOINT, so the ticket's own commit stays inside it), rolled
back after. Prompts are made with ``stored_prompt``, which replaces any row of the same slug for the test.
"""
from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from core.models.core import BoardTask
from core.models.system_prompts import (
    RUN_DONE,
    RUN_FAILED,
    RUN_RUNNING,
    SystemPromptTestCase,
    SystemPromptTestRun,
    SystemPromptVersion,
)
from core.services import prompt_retest_ticket as ticket
from core.services import prompt_route_check as check
from core.services.prompt_contracts import get_contract
from tests.helpers_prd294_prompts import db_session, stored_prompt  # noqa: F401 - fixtures used by name

OLD = check.route_key("planner", "openai", "gpt-5.5")
NEW = check.route_key("planner", "anthropic", "claude-sonnet-5-5")


def _case(db, prompt, name="Ten tasks", deleted=False):
    db.add(SystemPromptTestCase(prompt_id=prompt.id, name=name, input={}, must_contain=["tasks"],
                                deleted_at=datetime.utcnow() if deleted else None))
    db.flush()


def _version(db, prompt, number):
    return (db.query(SystemPromptVersion)
            .filter(SystemPromptVersion.prompt_id == prompt.id, SystemPromptVersion.version_number == number).one())


def _run(db, prompt, draft, live, state, hours_ago, model="gpt-5.5"):
    run = SystemPromptTestRun(prompt_id=prompt.id, draft_version_id=draft.id, live_version_id=live.id,
                              route_service="planner", route_provider="openai", route_model=model, state=state,
                              started_at=datetime.utcnow() - timedelta(hours=hours_ago))
    db.add(run)
    db.flush()
    return run


def test_only_a_prompt_with_a_case_and_a_live_version_is_checked(db_session):  # noqa: F811
    with_case = stored_prompt(db_session, "task-decomposer")
    _case(db_session, with_case)
    stored_prompt(db_session, "mission-replanner")                                     # no case
    _case(db_session, stored_prompt(db_session, "run-judge"), deleted=True)            # its only case deleted
    draft_only = stored_prompt(db_session, "watch-tweak", versions=[(get_contract("watch-tweak").default, "draft")])
    _case(db_session, draft_only)                                                      # no live version
    slugs = {prompt.slug for prompt, _ in check.prompts_with_cases(db_session)}
    assert "task-decomposer" in slugs
    assert not {"mission-replanner", "run-judge", "watch-tweak"} & slugs


def test_the_run_compared_with_is_the_latest_finished_one_the_live_version_answered_in(db_session):  # noqa: F811
    text = get_contract("task-decomposer").default
    prompt = stored_prompt(db_session, "task-decomposer",
                           versions=[(text, "archived"), (text, "active"), (text, "draft")])
    v1, v2, v3 = (_version(db_session, prompt, number) for number in (1, 2, 3))
    _run(db_session, prompt, v2, v1, RUN_DONE, hours_ago=3)                   # the live version tested as a draft
    latest = _run(db_session, prompt, v3, v2, RUN_DONE, hours_ago=2, model="gpt-6")   # compared with as live
    _run(db_session, prompt, v3, v1, RUN_DONE, hours_ago=1)                   # the live version not in it
    _run(db_session, prompt, v3, v2, RUN_FAILED, hours_ago=0.5)               # did not finish
    _run(db_session, prompt, v3, v2, RUN_RUNNING, hours_ago=0.1)              # still running
    assert check.latest_finished_run(db_session, prompt.id, v2.id).id == latest.id
    assert check.has_active_run(db_session, prompt.id)
    assert check.latest_finished_run(db_session, prompt.id, uuid.uuid4()) is None


def _verdict(run_id=None, old=OLD, new=NEW):
    return ticket.Verdict(prompt_id=uuid.uuid4(), slug="task-decomposer", display_name="Mission planning",
                          run_id=run_id or uuid.uuid4(), run_state=RUN_DONE, run_error=None, cases_run=3, old=old,
                          new=new, old_failed=0, new_failed=1,
                          failed=(ticket.FailedCase("Ten tasks", "The answer has no list."),))


def test_a_failed_re_test_files_one_ticket_in_review_for_a_person(db_session, seed_workspace):  # noqa: F811
    workspace_id = seed_workspace()
    first = ticket.file_ticket(db_session, workspace_id, _verdict())
    assert first is not None
    assert ticket.file_ticket(db_session, workspace_id, _verdict()) is None         # the same change, again
    db_session.expire_all()
    filed = db_session.get(BoardTask, first)
    assert (filed.status, filed.review_mode, filed.assigned_agent_id) == ("review", "human", None)
    assert filed.planning_data == {"owners_decision": True} and filed.sla_deadline is None
    assert filed.source_type == ticket.TICKET_SOURCE and ticket.TICKET_TAG in filed.tags
    assert "claude-sonnet-5-5 (anthropic)" in filed.title and "Ten tasks" in filed.description


@pytest.mark.parametrize("ended", ["done", "closed"])
def test_a_finished_ticket_or_another_change_does_not_stop_a_new_one(db_session, seed_workspace, ended):  # noqa: F811
    workspace_id = seed_workspace()
    first = ticket.file_ticket(db_session, workspace_id, _verdict())
    db_session.get(BoardTask, first).status = ended
    db_session.flush()
    assert ticket.file_ticket(db_session, workspace_id, _verdict()) not in (None, first)
    other = replace(_verdict(), old=NEW, new=check.route_key("planner", "openai", "gpt-6"))
    assert ticket.file_ticket(db_session, workspace_id, other) is not None
