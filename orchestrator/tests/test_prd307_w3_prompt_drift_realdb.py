"""PRD-307 §4.3: the weekly check on Postgres: what the sweep queues, the run a check starts, and the one ticket a
drifted prompt files. Postgres (``tests/helpers_prd307_prompts.py``)."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta

import pytest
from sqlalchemy import text

from config import config
from core.llm.call_map import Route
from core.models.core import BoardTask
from core.models.system_prompts import SystemPromptTestCase, SystemPromptTestRun
from core.models.workspace_prompts import AGENT_PERSONA, PLAYBOOK_STEP, WorkspacePromptTestRun
from core.services.prompt_retest_ticket import result_link
from core.services.prompt_route_check import route_key
from core.services.prompt_test_runner import RUN_KIND as STORED_RUN_KIND
from services import prompt_drift, prompt_drift_ticket
from services.workspace_prompts import runner
from tests.helpers_prd294_prompts import stored_prompt
from tests.helpers_prd307_prompts import (  # noqa: F401 - fixtures used by name
    db_session, job_table, persona_url, queued, step_url, world,
)

SLUG = "task-decomposer"
NOW_ON = route_key("planner", "openai", "model-a")
WHY = "The answer does not contain “short”."


@pytest.fixture
def swept(world, job_table, monkeypatch):  # noqa: F811
    """The world, with Auto on a model and every model usable."""
    world.auto("I am Auto.", model_config={"provider": "openai", "model_id": "default-model"})
    for module in ("services.workspace_prompts.runs", "core.services.prompt_test_runs", "core.services.prompt_test_runner"):
        monkeypatch.setattr(f"{module}.where_it_goes", lambda args: Route(args.provider, args.model, "on"))
    return world


def _add_case(world, url, **given):  # noqa: F811
    body = {"name": "Greets", "input": given or {"message": "Hello"}, "must_contain": ["short"]}
    added = world.client.post(f"{url}/cases", json=body)
    assert added.status_code == 201, added.text


def _ada(world):  # noqa: F811
    """An agent whose persona has a test case, and the check that reads it."""
    ada = world.agent("You are Ada.")
    _add_case(world, persona_url(ada))
    return ada, {"source": prompt_drift.WORKSPACE, "workspace_id": str(world.ws), "kind": AGENT_PERSONA,
                 "target_id": str(ada.id)}


# ── the sweep ───────────────────────────────────────────────────────────────

def test_the_sweep_queues_one_check_for_each_prompt_with_cases_a_little_apart(swept):
    ada, checks_ada = _ada(swept)
    weekly = swept.playbook("Read the orders.", "Write the note.", agent=ada)
    _add_case(swept, step_url(weekly, "s2"), input="Monday", previous_steps="Two orders.")

    assert prompt_drift.sweep(swept.db, "2026-12-28") >= 2

    first, second = queued(swept, prompt_drift.CHECK_KIND)
    assert first.payload == checks_ada
    assert (second.payload["kind"], second.payload["target_id"]) == (PLAYBOOK_STEP, f"{weekly.id}:s2")
    apart = (second.run_at - first.run_at).total_seconds()
    assert apart == pytest.approx(prompt_drift.CHECK_EVERY_SECONDS, abs=30)
    prompt_drift.sweep(swept.db, "2026-12-28")
    assert len(queued(swept, prompt_drift.CHECK_KIND)) == 2, "the same week's sweep, run twice, checks once"
    prompt_drift.sweep(swept.db, "2027-01-04")
    assert len(queued(swept, prompt_drift.CHECK_KIND)) == 4


def test_a_paused_workspace_is_not_checked(swept):
    _ada(swept)
    swept.db.execute(text("UPDATE workspaces SET paused_at = now() WHERE id = CAST(:ws AS uuid)"), {"ws": str(swept.ws)})
    swept.db.commit()
    prompt_drift.sweep(swept.db, "2026-12-28")
    assert queued(swept, prompt_drift.CHECK_KIND) == []


# ── one check ───────────────────────────────────────────────────────────────

def test_a_check_runs_the_words_in_use_and_is_looked_at_later(swept):
    ada, payload = _ada(swept)

    assert prompt_drift.check(swept.db, payload) is True

    [run] = swept.db.query(WorkspacePromptTestRun).filter_by(workspace_id=swept.ws).all()
    [words] = swept.persona_history(ada)
    assert (run.draft_version_id, run.live_version_id, run.started_by, run.state) == (words.id, words.id, None, "queued")
    assert [job.payload["run_id"] for job in queued(swept, runner.RUN_KIND)] == [str(run.id)]
    [look] = queued(swept, prompt_drift.VERDICT_KIND)
    assert look.payload == {"source": prompt_drift.WORKSPACE, "run_id": str(run.id), "poll": 1}
    assert prompt_drift.check(swept.db, payload) is False, "it is being tested: next week, then"
    assert len(queued(swept, runner.RUN_KIND)) == 1


def test_a_prompt_that_is_gone_or_has_no_agent_is_left_until_next_week(swept):
    _, payload = _ada(swept)
    assert prompt_drift.check(swept.db, {**payload, "target_id": "2147483000"}) is False
    alone = swept.playbook("Read the orders.")
    _add_case(swept, step_url(alone, "s1"), input="Monday")
    assert prompt_drift.check(swept.db, {**payload, "kind": PLAYBOOK_STEP, "target_id": f"{alone.id}:s1"}) is False
    assert queued(swept, runner.RUN_KIND) == []


def test_a_stored_prompt_is_checked_in_the_installs_own_workspace(swept, monkeypatch):
    prompt = stored_prompt(swept.db, SLUG)
    swept.db.add(SystemPromptTestCase(prompt_id=prompt.id, name="Ten tasks", input={}, must_contain=["tasks"]))
    swept.db.commit()
    monkeypatch.setattr(config, "DEFAULT_WORKSPACE_ID", str(swept.ws))
    monkeypatch.setattr("core.services.prompt_route_check.route_now", lambda db, slug, workspace_id: NOW_ON)

    assert prompt_drift.check(swept.db, {"source": prompt_drift.STORED, "prompt_id": str(prompt.id)}) is True

    run = swept.db.query(SystemPromptTestRun).filter_by(prompt_id=prompt.id).one()
    assert run.draft_version_id == run.live_version_id and (run.started_by, run.route_model) == (None, "model-a")
    assert [job.payload["run_id"] for job in queued(swept, STORED_RUN_KIND)] == [str(run.id)]
    [look] = queued(swept, prompt_drift.VERDICT_KIND)
    assert look.payload["source"] == prompt_drift.STORED

    monkeypatch.setattr("core.services.prompt_route_check.route_now", lambda db, slug, workspace_id: None)
    assert prompt_drift.check(swept.db, {"source": prompt_drift.STORED, "prompt_id": str(prompt.id)}) is False


# ── the verdict ─────────────────────────────────────────────────────────────

def _result(passed):
    answer = {"answer": "x", "tool_calls": [], "passed": passed, "error": None, "checks": [
        {"check": "must_contain", "text": "short", "passed": passed, "why": None if passed else WHY}]}
    return {"case_id": "c1", "name": "Greets", "input": {"message": "Hello"}, "draft": answer, "live": answer,
            "changed": False}


def _checked(world, version, passed, days_ago=0, **values):  # noqa: F811
    """A finished check of ``version``, ``days_ago``."""
    return world.finished_run(str(version.id), passed=int(passed), failed=int(not passed), live_version_id=version.id,
                              results=[_result(passed)], started_at=datetime.utcnow() - timedelta(days=days_ago), **values)


def _settle(world, run, source=prompt_drift.WORKSPACE, poll=1):  # noqa: F811
    return prompt_drift.settle(world.db, {"source": source, "run_id": str(run.id), "poll": poll}, str(world.ws))


def test_a_prompt_that_began_to_fail_files_one_ticket_for_a_person(swept):
    ada, payload = _ada(swept)
    prompt_drift.check(swept.db, payload)
    swept.db.query(WorkspacePromptTestRun).delete()  # only its first version is wanted here
    swept.db.commit()
    [words] = swept.persona_history(ada)
    assert _settle(swept, _checked(swept, words, passed=True, days_ago=7)) is None

    filed = _settle(swept, _checked(swept, words, passed=False))

    ticket = swept.db.get(BoardTask, filed)
    assert (ticket.workspace_id, ticket.status, ticket.review_mode, ticket.assigned_agent_id) == (
        swept.ws, "review", "human", None)
    assert (ticket.source_type, ticket.tags) == (prompt_drift_ticket.TICKET_SOURCE, [prompt_drift_ticket.TICKET_TAG])
    assert ticket.title == "“Ada’s persona” fails test cases it used to pass"
    assert f"- Greets: {WHY}" in ticket.description and f"/agents/{ada.id}/persona" in ticket.description
    assert [version.status for version in swept.persona_history(ada)] == ["active"], "the words stay as they are"


def test_a_steps_ticket_names_the_step_and_leads_to_the_playbooks_and_not_to_a_run(swept):
    weekly = swept.playbook("Read the orders.", "Write the note.", agent=swept.agent("You are Ada."))
    _add_case(swept, step_url(weekly, "s2"), input="Monday", previous_steps="Two orders.")
    prompt_drift.check(swept.db, {"source": prompt_drift.WORKSPACE, "workspace_id": str(swept.ws),
                                  "kind": PLAYBOOK_STEP, "target_id": f"{weekly.id}:s2"})
    swept.db.query(WorkspacePromptTestRun).delete()
    swept.db.commit()
    [words] = swept.step_history(weekly, "s2")
    _checked(swept, words, passed=True, days_ago=7)

    ticket = swept.db.get(BoardTask, _settle(swept, _checked(swept, words, passed=False)))

    assert ticket.title == "“Weekly, step 2” fails test cases it used to pass"
    assert ticket.description.endswith(f"The prompt and its tests: {prompt_drift.PLAYBOOKS_PAGE}")
    assert "id=" not in prompt_drift.PLAYBOOKS_PAGE, "a Playbook's own address opens its Run dialog"


def test_while_its_ticket_is_open_a_prompt_files_no_other(swept):
    ada, payload = _ada(swept)
    prompt_drift.check(swept.db, payload)
    swept.db.query(WorkspacePromptTestRun).delete()
    swept.db.commit()
    [words] = swept.persona_history(ada)
    _checked(swept, words, passed=True, days_ago=7)
    failing = _checked(swept, words, passed=False)
    first = _settle(swept, failing)
    assert first is not None and _settle(swept, failing) is None
    swept.db.get(BoardTask, first).status = "done"
    swept.db.commit()
    assert _settle(swept, failing) not in (None, first)


def test_a_run_still_going_is_looked_at_again_for_an_hour_and_one_that_broke_says_nothing(swept):
    ada, payload = _ada(swept)
    prompt_drift.check(swept.db, payload)
    [run] = swept.db.query(WorkspacePromptTestRun).filter_by(workspace_id=swept.ws).all()
    assert _settle(swept, run) is None
    assert [job.payload["poll"] for job in queued(swept, prompt_drift.VERDICT_KIND)] == [1, 2]
    assert _settle(swept, run, poll=prompt_drift.VERDICT_POLLS) is None
    assert len(queued(swept, prompt_drift.VERDICT_KIND)) == 2

    run.state = "failed"
    swept.db.commit()
    assert _settle(swept, run) is None
    assert swept.db.query(BoardTask).filter_by(workspace_id=swept.ws).count() == 0


def test_a_stored_prompts_ticket_leads_to_its_test_result(swept, monkeypatch):
    prompt = stored_prompt(swept.db, SLUG)
    [live] = prompt.versions
    for passed, days_ago in ((True, 7), (False, 0)):
        run = SystemPromptTestRun(
            id=uuid.uuid4(), prompt_id=prompt.id, draft_version_id=live.id, live_version_id=live.id, cases_run=1,
            route_service="planner", route_provider="openai", route_model="model-a", state="done",
            results=[_result(passed)], started_at=datetime.utcnow() - timedelta(days=days_ago))
        swept.db.add(run)
        swept.db.commit()
    ticket = swept.db.get(BoardTask, _settle(swept, run, source=prompt_drift.STORED))
    assert prompt.display_name in ticket.title and result_link(SLUG, run.id) in ticket.description
