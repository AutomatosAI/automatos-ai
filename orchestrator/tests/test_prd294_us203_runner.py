"""PRD-294 Wave 2 (US-203, §4.5): the runner of a stored prompt's Test, with a fake model (no network).

* Every case is run with the draft's text and with the live version's, each built by the renderer and sent to
  the call site's service, provider and model, booked as ``prompt_test`` under ``prompt_test:<run id>``.
* The run moves queued → running → done; its totals count the cases (answers changed, passed and failed per
  version), its results hold both answers with their checks, and its cost is the sum of its usage rows.
* A case whose model call raises fails that case for that version with one sentence; the run goes on.
* A judge answer that cannot be read is a failed check that says so; a readable one passes or fails with its line.
* A run claimed once is not run again; a run past its time limit when claimed fails with one sentence, and so
  does one whose limit passes mid-run, keeping the cases it finished.
* A plan that breaks after the claim (the call site's model cannot be read) ends the run failed with one
  sentence, logged, and calls no model: the run never stays running and blocks the prompt's next start.
* A run whose row is gone (its draft deleted) or no longer running stops after the case in hand: no further
  model call is made.
* A case that cannot be built into its call fails for both versions with one sentence; the run goes on.
* A run left queued or running past ``RUN_STALE_AFTER`` is failed with one sentence when the prompt's runs are
  next read; a younger one is left as it is.
* The checks: text checks ignore case; a tool call's name and arguments are answer text; totals by version.
* The job kind is loaded by every worker, tried once, and runs at most two at once, per worker and per
  workspace.

Postgres, in a transaction rolled back after each test (``tests/helpers_prd294_prompts.py``); the runner's
sessions are the test's own and its reads off the event loop run inline. Not run locally: CI is the first run.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace as NS
from typing import Any, Dict, List

import pytest

from core.llm.call_map import Route
from core.llm.usage_context import current_usage_scope
from core.models.core import LLMUsage
from core.models.system_prompts import (
    RUN_DONE,
    RUN_FAILED,
    RUN_QUEUED,
    RUN_RUNNING,
    SystemPromptTestCase,
    SystemPromptTestRun,
    SystemPromptVersion,
)
from core.services import prompt_run_reads, prompt_test_runner as runner
from core.services.prompt_contracts.case_input import case_input_keys
from core.services.prompt_test_checks import (
    JUDGE_SYSTEM_PROMPT,
    UNREADABLE_JUDGE,
    answer_text,
    read_verdict,
    text_checks,
)
from core.services.prompt_test_route import CallArgs
from tests.helpers_prd294_prompts import (  # noqa: F401 - fixtures used by name
    SLUG, db_session, filled, settle, stored_prompt, version_id,
)

DRAFT_MARK = " Be brief."
ANSWER_ARGS = CallArgs("planner", "openai", "model-a")
JUDGE_ARGS = CallArgs("orchestrator", "openai", "judge-model")
CALL_COST = 0.0125
LIMIT_SECONDS = 3  # a run's time limit, for the test of one that passes it mid-run
SLOW_SECONDS = 60  # longer than that limit: the slow case is cut off, never waited for


class Kept:
    """The test's session, for the runner: everything but ``close``."""

    def __init__(self, db: Any) -> None:
        self._db = db

    def __getattr__(self, name: str) -> Any:
        return getattr(self._db, name)

    def close(self) -> None:
        return None


async def inline(fn, /, *args, **kwargs):
    """``asyncio.to_thread``, run in the caller's thread: the test has one session."""
    return fn(*args, **kwargs)


class FakeModel:
    """``create_llm_manager``'s stand-in: answers by the text it is sent and books one usage row per call."""

    def __init__(self, world: NS, service: str, provider: Any, model: Any, workspace_id: Any, request_type: str):
        self.world, self.args = world, (service, provider, model)
        world.built.append({"service": service, "provider": provider, "model": model,
                            "workspace_id": str(workspace_id), "request_type": request_type})

    def _book(self) -> None:
        scope = current_usage_scope()
        self.world.db.add(LLMUsage(
            workspace_id=uuid.UUID(self.world.ws), model_id=self.args[2], provider=self.args[1], tier="direct",
            execution_id=scope.get("execution_id"), request_type=scope.get("request_type"), input_tokens=10,
            output_tokens=5, total_tokens=15, input_cost=0.0, output_cost=CALL_COST, total_cost=CALL_COST))
        self.world.db.flush()

    async def generate_response(self, messages: List[Dict[str, str]], tools=None):
        self._book()
        system, user = messages[0]["content"], messages[-1]["content"]
        if system == JUDGE_SYSTEM_PROMPT:
            return NS(content=self.world.judge_says, tool_calls=None)
        if "boom" in user:
            raise RuntimeError("the provider refused the call")
        said = "Scout is ready" if DRAFT_MARK in system else "Quill is ready"
        return NS(content=said, tool_calls=None)


@pytest.fixture
def world(db_session, seed_workspace, monkeypatch):  # noqa: F811
    ws = seed_workspace()
    state = NS(db=db_session, ws=ws, built=[], rendered=[],
               judge_says=json.dumps({"verdict": "pass", "why": "It names the agent."}))

    async def nothing_else(task):
        return None

    state.while_rendering = nothing_else

    async def render(slug, text, case_input, *, workspace_id):
        state.rendered.append((slug, text, dict(case_input), str(workspace_id)))
        await state.while_rendering(case_input["task"])
        if "unbuildable" in case_input["task"]:
            raise ValueError("the case names a value the call cannot take")
        return NS(messages=({"role": "system", "content": text}, {"role": "user", "content": case_input["task"]}),
                  tools=())

    monkeypatch.setattr(runner, "_open_session", lambda: Kept(db_session))
    monkeypatch.setattr(asyncio, "to_thread", inline)
    monkeypatch.setattr(runner, "render_case", render)
    monkeypatch.setattr(runner, "call_args", lambda slug, db, workspace_id: ANSWER_ARGS)
    monkeypatch.setattr(runner, "judge_args", lambda: JUDGE_ARGS)
    monkeypatch.setattr(runner, "where_it_goes", lambda args: Route(args.provider, args.model, "on"))
    monkeypatch.setattr(runner, "create_llm_manager",
                        lambda service_name, provider, model, workspace_id, request_type:
                        FakeModel(state, service_name, provider, model, workspace_id, request_type))
    return state


def _versions(world, slug=SLUG):
    """The prompt ``slug`` with version 1 live and version 2 a draft."""
    return stored_prompt(world.db, slug=slug,
                         versions=[(filled(slug), "active"), (filled(slug, extra=DRAFT_MARK), "draft")])


def _prompt_with_cases(world, *cases):
    prompt = _versions(world)
    for index, (task, checks) in enumerate(cases):
        values = {key: f"An example {key}" for key in case_input_keys(SLUG)}
        world.db.add(SystemPromptTestCase(prompt_id=prompt.id, name=f"Case {index + 1}",
                                          input={**values, "task": task}, created_at=datetime.utcnow() +
                                          timedelta(seconds=index), **checks))
        world.db.flush()
    return prompt


def _run(world, prompt, state=RUN_QUEUED, started_at=None):
    run = SystemPromptTestRun(
        prompt_id=prompt.id, draft_version_id=uuid.UUID(version_id(world.db, prompt.id, 2)),
        live_version_id=uuid.UUID(version_id(world.db, prompt.id, 1)), route_service="orchestrator",
        state=state, started_at=started_at or datetime.utcnow())
    world.db.add(run)
    world.db.flush()
    settle(world.db)
    return run.id


def _read(world, run_id) -> SystemPromptTestRun:
    world.db.expire_all()
    return world.db.get(SystemPromptTestRun, run_id)


def test_a_run_answers_every_case_with_both_versions_and_ends_done_with_its_cost(world):
    prompt = _prompt_with_cases(world, ("Say hello", {"must_contain": ["scout"]}),
                                ("Greet the team", {"must_not_contain": ["Quill"], "expectation": "It names Scout."}))
    run_id = _run(world, prompt)

    asyncio.run(runner.run_test(run_id, world.ws))

    run = _read(world, run_id)
    assert (run.state, run.error) == (RUN_DONE, None) and run.finished_at is not None
    assert (run.cases_run, run.answers_changed, run.draft_passed, run.draft_failed, run.live_passed,
            run.live_failed) == (2, 2, 2, 0, 0, 2)
    assert (run.route_service, run.route_provider, run.route_model) == ("planner", "openai", "model-a")
    first, second = run.results
    assert (first["draft"]["answer"], first["live"]["answer"], first["changed"]) == (
        "Scout is ready", "Quill is ready", True)
    assert [c["check"] for c in second["draft"]["checks"]] == ["must_not_contain", "expectation"]
    assert second["draft"]["checks"][1] == {"check": "expectation", "text": "It names Scout.", "passed": True,
                                            "why": "It names the agent."}
    assert second["live"]["checks"][0]["why"] == "The answer contains “Quill”."
    answers = [call for call in world.built if call["model"] == "model-a"]
    assert len(answers) == 4 and len(world.built) == 6  # two answers a case, two judgements for one case
    assert {(c["request_type"], c["workspace_id"]) for c in world.built} == {("prompt_test", world.ws)}
    assert {text for _slug, text, _input, _ws in world.rendered} == {filled(), filled(extra=DRAFT_MARK)}
    rows = world.db.query(LLMUsage).filter(LLMUsage.execution_id == f"prompt_test:{run_id}").all()
    assert len(rows) == 6 and {row.request_type for row in rows} == {"prompt_test"}
    assert run.total_cost == pytest.approx(6 * CALL_COST)


def test_a_case_whose_model_call_raises_fails_with_one_sentence_and_the_run_goes_on(world):
    prompt = _prompt_with_cases(world, ("boom", {"must_contain": ["Scout"]}), ("Say hello", {"must_contain": ["Scout"]}))
    run_id = _run(world, prompt)

    asyncio.run(runner.run_test(run_id, world.ws))

    run = _read(world, run_id)
    broken, fine = run.results
    assert run.state == RUN_DONE and run.cases_run == 2
    assert broken["draft"] == {"answer": "", "tool_calls": [], "passed": False, "error": runner.CALL_FAILED,
                               "checks": []}
    assert broken["live"]["error"] == runner.CALL_FAILED and broken["changed"] is False
    assert (fine["draft"]["passed"], fine["live"]["passed"]) == (True, False)
    assert (run.draft_passed, run.draft_failed, run.live_failed) == (1, 1, 2)


def test_a_judge_answer_that_cannot_be_read_is_a_failed_check_that_says_so(world):
    world.judge_says = "I think it is fine."
    prompt = _prompt_with_cases(world, ("Say hello", {"expectation": "It names Scout."}))
    run_id = _run(world, prompt)

    asyncio.run(runner.run_test(run_id, world.ws))

    [result] = _read(world, run_id).results
    assert result["draft"]["checks"] == [{"check": "expectation", "text": "It names Scout.", "passed": False,
                                          "why": UNREADABLE_JUDGE}]
    assert result["draft"]["passed"] is False


def test_a_run_that_is_not_queued_is_not_run_again(world):
    prompt = _prompt_with_cases(world, ("Say hello", {"must_contain": ["Scout"]}))
    run_id = _run(world, prompt, state=RUN_RUNNING)

    asyncio.run(runner.run_test(run_id, world.ws))

    assert world.built == [] and _read(world, run_id).state == RUN_RUNNING


def test_a_run_past_its_time_limit_when_claimed_fails_with_one_sentence(world):
    prompt = _prompt_with_cases(world, ("Say hello", {"must_contain": ["Scout"]}))
    run_id = _run(world, prompt, started_at=datetime.utcnow() - prompt_run_reads.RUN_TIME_LIMIT)

    asyncio.run(runner.run_test(run_id, world.ws))

    run = _read(world, run_id)
    assert (run.state, run.error, world.built) == (RUN_FAILED, runner.RUN_TOO_LONG, [])


def test_a_stopped_run_is_closed_by_age_and_a_younger_one_is_left(world):
    old = datetime.utcnow() - prompt_run_reads.RUN_STALE_AFTER - timedelta(minutes=1)
    stopped = _run(world, _versions(world), state=RUN_RUNNING, started_at=old)
    never = _run(world, _versions(world, "task-decomposer"), state=RUN_QUEUED, started_at=old)
    young = _run(world, _versions(world, "mission-replanner"), state=RUN_RUNNING)

    assert prompt_run_reads.close_stopped_runs(world.db) >= 2

    assert (_read(world, stopped).state, _read(world, stopped).error) == (RUN_FAILED, prompt_run_reads.STOPPED)
    assert (_read(world, never).state, _read(world, never).error) == (RUN_FAILED, prompt_run_reads.NEVER_STARTED)
    assert _read(world, never).finished_at is not None
    assert (_read(world, young).state, _read(world, young).error) == (RUN_RUNNING, None)


def test_text_checks_ignore_case_and_a_tool_call_is_answer_text():
    response = NS(content="Done.", tool_calls=[{"id": "1", "type": "function",
                                                "function": {"name": "create_task", "arguments": '{"title": "Q3"}'}}])
    answer = answer_text(response)
    assert answer == 'Done.\n[tool call] create_task {"title": "Q3"}'
    checks = text_checks(answer, ["CREATE_TASK", "q3"], ["done"])
    assert [c["passed"] for c in checks] == [True, True, False]
    assert checks[2]["why"] == "The answer contains “done”."


@pytest.mark.parametrize("content, verdict", [
    ('{"verdict": "pass", "why": "It names Scout."}', (True, "It names Scout.")),
    ('```json\n{"verdict": "FAIL", "why": "No name.\\nMore"}\n```', (False, "No name.")),
    ('{"verdict": "maybe"}', (False, UNREADABLE_JUDGE)),
    ("", (False, UNREADABLE_JUDGE)),
])
def test_the_judges_answer_is_read_and_anything_else_fails(content, verdict):
    assert read_verdict(content) == verdict


def test_totals_count_cases_per_version():
    passed = {"passed": True}
    failed = {"passed": False}
    results = [{"draft": passed, "live": failed, "changed": True}, {"draft": passed, "live": passed, "changed": False}]
    assert runner.totals(results) == {"cases_run": 2, "answers_changed": 1, "draft_passed": 2, "draft_failed": 0,
                                      "live_passed": 1, "live_failed": 1}


def test_every_worker_loads_the_run_kind_and_tries_it_once():
    from core.jobs import worker
    from core.jobs.registry import kind_of

    assert "core.services.prompt_test_runner" in worker.HANDLER_MODULES
    assert kind_of(runner.RUN_KIND).max_attempts == 1



def test_a_run_whose_time_limit_passes_mid_run_fails_with_one_sentence_and_keeps_what_it_finished(world, monkeypatch):
    async def slow(task):
        if task == "Take your time":
            await asyncio.sleep(SLOW_SECONDS)

    world.while_rendering = slow
    monkeypatch.setattr(runner, "RUN_TIME_LIMIT", timedelta(seconds=LIMIT_SECONDS))
    prompt = _prompt_with_cases(world, ("Say hello", {"must_contain": ["Scout"]}),
                                ("Take your time", {"must_contain": ["Scout"]}))
    run_id = _run(world, prompt)

    asyncio.run(runner.run_test(run_id, world.ws))

    run = _read(world, run_id)
    assert (run.state, run.error) == (RUN_FAILED, runner.RUN_TOO_LONG) and run.finished_at is not None
    assert run.cases_run == 1 and [r["name"] for r in run.results] == ["Case 1"]
    assert len(world.built) == 2, "the first case's two answers; the slow case made no model call"


def test_a_plan_that_breaks_after_the_claim_fails_the_run_and_logs_it(world, monkeypatch, caplog):
    def broken(slug, db, workspace_id):
        raise RuntimeError("the workspace's model setting could not be read")

    monkeypatch.setattr(runner, "call_args", broken)
    prompt = _prompt_with_cases(world, ("Say hello", {"must_contain": ["Scout"]}))
    run_id = _run(world, prompt)

    with caplog.at_level(logging.ERROR, logger=runner.logger.name):
        assert runner.claim_run(run_id, world.ws) is None

    run = _read(world, run_id)
    assert (run.state, run.error) == (RUN_FAILED, runner.RUN_BROKE) and run.finished_at is not None
    assert world.built == []
    assert any(r.levelno == logging.ERROR and r.exc_info and str(run_id) in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("gone", ["draft deleted", "run closed"])
def test_a_run_that_is_gone_or_closed_mid_run_makes_no_further_model_call(world, gone):
    prompt = _prompt_with_cases(world, ("Say hello", {"must_contain": ["Scout"]}),
                                ("Greet the team", {"must_contain": ["Scout"]}),
                                ("Say goodbye", {"must_contain": ["Scout"]}))
    run_id = _run(world, prompt)
    draft_id = uuid.UUID(version_id(world.db, prompt.id, 2))

    async def meanwhile(task):
        if task != "Say hello" or len(world.rendered) > 1:
            return
        if gone == "draft deleted":  # the run's row goes with it (ON DELETE CASCADE)
            world.db.query(SystemPromptVersion).filter(SystemPromptVersion.id == draft_id).delete(
                synchronize_session=False)
        else:
            world.db.query(SystemPromptTestRun).filter(SystemPromptTestRun.id == run_id).update(
                {SystemPromptTestRun.state: RUN_FAILED}, synchronize_session=False)
        world.db.flush()

    world.while_rendering = meanwhile

    asyncio.run(runner.run_test(run_id, world.ws))

    assert [case_input["task"] for _slug, _text, case_input, _ws in world.rendered] == ["Say hello", "Say hello"]
    assert len(world.built) == 2, "only the case in hand was answered"
    run = _read(world, run_id)
    assert run is None if gone == "draft deleted" else (run.state, run.results) == (RUN_FAILED, [])


def test_a_case_that_cannot_be_built_fails_for_both_versions_and_the_run_goes_on(world, caplog):
    prompt = _prompt_with_cases(world, ("unbuildable", {"must_contain": ["Scout"]}),
                                ("Say hello", {"must_contain": ["Scout"]}))
    run_id = _run(world, prompt)

    with caplog.at_level(logging.ERROR, logger=runner.logger.name):
        asyncio.run(runner.run_test(run_id, world.ws))

    run = _read(world, run_id)
    broken, fine = run.results
    assert run.state == RUN_DONE and run.cases_run == 2
    assert broken["draft"] == broken["live"] == {"answer": "", "tool_calls": [], "passed": False,
                                                 "error": runner.NOT_BUILT, "checks": []}
    assert fine["draft"]["passed"] is True
    assert len(world.built) == 2, "the case that could not be built made no model call"
    assert any("could not be built" in r.getMessage() and r.exc_info for r in caplog.records)


def test_the_run_kind_runs_at_most_two_at_once_per_worker_and_per_workspace():
    from core.jobs.registry import kind_of

    kind = kind_of(runner.RUN_KIND)
    assert runner.RUN_SLOTS == 2
    assert (kind.concurrency, kind.workspace_concurrency) == (runner.RUN_SLOTS, runner.RUN_SLOTS)
