"""PRD-294 §4.6 (US-302): a run whose draft is its live version asks the model once per case, not twice.

A re-test after a model change (``prompt_route_check.start_retest``) and every other system-started run of one
version tests the live version against itself. The runner answers and judges each such case once and records
that one answer for both sides, so the stored result keeps the shape its readers expect (``failed_on``, the run
summary, the re-test's verdict job): both arms present, equal, ``changed`` false, the totals counted for both.

Postgres and the runner's fake model, as in ``test_prd294_us203_runner.py`` (its fixture and helpers are reused).
"""
from __future__ import annotations

import asyncio
import uuid

from core.models.system_prompts import RUN_DONE, SystemPromptTestRun
from core.services import prompt_test_runner as runner
from core.services.prompt_route_check import failed_on
from tests.helpers_prd294_prompts import db_session, settle, version_id  # noqa: F401 - db_session is a fixture
from tests.test_prd294_us203_runner import CALL_COST, _prompt_with_cases, _read, world  # noqa: F401 - fixture


def _one_version_run(world, prompt) -> uuid.UUID:  # noqa: F811
    live = uuid.UUID(version_id(world.db, prompt.id, 1))
    run = SystemPromptTestRun(prompt_id=prompt.id, draft_version_id=live, live_version_id=live,
                              route_service="orchestrator")
    world.db.add(run)
    world.db.flush()
    settle(world.db)
    return run.id


def test_a_run_of_one_version_answers_and_judges_each_case_once(world):  # noqa: F811
    prompt = _prompt_with_cases(world, ("Say hello", {"must_contain": ["Quill"]}),
                                ("Greet the team", {"expectation": "It names Quill."}))
    run_id = _one_version_run(world, prompt)

    asyncio.run(runner.run_test(run_id, world.ws))

    run = _read(world, run_id)
    answers = [call for call in world.built if call["model"] == "model-a"]
    judgements = [call for call in world.built if call["model"] == "judge-model"]
    assert (len(answers), len(judgements)) == (2, 1)  # one answer a case, one judgement for the one expectation
    assert run.total_cost == CALL_COST * 3
    assert run.state == RUN_DONE


def test_its_result_keeps_both_sides_equal_so_every_reader_reads_it_as_before(world):  # noqa: F811
    prompt = _prompt_with_cases(world, ("Say hello", {"must_contain": ["Quill"]}),
                                ("Greet Scout", {"must_contain": ["Scout"]}))
    run_id = _one_version_run(world, prompt)

    asyncio.run(runner.run_test(run_id, world.ws))

    run = _read(world, run_id)
    for result in run.results:
        assert result["draft"] == result["live"] and result["changed"] is False
    assert (run.cases_run, run.answers_changed, run.draft_passed, run.draft_failed, run.live_passed,
            run.live_failed) == (2, 0, 1, 1, 1, 1)
    assert failed_on(run, run.draft_version_id) == 1


def test_a_run_of_two_versions_still_asks_for_both_answers(world):  # noqa: F811
    from tests.test_prd294_us203_runner import _run

    prompt = _prompt_with_cases(world, ("Say hello", {"must_contain": ["Scout"]}))
    run_id = _run(world, prompt)

    asyncio.run(runner.run_test(run_id, world.ws))

    assert len([call for call in world.built if call["model"] == "model-a"]) == 2
