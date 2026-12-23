"""PRD-307 §4.3: which cases have drifted (a model changed behind its name: same words, an answer that now fails),
what the ticket says of them, and the weekly schedule. Pure."""
from __future__ import annotations

import asyncio
import uuid
from types import SimpleNamespace as NS

import pytest

from config import config
from core.jobs import worker
from core.services.prompt_route_check import route_key
from core.services.prompt_retest_ticket import FAILED_CASES_LISTED, FailedCase
from core.services.prompt_test_checks import JUDGE_NOT_ASKED, UNREADABLE_JUDGE
from services import prompt_drift, prompt_drift_ticket, scheduler_boot

WORDS, OTHER = uuid.uuid4(), uuid.uuid4()  # the version in use, and another one
WHY = "The answer does not contain “short”."


def _answer(passed, *, error=None, why=WHY, text="short"):
    check = {"check": "must_contain", "text": text, "passed": passed, "why": None if passed else why}
    return {"answer": "x", "tool_calls": [], "passed": passed and error is None, "error": error,
            "checks": [] if error else [check]}


def _entry(answer, case_id="c1", name="Greets", asks="Hello", live=None):
    return {"case_id": case_id, "name": name, "input": {"message": asks}, "draft": answer, "live": live or answer,
            "changed": False}


def _run(*entries, draft=WORDS, live=WORDS):
    return NS(id=uuid.uuid4(), draft_version_id=draft, live_version_id=live, results=list(entries),
              cases_run=len(entries), route_service="orchestrator", route_provider="openai", route_model="model-a")


def _names(found):
    return [case.name for case, _run_before in found]


def test_a_case_that_passed_last_time_and_fails_now_has_drifted():
    before = _run(_entry(_answer(True)))
    [(case, passed_in)] = prompt_drift_ticket.drifted_cases(_run(_entry(_answer(False))), [before])
    assert (case, passed_in) == (FailedCase("Greets", WHY), before)


@pytest.mark.parametrize("now, before", [
    (_entry(_answer(False)), []),                                                      # nothing to compare with
    (_entry(_answer(True)), [_run(_entry(_answer(True)))]),                            # still passes
    (_entry(_answer(False)), [_run(_entry(_answer(False))), _run(_entry(_answer(True)))]),  # it failed last time too
    (_entry(_answer(False)), [_run(_entry(_answer(True), case_id="c2"))]),             # another case
    (_entry(_answer(False), asks="Goodbye"), [_run(_entry(_answer(True)))]),           # its input was edited since
    (_entry(_answer(False, text="kind")), [_run(_entry(_answer(True)))]),              # its check was edited since
    (_entry(_answer(False, error="The model did not answer.")), [_run(_entry(_answer(True)))]),
    (_entry(_answer(False, why=JUDGE_NOT_ASKED)), [_run(_entry(_answer(True)))]),
    (_entry(_answer(False, why=UNREADABLE_JUDGE)), [_run(_entry(_answer(True)))]),
])
def test_what_says_nothing_about_the_words_is_not_drift(now, before):
    assert prompt_drift_ticket.drifted_cases(_run(now), before) == []


def test_an_answer_that_never_came_is_passed_over_for_the_one_before_it():
    broken, passed = _run(_entry(_answer(False, error="It timed out."))), _run(_entry(_answer(True)))
    assert _names(prompt_drift_ticket.drifted_cases(_run(_entry(_answer(False))), [broken, passed])) == ["Greets"]


def test_a_failed_text_check_beside_a_broken_judge_still_counts_as_drift():
    from core.services.prompt_answers import CUT_OFF_WHY

    assert not hasattr(prompt_drift_ticket, "_answered")
    both = {
        "answer": "hello", "tool_calls": [], "passed": False, "error": None,
        "checks": [
            {"check": "must_contain", "text": "short", "passed": False, "why": WHY},
            {"check": "expectation", "text": "be concise", "passed": False, "why": JUDGE_NOT_ASKED},
        ],
    }
    before = _run(_entry({
        "answer": "short", "tool_calls": [], "passed": True, "error": None,
        "checks": [
            {"check": "must_contain", "text": "short", "passed": True, "why": None},
            {"check": "expectation", "text": "be concise", "passed": True, "why": "concise"},
        ],
    }))
    [(case, _)] = prompt_drift_ticket.drifted_cases(_run(_entry(both)), [before])
    assert case == FailedCase("Greets", WHY)

    cut = {**_answer(True), "cut": True}
    [(cut_case, _)] = prompt_drift_ticket.drifted_cases(_run(_entry(cut)), [_run(_entry(_answer(True)))])
    assert cut_case == FailedCase("Greets", CUT_OFF_WHY)


def test_an_earlier_test_counts_on_the_side_these_words_were_on():
    as_live = _run(_entry(_answer(False), live=_answer(True)), draft=OTHER, live=WORDS)
    as_draft = _run(_entry(_answer(True), live=_answer(False)), draft=WORDS, live=OTHER)
    for before in (as_live, as_draft):
        assert _names(prompt_drift_ticket.drifted_cases(_run(_entry(_answer(False))), [before])) == ["Greets"]
    failed_as_live = _run(_entry(_answer(True), live=_answer(False)), draft=OTHER, live=WORDS)
    assert prompt_drift_ticket.drifted_cases(_run(_entry(_answer(False))), [failed_as_live]) == []


def _drifted(count=1, before="model-a"):
    return prompt_drift_ticket.DriftedPrompt(
        key="agent_persona:7", name="Ada’s persona", link="/agents/7/persona", run_id=uuid.uuid4(), cases_run=30,
        model=route_key("orchestrator", "openai", "model-a"), model_before=route_key("orchestrator", "openai", before),
        cases=tuple(FailedCase(f"Case {n}", WHY) for n in range(count)))


def test_the_ticket_names_the_prompt_the_cases_and_the_model_and_changes_nothing():
    drifted = _drifted()
    assert prompt_drift_ticket.ticket_title(drifted) == "“Ada’s persona” fails test cases it used to pass"
    said = prompt_drift_ticket.ticket_text(drifted)
    for words in ("30 test cases", f"- Case 0: {WHY}", "Model: model-a (openai), as before.", "Nothing has changed",
                  "/agents/7/persona"):
        assert words in said
    assert "When the cases passed it was model-b (openai)." in prompt_drift_ticket.ticket_text(_drifted(before="model-b"))
    many = prompt_drift_ticket.ticket_text(_drifted(count=FAILED_CASES_LISTED + 3))
    assert "- and 3 more" in many and f"Case {FAILED_CASES_LISTED}:" not in many


def test_the_sweep_is_weekly_and_only_where_the_install_turned_it_on(monkeypatch):
    declared = []
    monkeypatch.setattr("core.jobs.schedules.schedule", lambda *args, **kwargs: declared.append(args))
    asyncio.run(prompt_drift.get_prompt_drift_scheduler().start("the scheduler"))
    [(scheduler, kind, _platform, trigger)] = declared
    assert (scheduler, kind) == ("the scheduler", prompt_drift.SWEEP_KIND)
    assert "day_of_week='mon'" in str(trigger)
    assert config.PROMPT_EVAL_DRIFT_SWEEP_ENABLED is False
    assert ("PROMPT_EVAL_DRIFT_SWEEP_ENABLED", "PromptDriftScheduler", "services.prompt_drift",
            "get_prompt_drift_scheduler") in scheduler_boot._BEFORE_SCHEDULED_TASKS
    assert {"services.prompt_drift", "services.workspace_prompts.runner"} <= set(worker.HANDLER_MODULES)


@pytest.mark.parametrize("job", [prompt_drift.run_check_job, prompt_drift.run_verdict_job])
def test_a_job_that_names_nothing_does_nothing(job, monkeypatch):
    monkeypatch.setattr("core.jobs.worker.on_own_session", lambda *args: pytest.fail("it opened a session"))
    asyncio.run(job(NS(id=1, payload={"source": "elsewhere"}, workspace_id=None)))
    asyncio.run(job(NS(id=1, payload=None, workspace_id=None)))
