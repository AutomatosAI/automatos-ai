"""A Playbook step's model calls (``api.recipe_model_calls``): each one's tokens count, and none holds a connection.

A step recorded the tokens of its last model call only, so a run went far past its cost ceiling: the turns of the
step's tools, the retries of an empty answer and the attempts that failed were never added. And the run kept its
database transaction open, with a connection of the pool, for as long as the model thought.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest
from sqlalchemy import text

from api import recipe_executor as rex
from api import recipe_model_calls as model_calls
from config import config
from core.models.core import RecipeExecution
from tests import test_f114_a_run_waiting_on_a_session_survives as f114
from tests.helpers_playbook_run import MONDAY_DISPATCH, done, run_playbook
from tests.test_f140_a_step_that_needs_you_stops_and_asks import _call, _Step

engine = f114.engine

ASKED = [{"role": "user", "content": "Count the stock."}]


def _said(content, tokens, tool_calls=None):
    return NS(content=content, tool_calls=tool_calls, usage={"total_tokens": tokens})


class _Model:
    def __init__(self, *answers, on_call=None):
        self.answers, self.on_call = list(answers), on_call

    async def generate_response(self, messages, tools):
        if self.on_call is not None:
            self.on_call()
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def _calls(model, spent, db=None):
    return model_calls.StepModelCalls(db, model, tokens_spent=spent, step_order=1, execution_id="exec-1")


@pytest.fixture
def one_retry_then(monkeypatch):
    """An empty answer is asked for once more, then put to the fallback model."""
    monkeypatch.setattr(type(config), "RECIPE_EMPTY_COMPLETION_RETRY_BUDGET", 1)
    monkeypatch.setattr(type(config), "RECIPE_EMPTY_COMPLETION_FALLBACK_MODEL", "fallback/model")
    monkeypatch.setattr(model_calls, "FIRST_BACKOFF_SECONDS", 0)

    def fallback(model):
        monkeypatch.setattr("core.llm.manager.create_llm_manager", lambda **kwargs: model)
    return fallback


# ── tokens ──────────────────────────────────────────────────────────────────

def test_the_retry_of_an_empty_answer_and_the_fallback_model_are_counted(one_retry_then):
    one_retry_then(_Model(_said("Twelve bags.", 50)))
    spent = []

    answer = asyncio.run(_calls(_Model(_said("", 100), _said(" ", 200)), spent).answer(ASKED, []))

    assert answer.content == "Twelve bags." and spent == [100, 200, 50]


def test_a_fallback_model_that_fails_too_leaves_the_empty_answer(one_retry_then):
    one_retry_then(_Model(RuntimeError("no such model")))
    spent = []

    answer = asyncio.run(_calls(_Model(_said("", 100), _said("", 200)), spent).answer(ASKED, []))

    assert answer.content == "" and spent == [100, 200]


def test_a_step_adds_up_every_turn_of_its_tools(monkeypatch):
    monkeypatch.setattr(model_calls, "tokens_of", lambda response: 700)
    step = _Step(monkeypatch, ([_call("platform_list_tasks", {})], ""), (None, "Three are open."))

    result = step.run()

    assert step.llm_calls == 2 and result["execution"]["tokens_used"] == 1400


ONE_STEP = [{**MONDAY_DISPATCH[0], "max_retries": 1}]


def test_an_attempt_that_failed_is_counted_with_the_one_that_worked(monkeypatch):
    refused = {"status": "error", "error": "refused", "execution": {"tokens_used": 400}}

    execution, _card = run_playbook(monkeypatch, outcomes=[refused, done("Sent.", tokens=600)], step_seconds=1,
                                    exec_config={}, steps=ONE_STEP)

    assert execution.step_results[0]["tokens_used"] == 1000
    assert execution.output_data["total_tokens"] == 1000


def test_an_attempt_that_raised_or_timed_out_is_counted_by_the_calls_it_made(monkeypatch):
    attempts = []

    def on_step(kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            kwargs["tokens_spent"].extend([150, 100])
            raise asyncio.TimeoutError

    execution, _card = run_playbook(monkeypatch, outcomes=[done("Sent.", tokens=600)], step_seconds=1,
                                    exec_config={}, steps=ONE_STEP, on_step=on_step)

    assert execution.step_results[0]["tokens_used"] == 850


def test_the_cost_ceiling_sees_what_the_failed_attempts_spent(monkeypatch):
    tokens = 100_000
    ceiling = rex._tokens_to_usd(tokens, None) * 2.5  # two steps of one attempt fit; step 1 took two attempts
    refused = {"status": "error", "error": "refused", "execution": {"tokens_used": tokens}}
    calls = []

    execution, _card = run_playbook(
        monkeypatch, outcomes=[refused, done("one", tokens=tokens), done("two", tokens=tokens)], step_seconds=1,
        exec_config={"cost_ceiling": ceiling}, steps=[ONE_STEP[0], MONDAY_DISPATCH[1]], calls=calls)

    assert [call["step_order"] for call in calls] == [1, 1]
    assert execution.status == "failed" and execution.error_message.startswith("Budget ceiling")


# ── the connection ──────────────────────────────────────────────────────────

def test_no_model_call_holds_the_runs_connection(new_session, one_retry_then):
    session = new_session()
    held = []

    def on_call():
        held.append(session.in_transaction())
        session.execute(text("SELECT 1"))  # what the step reads before its next call

    one_retry_then(_Model(_said("Twelve bags.", 1), on_call=on_call))
    session.query(RecipeExecution.status).first()  # the step asks whether its run was cancelled
    assert session.in_transaction()

    asyncio.run(_calls(_Model(_said("", 1), _said("", 1), on_call=on_call), [], db=session).answer(ASKED, []))

    assert held == [False, False, False]  # the call, its retry, the fallback


def test_a_command_before_a_step_runs_without_the_runs_connection(monkeypatch):
    happened = []

    class _Workspace:
        def __init__(self, workspace_id):
            pass

        async def exec_command(self, **kwargs):
            happened.append("command")
            return {"exit_code": 0, "stdout": "ok"}

    async def _checkout(*args):
        happened.append("checkout")

    monkeypatch.setattr("core.workspace_client.WorkspaceClient", _Workspace)
    monkeypatch.setattr(rex, "refresh_install_checkout", _checkout)
    monkeypatch.setattr(rex, "release_if_read_only", lambda db: happened.append("released"))

    run_playbook(monkeypatch, outcomes=[done("one")], step_seconds=1, exec_config={},
                 steps=[{**MONDAY_DISPATCH[0], "pre_exec": "make report"}])

    assert happened == ["released", "checkout", "command"]
