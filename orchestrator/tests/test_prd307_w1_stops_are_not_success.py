"""PRD-307 Wave 1 (§10.3 item 6): a run the spending limit stopped is recorded as not done wherever it was started.

A scheduled task, a channel's message, a webhook, an app's trigger, a website visitor's chat and a watch's score.
A person of the workspace reads the limit's sentence; a visitor reads no figures. No database, no model.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from services.budgets.errors import (
    BUDGET_EXCEEDED_CODE, VISITOR_MESSAGE, BudgetExceededError)

SENTENCE = "This workspace reached its daily spending limit of $5.00. It resets at midnight UTC."
STOPPED = {"status": "failed", "result": "", "error": SENTENCE, "error_code": BUDGET_EXCEEDED_CODE}
ANSWERED = {"status": "success", "result": "Here is the digest."}
WS = str(uuid.uuid4())


@pytest.fixture
def the_run(monkeypatch):
    """Every agent run ends with ``the_run.result``."""
    import modules.agents.factory.agent_factory as factory_mod

    held = NS(result=STOPPED)

    class Factory:
        def __init__(self, db_session=None):
            pass

        async def execute_with_prompt(self, **_kwargs):
            return held.result

    monkeypatch.setattr(factory_mod, "AgentFactory", Factory)
    monkeypatch.setattr("services.cli_ticket_lane.is_cli_agent", lambda *_a: False)
    monkeypatch.setattr("core.security.workspace_scope.agent_in_workspace", lambda *_a: True)
    return held


# ── a scheduled task ────────────────────────────────────────────────────────

def _scheduled(monkeypatch, *, origin):
    """Run scheduled task 7; what the conversation was told, and what the row's ``last_error`` was set to."""
    import services.chat_messenger as messenger
    from services.scheduled_task_service import ScheduledTaskService

    told, db = [], MagicMock()
    monkeypatch.setattr(messenger, "deliver_background_message", lambda _db, **kw: told.append(kw["text"]))
    asyncio.run(ScheduledTaskService._trigger_agent_chat(
        workspace_id=WS, agent_id=1, message="do the thing", db=db, origin_chat_id=origin, task_id=7))
    errors = [made.args[1]["error"] for made in db.execute.call_args_list
              if len(made.args) > 1 and "last_error = :error" in str(made.args[0])]
    return told, errors


def test_a_scheduled_task_the_limit_stopped_is_not_done_and_its_conversation_hears_why(the_run, monkeypatch, caplog):
    with caplog.at_level(logging.INFO):
        told, errors = _scheduled(monkeypatch, origin=str(uuid.uuid4()))
    assert told == [f"This scheduled task was not done. {SENTENCE}"]
    assert errors == [SENTENCE]
    assert "completed task" not in caplog.text


def test_a_stopped_scheduled_task_with_no_conversation_still_keeps_why(the_run, monkeypatch):
    assert _scheduled(monkeypatch, origin=None) == ([], [SENTENCE])


def test_a_scheduled_task_that_ran_is_delivered_as_before(the_run, monkeypatch):
    the_run.result = ANSWERED
    assert _scheduled(monkeypatch, origin=str(uuid.uuid4())) == (["Here is the digest."], [])


@pytest.mark.parametrize("failure, reason", [
    ({"status": "error", "error": "The model did not answer in time."}, "The model did not answer in time."),
    ({"status": "failed", "result": ""}, "RUN_FAILED"),
])
def test_a_scheduled_task_that_failed_says_so_and_keeps_why(the_run, monkeypatch, caplog, failure, reason):
    from services.scheduled_task_steps import RUN_FAILED

    the_run.result, reason = failure, RUN_FAILED if reason == "RUN_FAILED" else reason
    with caplog.at_level(logging.INFO):
        told, errors = _scheduled(monkeypatch, origin=str(uuid.uuid4()))
    assert told == [f"This scheduled task did not finish. {reason}"] and errors == [reason]
    assert "completed task" not in caplog.text


# ── a channel's message ─────────────────────────────────────────────────────

def _channel_message(monkeypatch):
    """One message through a channel: what was sent back, and the channel's record of it."""
    import channels.ai_notice as ai_notice
    import channels.base as base
    import channels.primitive_heartbeat as heartbeat

    sent, beats = [], []

    class Till(base.BaseChannelAdapter):
        async def start(self): ...
        async def stop(self): ...
        async def test_connection(self): return {"ok": True, "detail": ""}

        async def send_message(self, _channel_id, text, **_kwargs):
            sent.append(text)
            return True

        def _to_envelope(self, _message):
            return NS(content="menu?", source="telegram", workspace_id=WS)

    monkeypatch.setattr(ai_notice, "notice_for", AsyncMock(return_value=ai_notice.ChannelNotice(key="k", text=None)))
    monkeypatch.setattr(ai_notice, "record_notice_sent", AsyncMock())
    monkeypatch.setattr(base, "record_channel_activity", lambda *_a: None)
    monkeypatch.setattr(heartbeat, "_emit_channels_primitive",
                        lambda _ws, *, success, detail="": beats.append((success, detail)))
    with patch("core.database.database.SessionLocal", return_value=MagicMock()), \
            patch("core.routing.engine.UniversalRouter.route", AsyncMock(return_value=NS(agent_id=1))):
        asyncio.run(Till("c-1", WS, {}).handle_message({"channel_id": "till", "text": "menu?"}))
    return sent, beats


def test_a_channel_says_it_cannot_answer_without_the_figures_and_records_why(the_run, monkeypatch):
    sent, beats = _channel_message(monkeypatch)
    assert sent == [VISITOR_MESSAGE]
    assert beats == [(False, f"spending_limit: {SENTENCE}")]


def test_a_channels_answer_is_sent_as_before(the_run, monkeypatch):
    the_run.result = ANSWERED
    assert _channel_message(monkeypatch) == (["Here is the digest."], [(True, "ok")])


# ── a webhook and an app's trigger ──────────────────────────────────────────

def test_a_webhook_answers_an_error_with_its_code_and_the_channel_hears_no_figures():
    from api.webhook_routing import how_it_ended
    from api.webhooks import _extract_response_text

    assert how_it_ended(STOPPED) == {"status": "error", "error": SENTENCE, "error_code": BUDGET_EXCEEDED_CODE}
    assert _extract_response_text(STOPPED) == VISITOR_MESSAGE
    assert how_it_ended(ANSWERED) == {"status": "completed"}
    assert _extract_response_text(ANSWERED) == "Here is the digest."


@pytest.mark.parametrize("result, completed", [(STOPPED, False), (ANSWERED, True)])
def test_a_trigger_the_limit_stopped_is_not_logged_as_completed(the_run, monkeypatch, caplog, result, completed):
    import api.composio as composio

    @contextmanager
    def session():
        yield MagicMock()

    the_run.result = result
    monkeypatch.setattr(composio, "get_db_session", session)
    with caplog.at_level(logging.INFO, logger=composio.logger.name):
        asyncio.run(composio._dispatch_agent(agent_id=1, content="new mail", metadata={}, workspace_id=WS))
    assert ("execution completed" in caplog.text) is completed
    assert ("did not do the trigger's work" in caplog.text) is not completed


# ── a website visitor's chat, and a watch's score ───────────────────────────

def test_a_visitor_reads_no_figures_and_a_person_of_the_workspace_reads_the_sentence():
    from consumers.chatbot.turn_errors import describe_turn_error
    from core.security.surface import WIDGET, turn_surface

    stop = BudgetExceededError(SENTENCE)
    ours = describe_turn_error(stop)
    with turn_surface(WIDGET):
        theirs = describe_turn_error(stop)
    assert (ours.code, str(ours.message)) == (BUDGET_EXCEEDED_CODE, SENTENCE)
    assert (theirs.code, str(theirs.message)) == (BUDGET_EXCEEDED_CODE, VISITOR_MESSAGE)


def test_a_watch_the_limit_stopped_has_no_score_and_is_asked_once():
    from modules.coordination.run_verdict import RunOutputBundle, RunVerdictService

    judge = NS(generate_response=AsyncMock(side_effect=BudgetExceededError(SENTENCE)))
    watch = NS(id=uuid.uuid4(), workspace_id=uuid.uuid4(), target_type="playbook_execution", target_id="e-1",
               title="Watch", success_criteria="A report", quality_threshold=0.8, created_by=None)
    bundle = RunOutputBundle(text="The report.", kind="playbook_execution", terminal_state="completed",
                             mechanics_reliability=1.0, executor_model="openai/gpt-4o-mini", empty=False)
    verdict = asyncio.run(RunVerdictService().score_run(None, watch, bundle=bundle, llm_factory=lambda *_a: judge))
    assert (verdict.score, verdict.judge_failed) == (None, True)
    assert judge.generate_response.await_count == 1
