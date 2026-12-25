"""An agent run whose model fails after a tool changed something stops; it never starts from its beginning again.

A run that failed was started again with the original request and an empty history, so the email it had sent or the
ticket it had filed went out a second time. Now a run starts again only while every tool it called is known to only
read or to write the work's own notes, or was refused before it ran, and never after an answer the provider would give
again (a refused key, a removed model). The run's record lists the actions that worked: a platform tool that says it
failed is not one of them. A failed call that may have done some of its work first, to the platform or to an outside
app, is a person's to look at when a spending limit stops the run.

The runs here go through the real ``execute_with_prompt`` and tool loop, with a stand-in model and executor.
"""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest

from modules.agents.factory.run_calls import RunRestarts, only_reads, own_tool_result, refused_for_good
from modules.tools.execution.owner_reasons import OWNER_REASON, PLATFORM_FAILED, SENT_WRONG
from modules.tools.partner.answer import PARTNER_KEY
from modules.tools.untrusted_output import EXTERNAL_SOURCE_KEY, MCP_KEY
from services.budgets.stopped_work import OUTCOME_UNKNOWN, noting_calls, why_a_person_decides
from services.result_substance import NO_ANSWER_HEADER, STOPPED_HEADER, as_step_failure

WORKSPACE = "11111111-1111-1111-1111-111111111111"
AGENT_ID = 101
CREATE = ("platform_execute", {"action": "platform_create_task", "params": {"title": "Order the beans"}})
LIST = ("platform_execute", {"action": "platform_list_agents", "params": {}})
MODEL_DOWN = RuntimeError("the model did not answer in time")
KEY_REFUSED = RuntimeError("Error code: 401 - {'error': 'invalid key'}")


def _says(content="Here is the summary.", call=None):
    calls = [] if call is None else [
        {"id": "call-1", "type": "function", "function": {"name": call[0], "arguments": json.dumps(call[1])}}]
    return NS(content="" if call else content, tool_calls=calls, finish_reason="stop", model="stub-model",
              provider="stub", usage={"total_tokens": 3, "prompt_tokens": 2, "completion_tokens": 1})


class _Model:
    """Answers with each of ``script`` in turn, raising the ones that are errors."""

    def __init__(self, script):
        self.script, self.asked, self.config = list(script), 0, NS(model="stub-model")

    async def generate_response(self, messages, tools=None, **kwargs):
        answer = self.script[self.asked]
        self.asked += 1
        if isinstance(answer, BaseException):
            raise answer
        return answer


@pytest.fixture
def run(monkeypatch):
    """Runs one task on a scripted model: its result, the model and the calls its executor was given."""
    import modules.agents.factory.agent_factory as af

    async def _no_wait(_seconds):
        return None

    def _go(script, *, tool=None, max_retries=2):
        model, execute = _Model(script), tool or AsyncMock(return_value={"success": True})
        factory = af.AgentFactory.__new__(af.AgentFactory)
        factory.db_session, factory.active_agents, factory.logger = None, {}, logging.getLogger("agent-run")
        factory.active_agents[AGENT_ID] = af.AgentRuntime(
            agent_id=AGENT_ID, metadata=af.AgentMetadata(name="Scribe", agent_type="worker"), llm_manager=model,
            lifecycle_state=af.AgentLifecycle.ACTIVE, created_at=datetime.now(timezone.utc),
            tool_executor=NS(execute_tool=execute), workspace_id=WORKSPACE)
        result = asyncio.run(factory.execute_with_prompt(
            agent=AGENT_ID, prompt="Order the beans.", system_prompt="You are Scribe.", use_memory=False,
            max_retries=max_retries))
        return NS(result=result, asked=model.asked,
                  calls=[(call.kwargs["tool_name"], call.kwargs["parameters"]) for call in execute.await_args_list])

    schema = {"type": "function", "function": {"name": "platform_execute", "parameters": {}}}
    monkeypatch.setattr("modules.tools.tool_router.get_tools_for_agent_async",
                        AsyncMock(side_effect=lambda **kw: [dict(schema)]))
    monkeypatch.setattr(af.AgentFactory, "_platform_unfunded", lambda self, workspace_id: None)
    monkeypatch.setattr(asyncio, "sleep", _no_wait)
    return _go


# ── what a run had done decides whether it starts again ─────────────────────

def test_a_run_that_changed_something_stops_and_says_what_it_had_done(run):
    ran = run([_says(call=CREATE), MODEL_DOWN, _says(call=CREATE), _says()])
    assert ran.calls == [CREATE]
    assert ran.result["status"] == "error"
    assert "platform_create_task" in ran.result["error"] and "stopped part-way" in ran.result["error"]
    assert ran.result["stopped_part_way"] is True   # a Mission does not run its step again


@pytest.mark.parametrize("call", [
    LIST,
    ("platform_execute", {"action": "platform_field_query", "params": {"query": "beans"}}),
    ("platform_execute", {"action": "platform_field_inject", "params": {"key": "beans", "value": "two bags"}}),
])
def test_a_run_that_only_read_or_shared_its_notes_is_not_said_to_have_acted(run, call):
    ran = run([_says(call=call), MODEL_DOWN], max_retries=0)   # as a Mission runs its steps
    assert ran.calls == [call] and ran.result["status"] == "error"
    assert ran.result["stopped_part_way"] is False and "after 1 attempt:" in ran.result["error"]


@pytest.mark.parametrize("last, header", [
    ("", NO_ANSWER_HEADER),                                    # nothing written, and nothing when asked once more
    ("Let me try a more specific query:", STOPPED_HEADER),     # a step it announced and never took
])
@pytest.mark.parametrize("call, acted", [(CREATE, True), (LIST, False)])
def test_a_run_that_ended_without_an_answer_says_whether_it_had_acted(run, last, header, call, acted):
    ran = run([_says(call=call), _says(last), _says(last)], max_retries=0)
    assert ran.calls == [call] and ran.result["result"].startswith(header)
    step = as_step_failure(ran.result)   # what a Mission records: a failed attempt
    assert (step["status"], step["stopped_part_way"]) == ("error", acted)


def test_a_tool_that_raised_may_have_done_its_work_so_the_run_stops(run):
    ran = run([_says(call=CREATE), MODEL_DOWN, _says(call=CREATE), _says()],
              tool=AsyncMock(side_effect=TimeoutError("no answer")))
    assert ran.calls == [CREATE] and ran.result["status"] == "error"


def test_a_run_that_only_read_starts_again(run):
    ran = run([_says(call=LIST), MODEL_DOWN, _says(call=LIST), _says()])
    assert ran.calls == [LIST, LIST]
    assert ran.result["status"] == "success" and ran.result["execution"]["attempt"] == 2


@pytest.mark.parametrize("first", [MODEL_DOWN, _says("")])
def test_a_run_that_called_nothing_starts_again(run, first):
    ran = run([first, _says()])
    assert ran.asked == 2 and ran.result["status"] == "success"


# ── an answer a second try would get again ──────────────────────────────────

def test_a_refused_key_is_tried_once(run):
    ran = run([KEY_REFUSED, _says()])
    assert ran.asked == 1 and ran.result["status"] == "error"


def test_what_a_provider_says_again_is_read_through_its_cause():
    from core.llm.clients.openai_compatible_client import ProviderModelUnavailableError

    wrapped = RuntimeError("the call failed")
    wrapped.__cause__ = KEY_REFUSED
    refused = RuntimeError("no")
    refused.status_code = 404
    assert all(refused_for_good(error) for error in (wrapped, refused, ProviderModelUnavailableError("gone")))
    busy = RuntimeError("busy")
    busy.status_code = 429
    assert not any(refused_for_good(error) for error in (busy, MODEL_DOWN, None))


# ── the number of tries it says is the number it made ───────────────────────

@pytest.mark.parametrize("max_retries, tried, words", [(0, 1, "after 1 attempt:"), (2, 2, "after 2 attempts:")])
def test_the_error_counts_the_tries_that_were_made(run, max_retries, tried, words):
    ran = run([MODEL_DOWN] * 3, max_retries=max_retries)
    assert ran.asked == tried and words in ran.result["error"]


# ── which calls only read ───────────────────────────────────────────────────

@pytest.mark.parametrize("name, args, starts_again", [
    ("search_knowledge", {"query": "beans"}, True),
    ("memory", {"command": "view", "path": "/memories"}, True),
    ("memory", {"command": "create", "path": "/memories/a"}, False),
    (*LIST, True),
    (*CREATE, False),
    ("composio_execute", {"action": "GMAIL_FETCH_EMAILS", "params": {}}, False),
    ("platform_field_query", {"query": "beans"}, True),
    ("platform_field_inject", {"key": "beans", "value": "two bags"}, True),
    ("platform_ask_orchestrator", {"question": "Which beans?"}, True),
    ("platform_ask_human", {"question": "Which beans?"}, False),
    ("write_file", {"path": "a", "content": "b"}, False),
    ("http_request", {"url": "https://api.example.com"}, False),
])
def test_only_a_known_read_or_the_works_own_notes_let_a_run_start_again(name, args, starts_again):
    restarts = RunRestarts(2)
    restarts.note_call(name, args)
    restarts.failed(MODEL_DOWN)
    assert restarts.may_start_again() is starts_again


def test_an_action_nobody_registered_is_not_a_read():
    assert only_reads("platform_list_agents") and not only_reads("platform_no_such_action")


# ── a failed platform tool is a failed call ─────────────────────────────────

def test_an_action_that_failed_is_not_in_the_runs_record(run):
    refused = AsyncMock(return_value={"success": False, "error": "No such column"})
    assert run([_says(call=CREATE), _says()], tool=refused).result["execution"]["actions"] == []
    worked = run([_says(call=CREATE), _says()]).result["execution"]["actions"]
    assert "platform_create_task" in worked


FAILED = {"success": False, "error": "the command exited 1: no such branch"}
COMMAND = {"command": "git push && python3 notify.py"}


@pytest.mark.parametrize("name, args", [
    ("workspace_exec", COMMAND),
    ("platform_execute", {"action": "workspace_exec", "params": COMMAND}),
    ("execute_command", COMMAND),
    ("workspace_git", {"operation": "push"}),
    ("http_request", {"url": "https://api.example.com", "method": "POST"}),
    CREATE,
])
def test_a_call_that_failed_after_it_may_have_acted_is_a_persons_to_look_at(run, name, args):
    assert own_tool_result(name, args, FAILED)[OUTCOME_UNKNOWN] is True
    with noting_calls() as made:
        run([_says(call=(name, args)), _says()], tool=AsyncMock(return_value=FAILED))
    acted = args["action"] if name == "platform_execute" else name
    assert acted in why_a_person_decides(made, 0)


@pytest.mark.parametrize("name, args, answer", [
    (*LIST, FAILED),
    ("workspace_read_file", {"path": "a"}, FAILED),
    ("workspace_exec", COMMAND, {**FAILED, "requires_confirmation": True}),
    ("workspace_exec", COMMAND, {**FAILED, "permission_denied": True}),
    (*CREATE, {**FAILED, "rate_limited": True}),
    (*CREATE, {**FAILED, OWNER_REASON: SENT_WRONG}),
])
def test_a_failed_read_and_a_refusal_changed_nothing(run, name, args, answer):
    assert OUTCOME_UNKNOWN not in own_tool_result(name, args, answer)
    with noting_calls() as made:
        run([_says(call=(name, args)), _says()], tool=AsyncMock(return_value=answer))
    assert len(made) == 1 and why_a_person_decides(made, 0) is None


SEND = ("composio_execute", {"action": "GMAIL_SEND_EMAIL", "app_name": "GMAIL", "params": {}})
FROM_AN_APP = {**FAILED, EXTERNAL_SOURCE_KEY: "composio"}


@pytest.mark.parametrize("call, answer, action", [
    (SEND, FROM_AN_APP, "GMAIL_SEND_EMAIL"),
    (("mcp_shop_place_order", {}), {**FAILED, MCP_KEY: {"server": "shop", "tool": "place_order"}},
     "mcp_shop_place_order"),
    (("acme_place_order", {}), {**FAILED, PARTNER_KEY: {"pack": "acme", "tool": "place_order", "operation": None}},
     "acme_place_order"),
], ids=["an-app", "a-connector", "a-partner"])
def test_a_failed_call_to_an_outside_service_may_have_acted(run, call, answer, action):
    with noting_calls() as made:
        run([_says(call=call), _says()], tool=AsyncMock(return_value=answer))
    assert made == [{"action": action, "success": None}]
    assert action in why_a_person_decides(made, 0)


def test_an_app_call_that_waits_for_approval_changed_nothing(run):
    with noting_calls() as made:
        run([_says(call=SEND), _says()], tool=AsyncMock(return_value={**FROM_AN_APP, "requires_approval": True}))
    assert made == [{"action": "GMAIL_SEND_EMAIL", "success": False}]
    assert why_a_person_decides(made, 0) is None


REFUSED = {**FAILED, "requires_approval": True}


@pytest.mark.parametrize("answer, acted", [
    (REFUSED, False),
    ({**FAILED, "permission_denied": True}, False),
    ({**FAILED, OWNER_REASON: SENT_WRONG}, False),
    (FAILED, True),                                 # it may have done some of its work first
    ({"success": True}, True),
])
def test_a_change_that_was_refused_before_it_ran_is_not_something_the_run_did(run, answer, acted):
    ran = run([_says(call=CREATE), MODEL_DOWN], tool=AsyncMock(return_value=answer), max_retries=0)
    assert ran.calls == [CREATE] and ran.result["stopped_part_way"] is acted


def test_a_refusal_does_not_hide_the_same_action_done_before_it():
    restarts = RunRestarts(2)
    for answer in ({"success": True}, REFUSED):
        restarts.note_call(*CREATE)
        restarts.note_answer(*CREATE, answer)
    assert restarts.acted


def test_a_tool_that_failed_inside_is_not_a_refusal():
    answer = {**FAILED, OWNER_REASON: PLATFORM_FAILED}
    assert own_tool_result(*CREATE, answer)[OUTCOME_UNKNOWN] is True
    assert OUTCOME_UNKNOWN not in own_tool_result(*CREATE, {"success": True})


def test_an_app_action_called_with_no_parameters_reaches_the_executor(run):
    assert run([_says(call=("SLACK_LIST_ALL_CHANNELS", {})), _says()]).calls == [("SLACK_LIST_ALL_CHANNELS", {})]
