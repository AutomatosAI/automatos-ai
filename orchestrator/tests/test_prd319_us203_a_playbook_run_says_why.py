"""PRD-319 US-203, on the real path: what a failed Playbook run and agent run store when the provider refuses.

The run's step caught the error and turned it to text before ``plain_failure`` saw it, so a refused key read as
an unnamed refusal and the step kept the provider's own words. Here the real OpenRouter client raises the real
``openai`` error from a stubbed transport, inside a real run.
"""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

from config import config
from tests import test_f116_a_cancelled_run_stops_its_sessions as f116
from tests import test_f270_a_step_with_no_agent_is_refused_before_it_runs as f270

engine = f116.engine
workspace = f116.workspace

# The openai SDK sends through httpx2 where it is installed, else httpx.
HTTP_LIBRARIES = [name for name in ("httpx", "httpx2") if importlib.util.find_spec(name)]
SECRET = "User not found. user_2abcDEF1234567"
KEY_ADVICE = "Check the provider's key in Settings, then run it again."
SAID = {
    401: f"OpenRouter rejected its API key (HTTP 401), so this stopped. {KEY_ADVICE}",
    403: f"OpenRouter rejected its API key (HTTP 403), so this stopped. {KEY_ADVICE}",
    429: "Run it again in a minute.",
    500: ("OpenRouter had a problem on its side (HTTP 500), so this stopped. "
          "Nothing needs changing on your side; run it again in a minute."),
}


def _stub(monkeypatch, http, answer):
    """``http``'s real transports answer for OpenRouter and reach nothing else outside this machine's network."""
    send, send_async = http.HTTPTransport.handle_request, http.AsyncHTTPTransport.handle_async_request

    def _answer(request):
        if request.url.host != "openrouter.ai":
            raise http.ConnectError(f"no outside calls from a test: {request.url.host}", request=request)
        answer.calls += 1
        return http.Response(answer.status, request=request, headers={"x-should-retry": "false"},
                             json={"error": {"message": SECRET, "code": answer.status}})

    def _local(request):
        return "." not in request.url.host or request.url.host == "127.0.0.1"

    def _transport(self, request):
        return send(self, request) if _local(request) else _answer(request)

    async def _transport_async(self, request):
        return await send_async(self, request) if _local(request) else _answer(request)

    monkeypatch.setattr(http.HTTPTransport, "handle_request", _transport)
    monkeypatch.setattr(http.AsyncHTTPTransport, "handle_async_request", _transport_async)


@pytest.fixture
def provider(monkeypatch, new_session):
    """OpenRouter answering ``status`` to every model call, and an agent keyed to it."""
    from modules.agents.factory.agent_factory import AgentFactory

    answer = NS(status=401, calls=0)
    for name in HTTP_LIBRARIES:
        _stub(monkeypatch, importlib.import_module(name), answer)

    async def _key(self, llm_config_dict, agent_name, workspace_id):
        return "openrouter", "openai/gpt-4o-mini", NS(provider="openrouter", api_key="sk-or-test", base_url=None, is_byok=True)

    monkeypatch.setattr(AgentFactory, "_activation_key", _key)
    # The throwaway database has no system settings; nothing here depends on their values.
    monkeypatch.setattr(type(config), "_required_int_setting", lambda self, category, key: 3)
    return answer


@pytest.fixture
def analyst(workspace, new_session):
    s = new_session()
    agent = s.execute(
        text("INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
             "VALUES ('Analyst', 'custom', CAST(:w AS uuid), 'active', CAST('{}' AS json)) RETURNING id"),
        {"w": workspace}).scalar()
    s.commit()
    yield agent
    s = new_session.sweep()
    for table in ("llm_usage", "agents"):
        s.execute(text(f"DELETE FROM {table} WHERE workspace_id = CAST(:w AS uuid)"), {"w": workspace})  # noqa: S608
    s.commit()


@pytest.fixture
def real_run(monkeypatch, new_session, engine):
    """The run as it is, on this Postgres; only the bell, the report, the watch and the heartbeat are quiet."""
    from api import recipe_executor as rex
    from core.models.openrouter_cache import OpenRouterModelCache
    from core.models.sites import Site
    from services import playbook_engine_heartbeat

    # A step reads these, and CI's schema (scripts/init_test_db.py) may not have them: the failed read
    # would end the step's transaction before the model is ever called.
    for model in (OpenRouterModelCache, Site):
        model.__table__.create(engine, checkfirst=True)

    async def _nothing(*args, **kwargs):
        return None

    monkeypatch.setattr(rex, "SessionLocal", new_session)
    monkeypatch.setattr(rex, "_dispatch_playbook_event", _nothing)
    monkeypatch.setattr(rex, "_auto_create_playbook_report", _nothing)
    monkeypatch.setattr(rex, "_ingest_playbook_terminal_watch", lambda *a, **k: None)
    monkeypatch.setattr(playbook_engine_heartbeat, "_emit_playbooks_primitive", lambda *a, **k: None)


@pytest.mark.parametrize("status", [401, 403, 429, 500])
def test_a_failed_run_and_its_step_store_the_reason_not_the_providers_words(
    status, workspace, new_session, provider, analyst, real_run,
):
    provider.status = status
    steps = [{"step_id": "s1", "order": 1, "agent_id": analyst, "prompt_template": "Draft the welcome email.",
              "max_retries": 0}]
    pb = f270._a_timers_run(new_session, workspace, steps)

    f270._launched(pb, workspace)

    run = new_session().execute(
        text("SELECT status, error_message, step_results FROM recipe_executions WHERE execution_id = :e"),
        {"e": pb.run}).first()
    assert provider.calls, "the step never reached the provider"
    step_error = run.step_results[0]["error"]
    assert run.status == "failed" and SAID[status] in step_error, step_error
    assert run.error_message == f"Step 1 failed: {step_error}", run.error_message
    for stored in (run.error_message, step_error):
        assert SECRET not in stored and "user_" not in stored and "Error code" not in stored, stored


@pytest.mark.parametrize("status", [401, 429])
def test_an_agents_run_answers_the_reason_a_ticket_and_a_mission_step_store(
    status, workspace, new_session, provider, analyst,
):
    """``execute_with_prompt``'s ``error`` is what the board ticket and the Mission's task keep."""
    from modules.agents.factory.agent_factory import AgentFactory

    provider.status = status
    result = asyncio.run(AgentFactory(db_session=new_session()).execute_with_prompt(
        agent=analyst, prompt="Draft the welcome email.", max_retries=1, use_memory=False,
        context={"workspace_id": UUID(workspace).hex},
    ))

    assert provider.calls and result["status"] == "error", result
    assert SAID[status] in result["error"] and SECRET not in result["error"], result["error"]
