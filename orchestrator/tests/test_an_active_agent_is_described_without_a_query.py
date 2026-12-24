"""What an agent's runtime holds is read only when it is needed, and never by the process-long factory's session.

``get_agent_status`` read the database for an agent that was not running here. The routes ask a factory that lives as
long as the process, and nothing ended that read's transaction, so it held a connection. Its callers have the agent's
row already. An agent's connected apps were read when it was activated, before the first word of every new chat,
though only a run uses them: a run now reads them once, the first time.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import modules.agents.factory.agent_factory as af

AGENT_ID = 101
APPS = [{"provider": "Composio", "name": "GMAIL"}, {"provider": "Other", "name": "NOTES"}]


class _NoSession:
    def __getattr__(self, name):
        raise AssertionError(f"the factory's session was used: {name}")


def _factory():
    factory = af.AgentFactory.__new__(af.AgentFactory)
    factory.db_session, factory.active_agents, factory.logger = _NoSession(), {}, logging.getLogger("agent-status")
    return factory


def _runtime(**given):
    return af.AgentRuntime(
        agent_id=AGENT_ID, metadata=af.AgentMetadata(name="Scribe", agent_type="worker"), llm_manager=NS(),
        lifecycle_state=af.AgentLifecycle.ACTIVE, created_at=datetime.now(timezone.utc), **given)


def test_an_agent_that_does_not_run_here_is_inactive_and_nothing_is_read():
    assert asyncio.run(_factory().get_agent_status(AGENT_ID)) == {"status": "inactive", "runtime": None}


def test_a_run_reads_the_connected_apps_once(monkeypatch):
    read = AsyncMock(return_value=list(APPS))
    monkeypatch.setattr(af.AgentFactory, "_load_agent_tools", read)
    factory, runtime = _factory(), _runtime(tools=None)

    async def _two_runs():
        return [await factory._connected_apps(runtime), await factory._connected_apps(runtime)]

    assert asyncio.run(_two_runs()) == [APPS[:1], APPS[:1]]
    read.assert_awaited_once_with(AGENT_ID)


def test_activating_an_agent_does_not_read_its_connected_apps():
    assert "_load_agent_tools" not in inspect.getsource(af.AgentFactory.activate_agent)
