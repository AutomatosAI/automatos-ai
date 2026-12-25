"""The router follows the rules and triggers a person set up, not what it remembers or guesses.

* A routing rule or trigger subscription decides before the cache, so a rule added today is
  followed for a message the cache already holds an older answer for.
* A cached route to an agent that has been switched off since is not served.
* A trigger event runs only the agent subscribed to that very trigger; one that was switched
  off, or never subscribed, runs no other trigger's agent.

Real Postgres, in a transaction rolled back at the end; the semantic and LLM tiers are stubbed.
"""
from __future__ import annotations

import asyncio
import uuid
from unittest.mock import AsyncMock

import pytest

from core.models import Agent
from core.models.composio import ComposioEntity, TriggerSubscription
from core.models.routing import ChannelSource, RequestEnvelope, RoutingDecision, RoutingRule
from core.routing.engine import UniversalRouter
from tests import helpers_prd288_w1_modules as h


@pytest.fixture
def db(test_engine):
    session, finish = h.savepoint_session(test_engine)
    yield session
    finish()


class _Cache:
    """A routing cache that remembers one agent for every message."""

    def __init__(self, agent_id: int) -> None:
        self._agent_id = agent_id

    def get(self, workspace_id, content, source):
        return RoutingDecision(route_type="agent", agent_id=self._agent_id, confidence=0.9, cached=True)


def _agent(db, ws, name: str, status: str = "active") -> int:
    agent = Agent(name=name, agent_type="chatbot", description="", status=status, configuration={},
                  workspace_id=ws, created_by="test", owner_type="workspace", owner_id=str(ws))
    db.add(agent)
    db.flush()
    return agent.id


def _routed(db, envelope: RequestEnvelope, cache=None):
    router = UniversalRouter(db, cache=cache)
    router._tier2_5_semantic = AsyncMock(return_value=(None, []))
    router._tier2c_intent_classifier = lambda _envelope: None
    router._classify_with_llm = AsyncMock(return_value=None)
    return asyncio.run(router.route(envelope))


def _webhook(ws) -> RequestEnvelope:
    return RequestEnvelope(source=ChannelSource.WEBHOOK, content="invoice received", workspace_id=ws)


def test_a_rule_is_followed_before_an_older_cached_route(db):
    ws = h.workspace(db)
    before, now = _agent(db, ws, "Before"), _agent(db, ws, "Now")
    envelope = _webhook(ws)
    assert _routed(db, envelope, _Cache(before)).agent_id == before, "no rule: the cache answers"

    db.add(RoutingRule(workspace_id=ws, source_pattern=ChannelSource.WEBHOOK.value, target_agent_id=now))
    db.flush()

    decision = _routed(db, _webhook(ws), _Cache(before))
    assert (decision.agent_id, decision.cached) == (now, False)


def test_a_cached_route_to_an_agent_switched_off_since_is_not_served(db):
    ws = h.workspace(db)
    switched_off = _agent(db, ws, "Switched off", status="inactive")

    assert _routed(db, _webhook(ws), _Cache(switched_off)) is None


def _subscribe(db, entity_id: int, trigger_name: str, agent_id: int, is_active: bool = True) -> None:
    db.add(TriggerSubscription(entity_id=entity_id, trigger_name=trigger_name, agent_id=agent_id,
                               callback_url="https://example.invalid/hook", is_active=is_active))
    db.flush()


def _event(ws, trigger_name: str) -> RequestEnvelope:
    return RequestEnvelope(source=ChannelSource.JIRA_TRIGGER, content="PILOT-1 changed", workspace_id=ws,
                           metadata={"trigger_name": trigger_name})


def test_a_trigger_event_runs_only_the_agent_of_that_trigger(db):
    ws = h.workspace(db)
    entity = ComposioEntity(workspace_id=ws, composio_entity_id=f"test-{uuid.uuid4()}")
    db.add(entity)
    db.flush()
    new_issue, switched_off = _agent(db, ws, "New issues"), _agent(db, ws, "Comments")
    _subscribe(db, entity.id, "JIRA_NEW_ISSUE_TRIGGER", new_issue)
    _subscribe(db, entity.id, "JIRA_NEW_COMMENT_TRIGGER", switched_off, is_active=False)

    assert _routed(db, _event(ws, "JIRA_NEW_ISSUE_TRIGGER")).agent_id == new_issue
    assert _routed(db, _event(ws, "jira_new_issue_trigger")).agent_id == new_issue
    assert _routed(db, _event(ws, "JIRA_NEW_COMMENT_TRIGGER")) is None
    assert _routed(db, _event(ws, "JIRA_ISSUE_UPDATED_TRIGGER")) is None
