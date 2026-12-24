"""A routing rule made or deleted forgets the workspace's cached answers.

A cached answer is read before the keyword rules, so an answer kept from before the change would stand in the rule's
way until it expired. Every way of changing the rules forgets the workspace's cached answers, and no other's.
"""
from __future__ import annotations

import asyncio
import fnmatch
from types import SimpleNamespace as NS
from uuid import UUID

import pytest
from sqlalchemy import text

import api.routing as routing
from core.models.routing import ChannelSource, RoutingDecision
from core.routing import cache as cache_module
from modules.tools.discovery.handlers_routing import create_routing_rule

WORDS = "I'd like to book a table"


class _FakeRedis:
    """The few Redis calls the routing cache makes here, held in a dict."""

    def __init__(self) -> None:
        self.values = {}

    def get(self, key):
        return self.values.get(key)

    def setex(self, key, _ttl, value):
        self.values[key] = value

    def incr(self, key):
        self.values[key] = int(self.values.get(key, 0)) + 1

    def scan_iter(self, pattern):
        return [key for key in list(self.values) if fnmatch.fnmatchcase(key, pattern)]

    def delete(self, *keys):
        return len([self.values.pop(key) for key in keys if key in self.values])


@pytest.fixture
def cafe(db_session, seed_workspace, monkeypatch):
    fake = _FakeRedis()
    monkeypatch.setattr(cache_module.RoutingCache, "_get_redis", staticmethod(lambda: fake))
    cache = cache_module.RoutingCache(ttl_seconds=60)
    monkeypatch.setattr(cache_module, "_routing_cache", cache)
    ours, theirs = UUID(seed_workspace()), UUID(seed_workspace())
    agent_id = db_session.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status) "
                                       "VALUES ('Host', 'custom', CAST(:w AS uuid), 'active') RETURNING id"),
                                  {"w": str(ours)}).scalar()
    return NS(db=db_session, cache=cache, ours=ours, theirs=theirs, agent_id=agent_id, ctx=NS(workspace_id=ours))


def _both_cached(cafe) -> None:
    for workspace in (cafe.ours, cafe.theirs):
        cafe.cache.put(workspace, WORDS, ChannelSource.WEBHOOK, RoutingDecision(route_type="agent", agent_id=7))


def _still_cached(cafe) -> tuple:
    return tuple(cafe.cache.get(workspace, WORDS, ChannelSource.WEBHOOK) is not None
                 for workspace in (cafe.ours, cafe.theirs))


def _made_by_a_person(cafe) -> int:
    body = routing.CreateRuleRequest(intent_keywords=["booking"], target_agent_id=cafe.agent_id)
    return routing.create_rule(body=body, ctx=cafe.ctx, db=cafe.db)["id"]


def _made_by_an_agent(cafe) -> int:
    made = asyncio.run(create_routing_rule(cafe.db, cafe.ours, {
        "source_pattern": "webhook", "intent_keywords": ["booking"], "target_agent_id": cafe.agent_id}))
    return made["data"]["id"]


@pytest.mark.parametrize("make", [_made_by_a_person, _made_by_an_agent])
def test_a_new_rule_forgets_the_workspaces_cached_answers(cafe, make):
    _both_cached(cafe)
    assert make(cafe)
    assert _still_cached(cafe) == (False, True)


def test_a_deleted_rule_forgets_them_too(cafe):
    rule_id = _made_by_a_person(cafe)
    _both_cached(cafe)
    assert routing.delete_rule(rule_id=rule_id, ctx=cafe.ctx, db=cafe.db)["status"] == "deleted"
    assert _still_cached(cafe) == (False, True)
