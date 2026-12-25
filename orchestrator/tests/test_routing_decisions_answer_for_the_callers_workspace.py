"""Routing decisions, their corrections and the routing cache's figures answer for
the caller's own workspace.

The decisions list holds the workspace's decisions only; a correction finds a
decision only in the workspace (another workspace's answers 404 like a missing one)
and names one of the workspace's agents; the cache figures count the workspace's
cached decisions, hits and misses. The router stores every decision with its
workspace, so a row stored without one belongs to no caller: it is neither listed
nor corrected.
"""
from __future__ import annotations

import fnmatch
from types import SimpleNamespace as NS
from uuid import UUID, uuid4

import pytest
from fastapi import HTTPException
from sqlalchemy import text


def _agent(db, ws, name):
    return db.execute(text("INSERT INTO agents (name, agent_type, workspace_id, status, configuration) "
                           "VALUES (:n, 'custom', CAST(:w AS uuid), 'active', CAST(:c AS json)) RETURNING id"),
                      {"n": name, "w": str(ws), "c": '{"runtime": "api"}'}).scalar()


def _decision(db, ws, source, agent_id):
    from core.models.routing import RoutingDecisionRecord

    row = RoutingDecisionRecord(request_id=uuid4(), envelope_hash="0" * 64, workspace_id=ws, source=source,
                                route_type="agent", agent_id=agent_id, confidence=0.9)
    db.add(row)
    db.flush()
    return row


@pytest.fixture
def cafes(db_session, seed_workspace):
    db = db_session
    ours, theirs = UUID(seed_workspace()), UUID(seed_workspace())
    source = f"test-{uuid4().hex[:8]}"
    our_agent, their_agent = _agent(db, ours, "Harbour Barista"), _agent(db, theirs, "Rival Barista")
    return NS(db=db, ours=ours, theirs=theirs, source=source, our_agent=our_agent, their_agent=their_agent,
              our_decision=_decision(db, ours, source, our_agent),
              their_decision=_decision(db, theirs, source, their_agent))


def _correct(cafes, decision, agent_id):
    import api.routing as routing

    body = routing.CorrectionRequest(request_id=decision.request_id, correct_agent_id=agent_id)
    return routing.record_correction(body=body, ctx=NS(workspace_id=cafes.ours), db=cafes.db)


def test_the_decisions_list_holds_only_the_callers_workspaces_decisions(cafes):
    import api.routing as routing

    listed = routing.list_decisions(source=cafes.source, agent_id=None, was_corrected=None, skip=0, limit=50,
                                    ctx=NS(workspace_id=cafes.ours), db=cafes.db)
    assert [d["request_id"] for d in listed] == [str(cafes.our_decision.request_id)]


def test_another_workspaces_decision_is_not_found_and_stays_uncorrected(cafes):
    with pytest.raises(HTTPException) as refused:
        _correct(cafes, cafes.their_decision, cafes.our_agent)
    assert (refused.value.status_code, refused.value.detail) == (404, "Routing decision not found")
    cafes.db.refresh(cafes.their_decision)
    assert cafes.their_decision.was_corrected is False


def test_a_correction_to_another_workspaces_agent_is_refused(cafes):
    with pytest.raises(HTTPException) as refused:
        _correct(cafes, cafes.our_decision, cafes.their_agent)
    assert (refused.value.status_code, refused.value.detail) == (
        400, "correct_agent_id is not an agent of this workspace")
    cafes.db.refresh(cafes.our_decision)
    assert cafes.our_decision.was_corrected is False


def test_a_correction_to_the_workspaces_own_agent_is_recorded(cafes):
    reply = _correct(cafes, cafes.our_decision, cafes.our_agent)
    assert reply["status"] == "corrected"
    cafes.db.refresh(cafes.our_decision)
    assert (cafes.our_decision.was_corrected, cafes.our_decision.corrected_agent_id) == (True, cafes.our_agent)


def test_a_decision_stored_without_a_workspace_is_neither_listed_nor_corrected(cafes):
    import api.routing as routing

    nobodys = _decision(cafes.db, None, cafes.source, None)
    listed = routing.list_decisions(source=cafes.source, agent_id=None, was_corrected=None, skip=0, limit=50,
                                    ctx=NS(workspace_id=cafes.ours), db=cafes.db)
    assert str(nobodys.request_id) not in [d["request_id"] for d in listed]
    with pytest.raises(HTTPException) as refused:
        _correct(cafes, nobodys, cafes.our_agent)
    assert refused.value.status_code == 404


class _FakeRedis:
    """The few Redis calls the routing cache makes, held in a dict."""

    def __init__(self):
        self.values = {}
        self.got = []  # the keys read one at a time
        self.many = []  # and those read together, a list per read

    def get(self, key):
        self.got.append(key)
        return self.values.get(key)

    def mget(self, keys):
        self.many.append(list(keys))
        return [self.values.get(key) for key in keys]

    def setex(self, key, _ttl, value):
        self.values[key] = value

    def incr(self, key):
        self.values[key] = int(self.values.get(key, 0)) + 1
        return self.values[key]

    def scan_iter(self, pattern, count=None):
        return [key for key in list(self.values) if fnmatch.fnmatchcase(key, pattern)]


def test_the_cache_figures_count_only_the_callers_workspace(monkeypatch):
    import api.routing as routing
    from core.models.routing import ChannelSource, RoutingDecision
    from core.routing import cache as cache_module

    fake = _FakeRedis()
    monkeypatch.setattr(cache_module.RoutingCache, "_get_redis", staticmethod(lambda: fake))
    cache = cache_module.RoutingCache(ttl_seconds=60)
    ours, theirs = uuid4(), uuid4()
    cache.put(ours, "what's on the menu?", ChannelSource.WEBHOOK, RoutingDecision(route_type="agent", agent_id=7))
    cache.put(theirs, "what's on the menu?", ChannelSource.WEBHOOK, RoutingDecision(route_type="agent", agent_id=99))
    assert cache.get(ours, "what's on the menu?", ChannelSource.WEBHOOK) is not None
    assert cache.get(theirs, "opening hours?", ChannelSource.WEBHOOK) is None
    monkeypatch.setattr(routing, "get_routing_cache", lambda: cache)

    stats = routing.get_cache_stats(ctx=NS(workspace_id=ours))

    assert stats == {"size": 1, "hits": 1, "misses": 0, "hit_rate": 1.0,
                     "top_routes": [{"agent_id": 7, "count": 1}]}


def test_the_cached_decisions_are_read_together_and_an_unreadable_one_names_no_agent(monkeypatch):
    from core.models.routing import ChannelSource, RoutingDecision
    from core.routing import cache as cache_module

    fake = _FakeRedis()
    monkeypatch.setattr(cache_module.RoutingCache, "_get_redis", staticmethod(lambda: fake))
    cache, ws = cache_module.RoutingCache(ttl_seconds=60), uuid4()
    for question, agent_id in (("menu?", 7), ("hours?", 7), ("prices?", 9)):
        cache.put(ws, question, ChannelSource.WEBHOOK, RoutingDecision(route_type="agent", agent_id=agent_id))
    decisions = sorted(fake.values)
    broken = f"{decisions[0].rsplit(':', 1)[0]}:broken"
    fake.values[broken] = "not a decision"
    fake.got.clear()

    stats = cache.stats(ws)

    assert (stats["size"], stats["top_routes"]) == (4, [{"agent_id": 7, "count": 2}, {"agent_id": 9, "count": 1}])
    assert [sorted(keys) for keys in fake.many] == [sorted([*decisions, broken])]
    assert not set(fake.got) & {*decisions, broken}
