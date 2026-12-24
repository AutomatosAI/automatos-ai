"""The tool graph's kept answer is served only to a caller that asked the same question.

``rank_chains`` keeps its answer for five minutes. The action list asks for promoted actions too, the
tool router asks without them, and a caller may ask for admin actions. Each used to be able to get
the answer kept for another. No database, no Redis: the kept answers are a dict.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace as NS

import pytest

from modules.tools.discovery.graph_router import GraphRouter


class _Kept:
    def __init__(self):
        self.rows = {}

    def get(self, key):
        return self.rows.get(key)

    def setex(self, key, _seconds, value):
        self.rows[key] = value


class _Index:
    """Ranks one plain action, and the promoted and the admin one when they are asked for."""

    def __init__(self):
        self.asked = 0

    async def rank_actions(self, _query, *, exclude_admin, exclude_promoted, **_kwargs):
        self.asked += 1
        return [("plain", 0.9)] + ([] if exclude_promoted else [("promoted", 0.8)]) + (
            [] if exclude_admin else [("admin", 0.7)])


@pytest.fixture
def router(monkeypatch):
    made, kept = GraphRouter.__new__(GraphRouter), _Kept()
    made._semantic_index = _Index()
    monkeypatch.setattr(made, "_get_cache", lambda: NS(redis=kept))
    monkeypatch.setattr(made, "_expand_with_graph", lambda nodes, *_a: made._to_single_chains(nodes))
    monkeypatch.setattr(made, "_drop_ineligible_chains", lambda chains, *_a: chains)
    return made


def _names(router, **asked):
    chains = asyncio.run(router.rank_chains("send the report", workspace_id="ws-1", top_k=30, **asked))
    return [name for name, _score, _chain in chains]


def test_each_caller_gets_the_actions_it_asked_for(router):
    assert _names(router) == ["plain"]
    assert _names(router, exclude_promoted=False) == ["plain", "promoted"]
    assert _names(router, exclude_admin=False) == ["plain", "admin"]


def test_the_same_question_is_answered_from_what_was_kept(router):
    first, second = _names(router, exclude_promoted=False), _names(router, exclude_promoted=False)

    assert first == second == ["plain", "promoted"]
    assert router._semantic_index.asked == 1
