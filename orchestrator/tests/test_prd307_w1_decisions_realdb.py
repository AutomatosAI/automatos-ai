"""PRD-307 Wave 1 (§10.3): the decision engine's paid calls stand behind the workspace's spending limit too.

``TypeSafeDecisionClient`` calls its provider itself, without ``LLMManager``. At the limit it makes no call, books no
row and answers None, which its callers read as "the engine is off". On the real database; the provider is stood in for.
"""
from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from types import SimpleNamespace as NS

import httpx
import pytest

import core.llm.decisions.typesafe_client as typesafe
from config import config
from core import best_effort
from core.llm.decisions.questions import Noul
from services.budgets import store
from tests import helpers_prd307 as h

ANSWER = {"model": "jev-1.13.0", "answers": {"urgent": {"type": "noul", "noul": 0.2}},
          "usage": {"input_tokens": 1_000, "output_tokens": 5}}


@pytest.fixture(scope="module")
def engine():
    eng = h.database_engine()
    yield eng
    eng.dispose()


@pytest.fixture
def ws(new_session, monkeypatch):
    h.known_price(monkeypatch)
    h.notices_sent(monkeypatch)
    h.start_again()
    made = h.make_workspace(new_session)
    yield made
    h.drop_workspace(new_session, made)


@pytest.fixture
def asked(monkeypatch):
    """Every request the provider was sent. A token read costs a tenth of a cent, so the answer costs $1."""
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(200, json=ANSWER)

    monkeypatch.setattr(typesafe, "resolve_api_key", lambda _provider: "made-up-key")
    monkeypatch.setattr(config, "DECISION_ENGINE_USD_PER_MTOK_IN", 1_000.0)
    return NS(sent=sent, transport=httpx.MockTransport(handler))


def _decide(ws, asked):
    client = typesafe.TypeSafeDecisionClient(
        provider="typesafe", client_factory=lambda: httpx.AsyncClient(transport=asked.transport))
    try:
        return asyncio.run(client.decide(state="The oven is out", questions={"urgent": Noul("Urgent?")},
                                         workspace_id=ws))
    finally:
        assert best_effort.drain(h.SETTLED_SECONDS)


def test_at_the_limit_no_decision_is_asked_for_and_none_is_booked(new_session, ws, asked):
    h.at_the_limit(new_session, ws)
    assert _decide(ws, asked) is None
    assert asked.sent == [] and h.usage_rows(new_session, ws) == 0 and h.reservations(new_session, ws) == 0


def test_under_the_limit_it_is_made_booked_and_its_reservation_given_back(new_session, ws, asked):
    h.set_limit(new_session, ws, daily=1)
    assert _decide(ws, asked) is not None
    assert len(asked.sent) == 1 and h.usage_rows(new_session, ws) == 1
    assert h.spent(new_session, ws) == 1 and h.reservations(new_session, ws) == 0
    assert _decide(ws, asked) is None and len(asked.sent) == 1, "its cost counts, so the next one is refused"


def test_it_does_not_wait_for_the_calls_under_way(new_session, ws, asked):
    h.set_limit(new_session, ws, daily=1)
    s = new_session()
    store.reserve(s, ws, Decimal(1), 600)
    s.commit()
    s.close()
    began = time.monotonic()
    assert _decide(ws, asked) is None
    assert asked.sent == [] and time.monotonic() - began < 10
