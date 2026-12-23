"""PRD-287 Wave 4, US-409 (D28): a model with no known price is not run on the install's key.

- Where the edition bills, a call on the install's key for a model the meter would book at nothing is
  refused before a client is built, with ``UnpricedModelError`` (a credit stop, ``model_unpriced``) and
  the sentence "<model> has no published price, so it cannot be paid with credits. Use a key of your own
  for <Provider>." (the install's administrator sets the keys where the install keeps them).
- "No known price" is the meter's own answer (``usage_tracker.resolve_price``): each of its sources
  counts (the route's row, another row of the id, OpenRouter's cache, the static maps); a row whose price
  is NULL does not; a provider that reports each call's cost (OpenRouter) or charges nothing (NVIDIA) is
  never refused and nothing is read for it.
- Not checked, and nothing read: a call on the workspace's own key, one where the edition does not bill,
  one tied to no workspace, and overhead.
- The answer is kept for ``PRICE_ANSWER_TTL_SECONDS``, priced or not; a price added shows within that time.
  A failed read refuses the call and is not kept.
- The read is the install's: a workspace's own priced deployment prices no other workspace's call, and
  every workspace shares one answer.

An in-memory SQLite database holds the catalogue; OpenRouter's cache is a dict here.
"""
from __future__ import annotations

from types import SimpleNamespace
from uuid import uuid4

import pytest

from config import config
from core.database import database
from core.llm import unpriced_call, usage_tracker
from core.llm.unpriced_call import PRICE_ANSWER_TTL_SECONDS, PriceCheckFailed, refuse_an_unpriced_call
from core.models.core import LLMModel
from services.credits.routing import MODEL_UNPRICED_CODE, UnpricedModelError, is_credit_stop
from tests.helpers_prd285_w1_own_server import sqlite_sessions

UNPRICED = "acme-unlisted-7b"      # in no row, no cache, no static map
ESTIMATED = "gpt-4o-acme-preview"  # priced by the static estimate map ("gpt-4o")
WORKSPACE = str(uuid4())
CUSTOMER_WORK = "orchestrator"
OVERHEAD = "digest"
SENTENCE = (f"{UNPRICED} has no published price, so it cannot be paid with credits. Use a key of your own "
            "for OpenAI.")


@pytest.fixture
def catalogue(monkeypatch):
    """Where the edition bills; the catalogue in SQLite, every read of it counted; OpenRouter's cache a dict."""
    monkeypatch.setattr(config, "AUTH_EDITION", "saas")
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", True)
    unpriced_call.forget_prices()
    sessions = sqlite_sessions()
    state = SimpleNamespace(reads=0, cache={}, now=1000.0, db=sessions())

    def _session():
        state.reads += 1
        return sessions()

    monkeypatch.setattr(database, "SessionLocal", _session)
    monkeypatch.setattr(usage_tracker, "_rate_from_openrouter_cache", lambda _db, model: state.cache.get(model))
    monkeypatch.setattr(unpriced_call, "_clock", lambda: state.now)
    yield state
    unpriced_call.forget_prices()
    state.db.close()


def _row(state, model_id: str, provider: str = "openai", price=0.002, workspace=None) -> None:
    state.db.add(LLMModel(provider=provider, serving_provider=provider, model_id=model_id, display_name=model_id,
                          context_window=8_000, max_output_tokens=1_000, input_cost_per_1k_tokens=price,
                          output_cost_per_1k_tokens=price, status="active", workspace_id=workspace))
    state.db.commit()


def _call(model: str, provider: str = "openai") -> SimpleNamespace:
    return SimpleNamespace(provider=SimpleNamespace(value=provider), model=model)


def _check(model: str, provider: str = "openai", *, workspace=WORKSPACE, is_byok=False, purpose=CUSTOMER_WORK):
    refuse_an_unpriced_call(_call(model, provider), workspace, is_byok, purpose)


def _meter_source(state, model: str, provider: str = "openai") -> str:
    return usage_tracker.resolve_price(state.db, model, provider, WORKSPACE, False)["source"]


# ── refused before a client is built, with the reason and the way out ───────


def test_a_call_on_the_installs_key_for_an_unpriced_model_is_refused_before_a_client_is_built(catalogue,
                                                                                           monkeypatch):
    from core.llm import LLMConfig, LLMProvider
    from core.llm.manager import LLMManager

    gated = []
    monkeypatch.setattr("services.credits.gate.before_platform_call", lambda **kw: gated.append(kw))
    monkeypatch.setattr(LLMManager, "_create_provider", staticmethod(lambda _c: pytest.fail("a client was built")))
    manager = LLMManager(config=LLMConfig(provider=LLMProvider.OPENAI, model=UNPRICED, api_key="sk-inst-1"),
                         workspace_id=WORKSPACE)

    with pytest.raises(UnpricedModelError) as refused:
        manager.generate_response_sync([{"role": "user", "content": "hi"}])

    assert str(refused.value) == SENTENCE
    assert refused.value.error_code == MODEL_UNPRICED_CODE and is_credit_stop(refused.value)
    assert gated == []


def test_where_the_install_keeps_the_keys_the_sentence_asks_for_none(catalogue, monkeypatch):
    monkeypatch.setattr(config, "WORKSPACE_KEYS_ALLOWED", False)
    with pytest.raises(UnpricedModelError) as refused:
        _check(UNPRICED)
    assert str(refused.value) == (f"{UNPRICED} has no published price, so it cannot be paid with credits. "
                                  "This install's administrator sets the keys.")


# ── no known price is the meter's own answer ────────────────────────────────


def _route_row(state):
    _row(state, "acme-route-1")
    return "acme-route-1"


def _other_route_row(state):
    _row(state, "acme-elsewhere-1", provider="openrouter")
    return "acme-elsewhere-1"


def _free_route_row(state):
    _row(state, "acme-free-1", price=0.0)
    return "acme-free-1"


def _catalogue_cache(state):
    state.cache["acme-cached-1"] = (0.001, 0.002)
    return "acme-cached-1"


def _static_map(_state):
    return ESTIMATED


@pytest.mark.parametrize("priced_by, source", [
    (_route_row, "route"), (_free_route_row, "route"), (_other_route_row, "model"),
    (_catalogue_cache, "catalogue"), (_static_map, "estimate"),
])
def test_every_source_the_meter_prices_from_counts(catalogue, priced_by, source):
    model = priced_by(catalogue)
    assert _meter_source(catalogue, model) == source
    _check(model)  # no refusal


def test_a_row_with_no_price_and_no_other_source_is_refused_as_the_meter_books_it_at_nothing(catalogue):
    _row(catalogue, UNPRICED, price=None)
    assert _meter_source(catalogue, UNPRICED) == "none"
    with pytest.raises(UnpricedModelError):
        _check(UNPRICED)


@pytest.mark.parametrize("provider", ["openrouter", "nvidia"], ids=["reports-its-cost", "charges-nothing"])
def test_a_provider_the_meter_books_without_a_price_is_never_refused_or_read(catalogue, provider):
    _check(UNPRICED, provider)
    assert catalogue.reads == 0


# ── what is not checked ─────────────────────────────────────────────────────


@pytest.mark.parametrize("edition, workspace, is_byok, purpose", [
    ("saas", WORKSPACE, True, CUSTOMER_WORK),   # the workspace's own key
    ("local", WORKSPACE, False, CUSTOMER_WORK),  # an edition that does not bill
    ("enterprise", WORKSPACE, False, CUSTOMER_WORK),
    ("saas", None, False, CUSTOMER_WORK),       # tied to no workspace
    ("saas", WORKSPACE, False, OVERHEAD),        # overhead, never charged
], ids=["own-key", "local", "enterprise", "no-workspace", "overhead"])
def test_a_call_credits_never_pay_for_is_not_checked(catalogue, monkeypatch, edition, workspace, is_byok, purpose):
    monkeypatch.setattr(config, "AUTH_EDITION", edition)
    _check(UNPRICED, workspace=workspace, is_byok=is_byok, purpose=purpose)
    assert catalogue.reads == 0


# ── the answer is kept for a short time ─────────────────────────────────────


def test_a_refusal_is_kept_no_longer_than_the_ttl_so_a_new_price_lets_the_model_run(catalogue):
    with pytest.raises(UnpricedModelError):
        _check(UNPRICED)
    _row(catalogue, UNPRICED)  # a refresh brings a price
    with pytest.raises(UnpricedModelError):
        _check(UNPRICED)  # still the kept answer
    assert catalogue.reads == 1

    catalogue.now += PRICE_ANSWER_TTL_SECONDS
    _check(UNPRICED)
    assert catalogue.reads == 2


def test_a_priced_answer_is_kept_and_read_once(catalogue):
    _row(catalogue, "acme-kept-1")
    for _ in range(3):
        _check("acme-kept-1")
    assert catalogue.reads == 1


def test_a_failed_read_refuses_the_call_and_is_not_kept(catalogue, monkeypatch):
    real = usage_tracker.resolve_price

    def _broken(*_args, **_kwargs):
        raise RuntimeError("database down")

    monkeypatch.setattr(usage_tracker, "resolve_price", _broken)
    with pytest.raises(PriceCheckFailed) as failed:
        _check(UNPRICED)
    assert str(failed.value) == f"Whether {UNPRICED} has a published price could not be checked just now. Try again."

    monkeypatch.setattr(usage_tracker, "resolve_price", real)
    _row(catalogue, UNPRICED)
    _check(UNPRICED)  # read again at once: the failure was not kept
    assert catalogue.reads == 2


# ── the read is the install's, the same for every workspace ─────────────────


def test_a_workspaces_own_priced_deployment_prices_no_other_workspaces_call(catalogue):
    named_by_another = uuid4()
    _row(catalogue, "acme-deployment", provider="azure", workspace=named_by_another)

    with pytest.raises(UnpricedModelError):
        _check("acme-deployment", "azure", workspace=str(uuid4()))
    with pytest.raises(UnpricedModelError):
        _check("acme-deployment", "azure", workspace=str(named_by_another))  # on the install's key
    assert catalogue.reads == 1  # one answer for every workspace
