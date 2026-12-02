"""PRD-287 Wave 2 (R8): where the edition bills, Anthropic's refresh adds no model it has no price to store for.

The price a row is given is the OpenRouter twin's, else the list price for that exact model
(``anthropic_catalog_sync.row_price``), each only when it is a usable price (``priced_routes.usable_price``).
The rule decides on the price the row will hold: an existing row with no price is given that price first, and
an existing row then holds what is stored. A model whose row would hold none gets no new row where the edition
bills; an existing row of it keeps its state and gets its facts, and its id (and an alias of it) is not
retired. Where the edition does not bill, nothing changes.

Driven as test_829 drives the refresh: Anthropic's Models API answered by an ``httpx.MockTransport``, the key
resolver stubbed, the cache and sync-job tables as temp tables on real Postgres (CI).
"""
from __future__ import annotations

import logging
from typing import Optional

import httpx
import pytest
from sqlalchemy import text

from core.services import anthropic_catalog_sync
from core.services.provider_catalog_sync import ProviderCatalogSync
from tests.test_829_anthropic_models_refresh_from_the_owners_key import _anthropic_answers, _model
from tests.test_prd287_w2_lists_read_with_a_key import billing

KEY = "sk-test-1"  # made up
BARE = "claude-haiku-287-9-20991231"  # no twin, no list price
BARE_ALIAS = "claude-haiku-287-9"  # an undated alias of BARE
LIST_PRICED = "claude-opus-5-5-20991231"  # no twin; the list price of claude-opus-5-5
TWINNED = "claude-opus-287-2"  # OpenRouter's anthropic/claude-opus-287.2
LISTED = [BARE, LIST_PRICED, TWINNED]


@pytest.fixture
def catalog(db_session, monkeypatch):
    """The real llm_models; the cache and sync-job tables as temp tables; no install lock; OpenRouter's twin
    of ``TWINNED`` in the cache."""
    from sqlalchemy.schema import CreateTable

    from core.llm import model_policy_install
    from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob

    for model in (OpenRouterModelCache, OpenRouterSyncJob):
        ddl = str(CreateTable(model.__table__).compile(dialect=db_session.bind.dialect))
        db_session.execute(text(ddl.replace("CREATE TABLE", "CREATE TEMP TABLE", 1)))
    db_session.add(OpenRouterModelCache(
        model_id="anthropic/claude-opus-287.2", display_name="Anthropic: Claude Opus 287.2", provider="anthropic",
        description="OpenRouter's words", prompt_cost=0.000005, completion_cost=0.000025, context_length=200_000,
        max_completion_tokens=64_000, supports_tools=True, supports_vision=True, status="active",
    ))
    db_session.flush()
    monkeypatch.setattr(model_policy_install, "current_install_policy", lambda: None)
    return db_session


def _refresh(catalog, monkeypatch, listed=LISTED) -> dict:
    """One refresh with the install's key, Anthropic listing ``listed``."""
    from core.llm import key_resolver

    monkeypatch.setattr(key_resolver, "resolve_provider_key", lambda db, provider, **_k: key_resolver.ResolvedKey(
        api_key=KEY, source="env", is_byok=False, provider=provider))
    page = {"data": [_model(model_id, f"Name of {model_id}") for model_id in listed], "has_more": False}
    _anthropic_answers(monkeypatch, lambda request: httpx.Response(200, json=page))
    return ProviderCatalogSync(catalog).sync("anthropic")


def _unpriced_route(db, model_id: str, status: str) -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status) VALUES ('anthropic', 'anthropic', :m, 'Old name', 0, 0, :s)"),
        {"m": model_id, "s": status})


def _row(db, model_id: str) -> Optional[dict]:
    row = db.execute(text(
        "SELECT status, display_name, input_cost_per_1k_tokens, output_cost_per_1k_tokens FROM llm_models "
        "WHERE serving_provider = 'anthropic' AND model_id = :m AND workspace_id IS NULL"),
        {"m": model_id}).mappings().first()
    return dict(row) if row else None


def test_the_price_a_row_would_hold_is_the_twins_else_the_list_price():
    assert anthropic_catalog_sync.list_price(LIST_PRICED) is not None
    assert anthropic_catalog_sync.list_price(BARE) is None


def test_where_the_edition_bills_a_model_with_no_price_to_store_adds_no_row(catalog, monkeypatch, caplog):
    billing(monkeypatch, True)

    with caplog.at_level(logging.INFO, logger=anthropic_catalog_sync.__name__):
        result = _refresh(catalog, monkeypatch)

    assert (result["models_synced"], result["left_out_unpriced"]) == (2, 1)
    assert _row(catalog, BARE) is None
    listed_price = anthropic_catalog_sync.list_price(LIST_PRICED)
    assert (_row(catalog, LIST_PRICED)["input_cost_per_1k_tokens"],
            _row(catalog, LIST_PRICED)["output_cost_per_1k_tokens"]) == pytest.approx(listed_price)
    assert _row(catalog, TWINNED)["input_cost_per_1k_tokens"] == pytest.approx(0.005)
    assert any("1 left out for want of a price" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("status", ["active", "deprecated", "inactive"])
def test_where_the_edition_bills_an_existing_unpriced_row_keeps_its_state_and_gets_its_facts(
        catalog, monkeypatch, status):
    billing(monkeypatch, True)
    _unpriced_route(catalog, BARE, status)

    _refresh(catalog, monkeypatch)

    row = _row(catalog, BARE)
    assert row["status"] == status and row["display_name"] == f"Name of {BARE}"
    assert row["input_cost_per_1k_tokens"] is None


def test_where_the_edition_bills_a_left_out_id_still_keeps_its_alias_from_retirement(catalog, monkeypatch):
    billing(monkeypatch, True)
    _unpriced_route(catalog, BARE_ALIAS, "active")
    _unpriced_route(catalog, "claude-instant-287-0", "active")  # listed by nobody

    result = _refresh(catalog, monkeypatch)

    assert _row(catalog, BARE_ALIAS)["status"] == "active"
    assert _row(catalog, "claude-instant-287-0")["status"] == "deprecated"
    assert result["deprecated"] >= 1


def test_where_the_edition_bills_a_list_with_nothing_priced_retires_nothing(catalog, monkeypatch):
    billing(monkeypatch, True)
    _unpriced_route(catalog, "claude-instant-287-0", "active")

    result = _refresh(catalog, monkeypatch, listed=[BARE])

    assert (result["models_synced"], result["left_out_unpriced"], result["deprecated"]) == (0, 1, 0)
    assert _row(catalog, "claude-instant-287-0")["status"] == "active"


def test_where_the_edition_does_not_bill_an_unpriced_model_is_added_as_today(catalog, monkeypatch):
    billing(monkeypatch, False)

    result = _refresh(catalog, monkeypatch)

    assert (result["models_synced"], result["left_out_unpriced"]) == (3, 0)
    assert _row(catalog, BARE)["status"] == "active" and _row(catalog, BARE)["input_cost_per_1k_tokens"] is None


FREE_TWINNED = "claude-sonnet-287-4"  # OpenRouter lists it at 0/0: no usable price, and no list price


def _free_twin(db) -> None:
    from core.models.openrouter_cache import OpenRouterModelCache

    db.add(OpenRouterModelCache(
        model_id=f"anthropic/{FREE_TWINNED}", display_name="Anthropic: Claude Sonnet 287.4", provider="anthropic",
        prompt_cost=0, completion_cost=0, context_length=200_000, max_completion_tokens=64_000, status="active",
    ))
    db.flush()


def _priced_route(db, model_id: str, status: str, price_in: float, price_out: float) -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status, input_cost_per_1k_tokens, output_cost_per_1k_tokens) "
        "VALUES ('anthropic', 'anthropic', :m, 'Old name', 0, 0, :s, :i, :o)"),
        {"m": model_id, "s": status, "i": price_in, "o": price_out})


def test_where_the_edition_bills_an_existing_unpriced_row_with_a_twin_is_given_the_twins_price(catalog, monkeypatch):
    billing(monkeypatch, True)
    _unpriced_route(catalog, TWINNED, "deprecated")

    result = _refresh(catalog, monkeypatch, listed=[TWINNED])

    row = _row(catalog, TWINNED)
    assert (result["models_synced"], result["left_out_unpriced"]) == (1, 0)
    assert row["status"] == "active"  # counted as priced, and the row holds that price
    assert (row["input_cost_per_1k_tokens"], row["output_cost_per_1k_tokens"]) == (
        pytest.approx(0.005), pytest.approx(0.025))


def test_where_the_edition_bills_a_twin_with_no_usable_price_and_no_list_price_leaves_the_row_unpriced(
        catalog, monkeypatch):
    billing(monkeypatch, True)
    _free_twin(catalog)
    _unpriced_route(catalog, FREE_TWINNED, "deprecated")

    result = _refresh(catalog, monkeypatch, listed=[FREE_TWINNED])

    row = _row(catalog, FREE_TWINNED)
    assert (result["models_synced"], result["left_out_unpriced"]) == (0, 1)
    assert row["status"] == "deprecated" and row["display_name"] == f"Name of {FREE_TWINNED}"  # facts only
    assert (row["input_cost_per_1k_tokens"], row["output_cost_per_1k_tokens"]) == (None, None)


def test_where_the_edition_bills_a_row_holding_an_explicit_zero_is_unpriced_whatever_the_twin(catalog, monkeypatch):
    billing(monkeypatch, True)
    _priced_route(catalog, TWINNED, "inactive", 0, 0)

    result = _refresh(catalog, monkeypatch, listed=[TWINNED])

    row = _row(catalog, TWINNED)
    assert (result["models_synced"], result["left_out_unpriced"]) == (0, 1)
    assert row["status"] == "inactive"  # the stored 0 stays, so the row is not counted as priced
    assert (row["input_cost_per_1k_tokens"], row["output_cost_per_1k_tokens"]) == (0, 0)


def test_where_the_edition_does_not_bill_a_new_row_from_a_twin_with_no_usable_price_starts_empty(
        catalog, monkeypatch):
    billing(monkeypatch, False)
    _free_twin(catalog)

    _refresh(catalog, monkeypatch, listed=[FREE_TWINNED])

    row = _row(catalog, FREE_TWINNED)
    assert row["status"] == "active"
    assert (row["input_cost_per_1k_tokens"], row["output_cost_per_1k_tokens"]) == (None, None)  # never 0


def test_a_twin_with_no_usable_price_gives_way_to_the_list_price():
    from types import SimpleNamespace

    free = SimpleNamespace(prompt_cost=0, completion_cost=0)
    assert anthropic_catalog_sync.twin_price(free) is None
    assert anthropic_catalog_sync.row_price(LIST_PRICED, free) == anthropic_catalog_sync.list_price(LIST_PRICED)
    assert anthropic_catalog_sync.row_price(BARE, free) is None
