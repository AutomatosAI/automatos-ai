"""PRD-287 Wave 1 (US-104): the catalogue keeps a model's facts from its source.

* An OpenRouter route copies ``input_modalities``, ``supports_json_mode`` and ``supports_reasoning`` from
  its cache row; an NVIDIA or Anthropic route that borrows from an OpenRouter cache row brings them
  along; a route with no source keeps them empty (NULL).
* The marketplace answer carries them, None where the row does not know.

Real Postgres where a row is written (``llm_models``; the cache and sync-job tables as temp tables, as
test_829 makes them); the provider lists and the key resolver are stubbed.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import text

from core.services.model_facts import facts_from_cache, facts_out
from core.services.provider_catalog_sync import ProviderCatalogSync

FACTS = {"input_modalities": ["text", "image", "file"], "supports_json_mode": True, "supports_reasoning": True}
EMPTY = {"input_modalities": None, "supports_json_mode": None, "supports_reasoning": None}


def _cached(model_id="moonshotai/kimi-prd287", **facts):
    return NS(model_id=model_id, provider=model_id.split("/")[0], display_name="Kimi PRD-287", description="d",
              context_length=262_144, max_completion_tokens=32_768, prompt_cost=0.000001, completion_cost=0.000002,
              supports_tools=True, supports_vision=True, supports_streaming=True, category="mid", tags=[],
              status="active", **facts)


# ── the values a sync writes ────────────────────────────────────────────────


def test_an_openrouter_projection_copies_the_facts_from_its_cache_row():
    assert {key: ProviderCatalogSync._values_from_cache(_cached(**FACTS))[key] for key in FACTS} == FACTS


def test_a_cache_row_that_says_nothing_gives_empty_facts_never_false():
    values = ProviderCatalogSync._values_from_cache(_cached(input_modalities=[], supports_json_mode=None))
    assert {key: values[key] for key in FACTS} == EMPTY


def test_an_nvidia_route_that_borrows_brings_the_facts_and_one_with_no_source_has_none():
    sync = ProviderCatalogSync(db=None)
    borrowed = sync._values_for_nvidia("moonshotai/kimi-prd287", _cached(**FACTS))
    assert {key: borrowed[key] for key in FACTS} == FACTS
    alone = sync._values_for_nvidia("nvidia/nemotron-prd287", None)
    assert not set(FACTS) & set(alone)  # nothing written: the row keeps NULL


def test_no_source_gives_no_facts_at_all():
    assert facts_from_cache(None) == {}


# ── on Postgres (CI) ────────────────────────────────────────────────────────


@pytest.fixture
def catalog(db_session):
    """The real llm_models; the cache and sync-job tables as temp tables (test_829's fixture)."""
    from sqlalchemy.schema import CreateTable

    from core.models.openrouter_cache import OpenRouterModelCache, OpenRouterSyncJob

    for model in (OpenRouterModelCache, OpenRouterSyncJob):
        ddl = str(CreateTable(model.__table__).compile(dialect=db_session.bind.dialect))
        db_session.execute(text(ddl.replace("CREATE TABLE", "CREATE TEMP TABLE", 1)))
    return db_session


def _cache(db, model_id, **facts):
    from core.models.openrouter_cache import OpenRouterModelCache

    db.add(OpenRouterModelCache(model_id=model_id, display_name=model_id, provider=model_id.split("/")[0],
                                prompt_cost=0.000003, completion_cost=0.000015, context_length=200_000,
                                max_completion_tokens=64_000, supports_tools=True, status="active", **facts))
    db.flush()


def _facts(db, serving_provider, model_id) -> dict:
    return dict(db.execute(text(
        "SELECT input_modalities, supports_json_mode, supports_reasoning FROM llm_models "
        "WHERE serving_provider = :p AND model_id = :m AND workspace_id IS NULL"),
        {"p": serving_provider, "m": model_id}).mappings().one())


def test_the_openrouter_projection_writes_the_facts(catalog):
    _cache(catalog, "moonshotai/kimi-prd287", **FACTS)

    ProviderCatalogSync(catalog).project_openrouter_cache()

    assert _facts(catalog, "openrouter", "moonshotai/kimi-prd287") == FACTS


def test_an_nvidia_route_with_no_source_keeps_empty_facts(catalog):
    sync = ProviderCatalogSync(catalog)
    sync._upsert_route("nvidia", "nvidia/nemotron-prd287", sync._values_for_nvidia("nvidia/nemotron-prd287", None))
    assert _facts(catalog, "nvidia", "nvidia/nemotron-prd287") == EMPTY


def _anthropic_lists(monkeypatch, *model_ids):
    from core.llm import key_resolver
    from core.services import anthropic_catalog_sync as acs

    monkeypatch.setattr(key_resolver, "resolve_provider_key", lambda db, provider, workspace_id=None, agent_name="":
                        key_resolver.ResolvedKey(api_key="sk-ant-prd287-example", source="byok", is_byok=True,
                                                 provider=provider))
    page = {"data": [{"type": "model", "id": m, "display_name": m} for m in model_ids], "has_more": False}
    real_client = httpx.Client
    monkeypatch.setattr(acs.httpx, "Client", lambda timeout=None: real_client(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=page)), timeout=timeout))


def test_an_anthropic_route_borrows_the_facts_from_its_openrouter_twin_new_or_not(catalog, monkeypatch):
    catalog.execute(text(  # an existing row: the twin's facts refresh it too
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status) VALUES ('anthropic', 'anthropic', 'claude-opus-287-1', 'Old', 1, 1, 'active')"))
    _cache(catalog, "anthropic/claude-opus-287.1", **FACTS)
    _cache(catalog, "anthropic/claude-opus-287.2", **FACTS)
    _anthropic_lists(monkeypatch, "claude-opus-287-1", "claude-opus-287-2", "claude-haiku-287-3")

    ProviderCatalogSync(catalog).sync("anthropic", workspace_id=uuid4())

    assert _facts(catalog, "anthropic", "claude-opus-287-1") == FACTS
    assert _facts(catalog, "anthropic", "claude-opus-287-2") == FACTS
    assert _facts(catalog, "anthropic", "claude-haiku-287-3") == EMPTY  # no twin: no source


# ── the marketplace answer ──────────────────────────────────────────────────


def _route(**facts):
    base = dict(
        id=1, provider="moonshotai", serving_provider="openrouter", model_id="moonshotai/kimi-prd287",
        display_name="Kimi PRD-287", model_family="kimi", description="d", context_window=262_144,
        max_output_tokens=32_768, input_cost_per_1k_tokens=0.001, output_cost_per_1k_tokens=0.002,
        capabilities={}, recommended_for=[], supports_functions=True, supports_vision=True,
        supports_streaming=True, status="active", sourcing="aggregator", category=None, tags=[],
        is_featured=False, is_default=False, is_suggested=False, requires_plan=None, install_count=0,
    )
    return NS(**{**base, **facts})


def test_the_answer_carries_the_facts_and_none_where_the_row_does_not_know():
    from api.llm_marketplace import _model_to_out

    known = _model_to_out(_route(**FACTS)).model_dump()
    assert {key: known[key] for key in FACTS} == FACTS
    unknown = _model_to_out(_route()).model_dump()  # a row written before the columns existed
    assert {key: unknown[key] for key in FACTS} == EMPTY
    assert facts_out(_route(input_modalities="text", supports_json_mode=0)) == {
        "input_modalities": None, "supports_json_mode": False, "supports_reasoning": None}


def test_the_catalogue_returns_the_facts(catalog, seed_workspace):
    from api.llm_marketplace import browse_catalog

    catalog.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status, input_modalities, supports_json_mode, supports_reasoning) VALUES "
        "('moonshotai', 'openrouter', 'moonshotai/kimi-prd287', 'Kimi PRD-287', 262144, 32768, 'active', "
        "CAST(:m AS jsonb), TRUE, TRUE)"), {"m": '["text", "image", "file"]'})

    answer = browse_catalog(
        provider="openrouter", vendor=None, category=None, price_tier=None, min_context=None, max_cost=None,
        capability=None, supports_tools=None, supports_vision=None, search="moonshotai/kimi-prd287",
        sort_by=None, limit=50, offset=0, ctx=NS(workspace_id=seed_workspace()), db=catalog,
    )
    (out,) = [model for model in answer.models if model.model_id == "moonshotai/kimi-prd287"]

    assert {key: getattr(out, key) for key in FACTS} == FACTS
