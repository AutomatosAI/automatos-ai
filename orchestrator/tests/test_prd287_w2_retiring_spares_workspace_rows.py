"""PRD-287 Wave 2: retiring a route never touches a row that belongs to a workspace, for every refresh.

A list says what the provider serves to the install; a workspace's own row (a model it named for itself) is
not the list's to retire. Every list retires through ``ProviderCatalogSync._deprecate_unlisted`` (Anthropic
sparing an alias of a listed id); each is driven here directly. The keyed lists and Bedrock
are driven through their whole refresh in their own files (``test_prd287_w2_lists_read_with_a_key``,
``test_prd287_w2_bedrock_own_list``).

The same holds for a price: Anthropic's back-fill of a row with no price writes the install's row only.

Real Postgres (CI): ``llm_models`` and a workspace row, rolled back with the test.
"""
from __future__ import annotations

from typing import Optional

import pytest
from sqlalchemy import text

from core.services import anthropic_catalog_sync
from core.services.provider_catalog_sync import ProviderCatalogSync

GONE = "vendor-287/gone"
KEPT = "vendor-287/kept"


def _route(db, provider: str, model_id: str, workspace_id: Optional[str] = None) -> None:
    db.execute(text(
        "INSERT INTO llm_models (provider, serving_provider, model_id, display_name, context_window, "
        "max_output_tokens, status, workspace_id) VALUES (:p, :p, :m, 'A route', 1000, 100, 'active', "
        "CAST(:w AS uuid))"), {"p": provider, "m": model_id, "w": workspace_id})


def _status(db, provider: str, model_id: str, workspace_id: Optional[str] = None) -> str:
    return db.execute(text(
        "SELECT status FROM llm_models WHERE serving_provider = :p AND model_id = :m "
        "AND workspace_id IS NOT DISTINCT FROM CAST(:w AS uuid)"),
        {"p": provider, "m": model_id, "w": workspace_id}).scalar_one()


@pytest.mark.parametrize("provider", ["openrouter", "nvidia"])
def test_the_catalogue_sync_retires_the_installs_unlisted_route_and_never_a_workspaces(
        db_session, seed_workspace, provider):
    workspace = seed_workspace()
    for owner in (None, workspace):
        _route(db_session, provider, GONE, owner)

    retired = ProviderCatalogSync(db_session)._deprecate_unlisted(provider, [KEPT])

    assert retired >= 1
    assert _status(db_session, provider, GONE) == "deprecated"
    assert _status(db_session, provider, GONE, workspace) == "active"


def test_the_anthropic_sync_retires_the_installs_unlisted_route_and_never_a_workspaces(db_session, seed_workspace):
    workspace = seed_workspace()
    for owner in (None, workspace):
        _route(db_session, "anthropic", "claude-287-gone", owner)

    # PRD-287 US-406: Anthropic retires through the catalogue's one door, sparing an alias of a listed id.
    retired = ProviderCatalogSync(db_session)._deprecate_unlisted(
        "anthropic", ["claude-287-kept"], spare=anthropic_catalog_sync.is_alias_of_listed)

    assert retired >= 1
    assert _status(db_session, "anthropic", "claude-287-gone") == "deprecated"
    assert _status(db_session, "anthropic", "claude-287-gone", workspace) == "active"


LIST_PRICED = "claude-opus-5-5-20991231"  # no row of its own anywhere; the price map prices it as claude-opus-5-5


def _input_price(db, provider: str, model_id: str, workspace_id: Optional[str] = None):
    return db.execute(text(
        "SELECT input_cost_per_1k_tokens FROM llm_models WHERE serving_provider = :p AND model_id = :m "
        "AND workspace_id IS NOT DISTINCT FROM CAST(:w AS uuid)"),
        {"p": provider, "m": model_id, "w": workspace_id}).scalar_one()


def test_the_anthropic_price_back_fill_prices_the_installs_row_and_never_a_workspaces(db_session, seed_workspace):
    workspace = seed_workspace()
    assert anthropic_catalog_sync.list_price(LIST_PRICED) is not None
    for owner in (None, workspace):
        _route(db_session, "anthropic", LIST_PRICED, owner)

    assert anthropic_catalog_sync.price_unpriced_row(db_session, LIST_PRICED) == 1
    assert _input_price(db_session, "anthropic", LIST_PRICED) is not None
    assert _input_price(db_session, "anthropic", LIST_PRICED, workspace) is None
