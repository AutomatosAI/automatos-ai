"""Where the edition bills, a list refresh adds no model it has no price to store for (PRD-287 R8).

One rule for the refreshes that can list a model with no price (the four keyed lists, Bedrock's own list):

- **The edition bills** (``editions.current().billing``, the predicate the credits gate and
  ``services.provider_access`` read): a listed model the refresh has no price to store for (no input and no
  output price in what it would write; an explicit 0 is a price) gets no new row. An existing row of that
  route has its facts refreshed and keeps its state where it holds no price: never activated, never
  deactivated. A row that holds a price takes the state the refresh writes, as before.
- **The edition does not bill:** nothing changes; the model is added with its price empty.

A model left out this way was still listed by the provider: the caller keeps its id among those that protect a
route from retirement, and does not count it as stored. An existing row is never removed by this rule.
"""
from __future__ import annotations

from typing import Any, Dict

PRICE_FIELDS = ("input_cost_per_1k_tokens", "output_cost_per_1k_tokens")


def edition_bills() -> bool:
    """Does the running edition bill its workspaces?"""
    from core import editions

    return bool(editions.current().billing)


def has_price_to_store(values: Dict[str, Any], insert_only: Dict[str, Any]) -> bool:
    """Would the refresh write a price for this route: an input or an output price that is not None, in what
    every refresh writes or what a new row gets? An explicit 0 is a price."""
    written = {**insert_only, **values}
    return any(written.get(field) is not None for field in PRICE_FIELDS)


def store_listed_route(catalog: Any, serving_provider: str, model_id: str, values: Dict[str, Any],
                       insert_only: Dict[str, Any], bills: bool) -> bool:
    """Write one listed model's route through ``catalog`` (a ``ProviderCatalogSync``). True when it was
    stored as usual; False when it was left out for want of a price (``bills`` and nothing to price it
    with): then only an existing row's facts are refreshed, and its state is kept unless it holds a price."""
    if not bills or has_price_to_store(values, insert_only):
        catalog._upsert_route(serving_provider, model_id, values, insert_only=insert_only)
        return True
    catalog._refresh_existing_route(serving_provider, model_id, values)
    return False


__all__ = ["PRICE_FIELDS", "edition_bills", "has_price_to_store", "store_listed_route"]
