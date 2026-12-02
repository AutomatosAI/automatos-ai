"""Where the edition bills, a list refresh adds no model it has no price to store for (PRD-287 R8).

One rule for the refreshes that can list a model with no price (the keyed lists, Anthropic's, Bedrock's own):

- **A price** is an input and an output price per 1k tokens that are both finite and not negative, with at
  least one above zero (``usable_price``). Anything else is no price: a missing one, a 0/0 pair, a negative
  or an infinite one. A refresh never writes no price over a stored one, on any edition; a new row with no
  price starts with its price empty (NULL), never 0 (``settle_price``).
- **The edition bills** (``editions.current().billing``, the predicate the credits gate and
  ``services.provider_access`` read): a listed model the refresh has no price to store for gets no new row.
  An existing row of that route has its facts refreshed and keeps its state where it holds no price (the
  same test, on the stored row: ``stored_price_is_usable``): never activated, never deactivated. A row that
  holds a price takes the state the refresh writes, as before.
- **The edition does not bill:** the model is added, its price empty when it has none.

A model left out this way was still listed by the provider: the caller keeps its id among those that protect a
route from retirement, and does not count it as stored. An existing row is never removed by this rule.

The NVIDIA and OpenRouter refreshes do not come through here: a free route there is 0 on purpose.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Tuple

from sqlalchemy import and_, or_
from sqlalchemy.sql.elements import ColumnElement

INPUT_PRICE = "input_cost_per_1k_tokens"
OUTPUT_PRICE = "output_cost_per_1k_tokens"
PRICE_FIELDS = (INPUT_PRICE, OUTPUT_PRICE)
PRICED_AT = "pricing_updated_at"  # stamped with a price; dropped with it
NO_PRICE = {INPUT_PRICE: None, OUTPUT_PRICE: None}


def edition_bills() -> bool:
    """Does the running edition bill its workspaces?"""
    from core import editions

    return bool(editions.current().billing)


def usable_price(input_price: Any, output_price: Any) -> bool:
    """Both prices finite numbers, neither negative, at least one above zero."""
    try:
        prices = (float(input_price), float(output_price))
    except (TypeError, ValueError):
        return False
    return all(math.isfinite(price) and price >= 0 for price in prices) and any(price > 0 for price in prices)


def settle_price(values: Dict[str, Any], insert_only: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
    """``(values, insert_only, priced)`` for one route. With a usable price in what the refresh would write
    (``values`` over ``insert_only``), both come back as they are. With none, the price (and its stamp) is
    dropped from what every refresh writes, so a stored price is never replaced by it, and a new row starts
    with its price empty."""
    written = {**insert_only, **values}
    if usable_price(written.get(INPUT_PRICE), written.get(OUTPUT_PRICE)):
        return values, insert_only, True
    unpriced = PRICE_FIELDS + (PRICED_AT,)
    kept_values = {name: value for name, value in values.items() if name not in unpriced}
    new_row = {name: value for name, value in insert_only.items() if name not in unpriced}
    return kept_values, {**new_row, **NO_PRICE}, False


def has_price_to_store(values: Dict[str, Any], insert_only: Dict[str, Any]) -> bool:
    """Would the refresh write a usable price for this route (``usable_price``)?"""
    return settle_price(values, insert_only)[2]


def stored_price_is_usable(model: Any) -> ColumnElement:
    """``usable_price`` as a SQL condition on a stored row of ``model`` (``LLMModel``). NaN and infinity fail
    the ``< inf`` bound in Postgres, where NaN sorts above every number."""
    columns = (getattr(model, INPUT_PRICE), getattr(model, OUTPUT_PRICE))
    bounded = [and_(column.isnot(None), column >= 0, column < math.inf) for column in columns]
    return and_(*bounded, or_(*(column > 0 for column in columns)))


def store_listed_route(catalog: Any, serving_provider: str, model_id: str, values: Dict[str, Any],
                       insert_only: Dict[str, Any], bills: bool) -> bool:
    """Write one listed model's route through ``catalog`` (a ``ProviderCatalogSync``). True when it was
    stored; False when it was left out for want of a price (``bills`` and no usable price): then only an
    existing row's facts are refreshed, and its state is kept unless it holds a price."""
    values, insert_only, priced = settle_price(values, insert_only)
    if priced or not bills:
        catalog._upsert_route(serving_provider, model_id, values, insert_only=insert_only)
        return True
    catalog._refresh_existing_route(serving_provider, model_id, values)
    return False


__all__ = [
    "INPUT_PRICE", "NO_PRICE", "OUTPUT_PRICE", "PRICE_FIELDS", "edition_bills", "has_price_to_store",
    "settle_price", "store_listed_route", "stored_price_is_usable", "usable_price",
]
